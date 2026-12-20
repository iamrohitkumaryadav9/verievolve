"""Hybrid CPU micro-mutations, Z3-guided repair, plateau detection, and LLM hook engine."""

from __future__ import annotations

import ast
import copy
import random
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from src.core.ast_patcher import sha256_text, validate_ast
from src.core.schemas import (
    Candidate,
    Counterexample,
    OperatorKind,
    TrackId,
    VerificationResult,
)
from src.evolution.map_elites import (
    NUM_ISLANDS,
    ArchiveInsertResult,
    ArchiveSnapshot,
    MultiIslandMapElites,
)
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import SCORE_FUNC_NAME, BinPackingProblem
from src.problems.sorting_networks import (
    Comparator,
    SortingNetworkProblem,
    format_network_source,
    parse_network_from_source,
    validate_comparators,
)

# Domain feature expressions (all strictly within the decidable Z3 Real fragment!).
_TRACK_B_FEATURE_TERMS: tuple[str, ...] = (
    "((remaining - item) / capacity)",
    "((capacity - remaining + item) / capacity)",
    "(((remaining - item) / capacity) ** 2)",
    "((item / capacity) * (1.0 - ((remaining - item) / capacity)))",
    "(0.0 - ((remaining - item) / capacity))",
    "(min(remaining - item, capacity - remaining) / capacity)",
    "(remaining / capacity)",
    "(((capacity - remaining) / capacity) * (item / capacity))",
    "(-abs((remaining - item) - 0.1 * capacity) / capacity)",
    "(1.0 / (max(remaining - item, 0.5) + 1.0))",
    "((step * 0.01) / (total_bins + 1.0))",
    "(1.0 - ((remaining - item) / capacity)) if item > 0.5 * capacity "
    "else -((remaining - item) / capacity)",
    "((remaining - item) / capacity) if (remaining - item) < 0.25 * capacity "
    "else (0.5 * ((remaining - item) / capacity))",
    "(1.0 - (remaining / capacity)) if item < 0.25 * capacity "
    "else (1.0 - ((remaining - item) / capacity))",
    "(remaining / capacity) if item < 0.3 * capacity else (-(remaining - item) / capacity)",
    "-(step / (total_bins + 1.0)) if (remaining - item) > 0.4 * capacity "
    "else -((remaining - item) / capacity)",
)


class CandidateProposal(BaseModel):
    """Lightweight untrusted proposal produced by CPU operators or an LLM hook."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_code: str
    operator: OperatorKind
    parent_ids: list[str]
    rationale: str = ""
    ir_payload: dict[str, object] = {}


class LLMProposalContext(BaseModel):
    """Context passed to the injectable LLMProposalHook on island plateaus."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    track: TrackId
    island_id: int
    generation: int
    stagnant_generations: int
    parent: Candidate
    skills_context: str
    last_counterexample: Counterexample | None = None


class LLMProposalHook(Protocol):
    """Phase 4 plug-in contract wiring Mutator/Critic/Librarian A2A agents cleanly."""

    async def __call__(self, context: LLMProposalContext) -> list[CandidateProposal]: ...


@dataclass
class PlateauDetector:
    """Per-island rolling stagnation detector monitoring fitness and archive coverage."""

    window: int = 4
    min_delta: float = 1e-6
    best_fitness: float | None = None
    best_coverage: int = 0
    stagnant_generations: int = 0
    triggers_count: int = 0

    def observe(self, *, best_fitness: float | None, coverage: int) -> bool:
        """Record one generation summary; return True when island has plateaued."""
        improved = False
        if best_fitness is not None and (
            self.best_fitness is None or best_fitness > self.best_fitness + self.min_delta
        ):
            self.best_fitness = best_fitness
            improved = True
        if coverage > self.best_coverage:
            self.best_coverage = coverage
            improved = True

        if improved:
            self.stagnant_generations = 0
            return False

        self.stagnant_generations += 1
        if self.stagnant_generations >= self.window:
            self.triggers_count += 1
            return True
        return False

    def reset_after_leap(self) -> None:
        """Reset stagnation streak after triggering an LLM structural leap."""
        self.stagnant_generations = 0


# ---------------------------------------------------------------------------
# Track A (Sorting Networks) deterministic CPU mutation, crossover & repair
# ---------------------------------------------------------------------------


def _extract_comps(candidate: Candidate) -> tuple[int, list[Comparator]]:
    return parse_network_from_source(candidate.source_code)


def _dedup_adjacent_identical(comps: list[Comparator]) -> list[Comparator]:
    """Remove trivially redundant consecutive identical comparators (c, c)."""
    cleaned: list[Comparator] = []
    for comp in comps:
        if cleaned and cleaned[-1] == comp:
            continue
        cleaned.append(comp)
    return cleaned


def mutate_sorting_network(
    parent: Candidate,
    *,
    rng: random.Random,
    partner: Candidate | None = None,
    forced_op: OperatorKind | None = None,
) -> CandidateProposal:
    """Apply a deterministic CPU micro-mutation or crossover to a sorting network."""
    n_wires, comps = _extract_comps(parent)
    op_choices: list[OperatorKind] = ["cpu_delete", "cpu_swap", "cpu_retarget", "cpu_insert"]
    if partner is not None:
        op_choices.append("cpu_crossover")
    op = forced_op if forced_op is not None else rng.choice(op_choices)

    new_comps = list(comps)
    parent_ids = [parent.candidate_id]
    rationale = ""

    if op == "cpu_delete" and len(new_comps) > 1:
        drop_idx = rng.randrange(len(new_comps))
        removed = new_comps.pop(drop_idx)
        rationale = f"Pruned comparator {removed} at index {drop_idx}."
    elif op == "cpu_swap" and len(new_comps) >= 2:
        # Swap order of two comparators (bias toward nearby swaps to preserve validity).
        idx_a = rng.randrange(len(new_comps) - 1)
        span = min(len(new_comps) - 1, idx_a + rng.randint(1, 3))
        new_comps[idx_a], new_comps[span] = new_comps[span], new_comps[idx_a]
        rationale = f"Swapped comparator order indices {idx_a} <-> {span}."
    elif op == "cpu_retarget" and new_comps:
        idx = rng.randrange(len(new_comps))
        i, j = new_comps[idx]
        if rng.random() < 0.5:
            candidates = [w for w in range(n_wires) if w != j]
            new_i = rng.choice(candidates)
            new_comps[idx] = (min(new_i, j), max(new_i, j))
        else:
            candidates = [w for w in range(n_wires) if w != i]
            new_j = rng.choice(candidates)
            new_comps[idx] = (min(i, new_j), max(i, new_j))
        rationale = f"Retargeted comparator #{idx} from {(i, j)} to {new_comps[idx]}."
    elif op == "cpu_crossover" and partner is not None:
        p_n, p_comps = _extract_comps(partner)
        if p_n == n_wires and len(new_comps) >= 2 and len(p_comps) >= 2:
            cut_a = rng.randint(1, len(new_comps) - 1)
            cut_b = rng.randint(1, len(p_comps) - 1)
            new_comps = _dedup_adjacent_identical(new_comps[:cut_a] + p_comps[cut_b:])
            parent_ids.append(partner.candidate_id)
            rationale = f"Spliced prefix[:{cut_a}] + partner[{cut_b}:]."
        else:
            op = "cpu_delete"
            if len(new_comps) > 1:
                new_comps.pop(rng.randrange(len(new_comps)))
    else:
        op = "cpu_insert"
        i = rng.randrange(n_wires - 1)
        j = rng.randint(i + 1, n_wires - 1)
        pos = rng.randrange(len(new_comps) + 1)
        new_comps.insert(pos, (i, j))
        rationale = f"Inserted comparator {(i, j)} at index {pos}."

    canonical = validate_comparators(n_wires, _dedup_adjacent_identical(new_comps))
    return CandidateProposal(
        source_code=format_network_source(n_wires, canonical),
        operator=op,
        parent_ids=parent_ids,
        rationale=rationale,
        ir_payload={"n_wires": n_wires, "comparators": [[a, b] for a, b in canonical]},
    )


def build_sorting_repair_proposals(
    parent: Candidate,
    counterexample: Counterexample,
) -> list[CandidateProposal]:
    """Deterministic Z3-guided repair proposals targeting a minimal failing inversion."""
    inv = counterexample.first_inversion_pair
    if inv is None:
        return []
    n_wires, comps = _extract_comps(parent)
    a, b = inv
    if not (0 <= a < n_wires and 0 <= b < n_wires and a != b):
        return []
    fix_pair: Comparator = (min(a, b), max(a, b))
    proposals: list[CandidateProposal] = []

    # Repair 1: append the missing adjacent comparator fixing the surviving output inversion.
    appended = validate_comparators(n_wires, _dedup_adjacent_identical([*comps, fix_pair]))
    proposals.append(
        CandidateProposal(
            source_code=format_network_source(n_wires, appended),
            operator="cpu_insert",
            parent_ids=[parent.candidate_id],
            rationale=f"Z3 repair: append {fix_pair} for surviving inversion {inv}.",
            ir_payload={"n_wires": n_wires, "comparators": [[x, y] for x, y in appended]},
        )
    )

    # Repair 2: insert fix_pair near the middle of the last quarter of the network.
    if len(comps) >= 4:
        mid_pos = max(0, len(comps) - len(comps) // 4)
        inserted = validate_comparators(
            n_wires, _dedup_adjacent_identical([*comps[:mid_pos], fix_pair, *comps[mid_pos:]])
        )
        proposals.append(
            CandidateProposal(
                source_code=format_network_source(n_wires, inserted),
                operator="cpu_insert",
                parent_ids=[parent.candidate_id],
                rationale=(
                    f"Z3 repair: insert {fix_pair} at idx {mid_pos} "
                    f"for witness {counterexample.witness_repr}."
                ),
                ir_payload={"n_wires": n_wires, "comparators": [[x, y] for x, y in inserted]},
            )
        )

    # Repair 3: retarget the final comparator that failed to swap on the witness trace.
    if counterexample.layer_trace:
        last_unused: tuple[int, int] | None = None
        for entry in reversed(counterexample.layer_trace):
            layer_comps = entry.get("comparators", [])
            swapped = entry.get("swapped", [])
            if isinstance(layer_comps, list) and isinstance(swapped, list):
                for pair in reversed(layer_comps):
                    if isinstance(pair, list) and pair not in swapped and len(pair) == 2:
                        last_unused = (int(pair[0]), int(pair[1]))
                        break
            if last_unused is not None:
                break
        if last_unused is not None and last_unused in comps:
            idx = len(comps) - 1 - comps[::-1].index(last_unused)
            retargeted = list(comps)
            retargeted[idx] = fix_pair
            cleaned = validate_comparators(n_wires, _dedup_adjacent_identical(retargeted))
            proposals.append(
                CandidateProposal(
                    source_code=format_network_source(n_wires, cleaned),
                    operator="cpu_retarget",
                    parent_ids=[parent.candidate_id],
                    rationale=f"Z3 repair: retarget inactive {last_unused} -> {fix_pair}.",
                    ir_payload={"n_wires": n_wires, "comparators": [[x, y] for x, y in cleaned]},
                )
            )

    return proposals


# ---------------------------------------------------------------------------
# Track B (Bin Packing) AST-level mutations & subtree crossover
# ---------------------------------------------------------------------------


def _extract_score_func(source_code: str) -> tuple[ast.Module, ast.FunctionDef, ast.Return]:
    tree = ast.parse(source_code, mode="exec")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == SCORE_FUNC_NAME:
            for stmt in reversed(node.body):
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    return tree, node, stmt
    raise ValueError(f"Could not locate return expression inside {SCORE_FUNC_NAME}.")


def _unparse_checked(tree: ast.Module) -> str | None:
    ast.fix_missing_locations(tree)
    code = ast.unparse(tree) + "\n"
    if not validate_ast(code).passed:
        return None
    return code


def _perturb_constants_in_expr(expr: ast.expr, rng: random.Random) -> bool:
    targets: list[ast.Constant] = [
        node
        for node in ast.walk(expr)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ]
    if not targets:
        return False
    chosen = rng.choice(targets)
    assert isinstance(chosen.value, (int, float))
    cur = float(chosen.value)
    if abs(cur) < 1e-9:
        new_val = round(rng.choice([-0.5, -0.1, 0.1, 0.5, 1.0]), 4)
    else:
        scale = rng.uniform(0.55, 1.75)
        jitter = rng.uniform(-0.25, 0.25)
        new_val = round(cur * scale + jitter, 4)
    chosen.value = new_val
    return True


def _mutate_ast_operator(expr: ast.expr, rng: random.Random) -> bool:
    binops = [n for n in ast.walk(expr) if isinstance(n, ast.BinOp)]
    calls = [
        n
        for n in ast.walk(expr)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in {"min", "max"}
    ]
    if calls and (not binops or rng.random() < 0.35):
        call = rng.choice(calls)
        if isinstance(call.func, ast.Name):
            call.func.id = "max" if call.func.id == "min" else "min"
            return True
    if not binops:
        return False
    node = rng.choice(binops)
    if isinstance(node.op, ast.Add):
        node.op = rng.choice([ast.Sub(), ast.Mult()])
        return True
    if isinstance(node.op, ast.Sub):
        node.op = rng.choice([ast.Add(), ast.Mult()])
        return True
    if isinstance(node.op, ast.Mult):
        node.op = rng.choice([ast.Add(), ast.Sub()])
        return True
    if isinstance(node.op, ast.Div):
        # Preserve Z3 division-by-zero safety by keeping denominator strictly positive.
        node.right = ast.Call(
            func=ast.Name(id="max", ctx=ast.Load()),
            args=[
                ast.Call(
                    func=ast.Name(id="abs", ctx=ast.Load()),
                    args=[copy.deepcopy(node.right)],
                    keywords=[],
                ),
                ast.Constant(value=0.5),
            ],
            keywords=[],
        )
        return True
    return False


def _parse_expr(code: str) -> ast.expr:
    return ast.parse(code, mode="eval").body


def mutate_bin_packing_ast(
    parent: Candidate,
    *,
    rng: random.Random,
    partner: Candidate | None = None,
    forced_op: OperatorKind | None = None,
) -> CandidateProposal:
    """Apply a true AST-level mutation or subtree crossover to `score_bin`."""
    choices: list[OperatorKind] = ["cpu_insert", "cpu_const_perturb", "cpu_swap"]
    if partner is not None:
        choices.append("cpu_crossover")
    op = forced_op if forced_op is not None else rng.choice(choices)

    for _attempt in range(5):
        tree, _func, ret_stmt = _extract_score_func(parent.source_code)
        assert ret_stmt.value is not None
        rationale = ""
        parent_ids = [parent.candidate_id]

        if op == "cpu_const_perturb":
            changed = _perturb_constants_in_expr(ret_stmt.value, rng)
            if not changed:
                weight = round(rng.uniform(0.05, 1.5), 4)
                ret_stmt.value = ast.BinOp(
                    left=ret_stmt.value,
                    op=ast.Add(),
                    right=ast.BinOp(
                        left=ast.Constant(value=weight),
                        op=ast.Mult(),
                        right=_parse_expr("((capacity - remaining) / capacity)"),
                    ),
                )
            rationale = "Perturbed numeric constant in score_bin AST."
        elif op == "cpu_swap":
            changed = _mutate_ast_operator(ret_stmt.value, rng)
            if not changed:
                ret_stmt.value = ast.UnaryOp(op=ast.USub(), operand=ret_stmt.value)
            rationale = "Mutated arithmetic/min-max AST operator."
        elif op == "cpu_crossover" and partner is not None:
            _p_tree, _p_func, p_ret = _extract_score_func(partner.source_code)
            assert p_ret.value is not None
            # Guard against unbounded AST bloat on repeated crossovers.
            if sum(1 for _ in ast.walk(ret_stmt.value)) > 55:
                ret_stmt.value = copy.deepcopy(p_ret.value)
                rationale = "Replaced bloated subtree with partner return expression."
            elif rng.random() < 0.45:
                thresh = round(rng.uniform(0.35, 0.72), 3)
                ret_stmt.value = ast.IfExp(
                    test=_parse_expr(f"item > {thresh} * capacity"),
                    body=copy.deepcopy(ret_stmt.value),
                    orelse=copy.deepcopy(p_ret.value),
                )
                rationale = f"Conditional AST crossover at item > {thresh}*capacity."
            else:
                alpha = round(rng.uniform(0.25, 0.75), 3)
                beta = round(1.0 - alpha, 3)
                ret_stmt.value = ast.BinOp(
                    left=ast.BinOp(
                        left=ast.Constant(value=alpha),
                        op=ast.Mult(),
                        right=copy.deepcopy(ret_stmt.value),
                    ),
                    op=ast.Add(),
                    right=ast.BinOp(
                        left=ast.Constant(value=beta),
                        op=ast.Mult(),
                        right=copy.deepcopy(p_ret.value),
                    ),
                )
                rationale = f"Convex AST subtree crossover ({alpha:.2f}/{beta:.2f})."
            parent_ids.append(partner.candidate_id)
        else:
            op = "cpu_insert"
            term_src = rng.choice(_TRACK_B_FEATURE_TERMS)
            term = _parse_expr(term_src)
            weight = round(rng.choice([-2.0, -1.0, -0.5, -0.2, 0.2, 0.5, 1.0, 2.0]), 4)
            weighted_term = ast.BinOp(left=ast.Constant(value=weight), op=ast.Mult(), right=term)
            if sum(1 for _ in ast.walk(ret_stmt.value)) > 48 or rng.random() < 0.35:
                # Replace root expression (prevents unnormalized `-float(step)` from dominating).
                ret_stmt.value = weighted_term
                rationale = f"Replaced root AST with feature term {weight} * {term_src}."
            else:
                combine: ast.operator = ast.Add() if rng.random() < 0.75 else ast.Sub()
                ret_stmt.value = ast.BinOp(left=ret_stmt.value, op=combine, right=weighted_term)
                rationale = f"Inserted AST feature term {weight} * {term_src}."

        rendered = _unparse_checked(tree)
        if rendered is not None:
            return CandidateProposal(
                source_code=rendered,
                operator=op,
                parent_ids=parent_ids,
                rationale=rationale,
            )

    # Fallback: clean normalized best-fit with jittered weight (guaranteed AST-safe).
    w = round(rng.uniform(0.5, 1.5), 4)
    safe_fallback = (
        "def score_bin(item: float, remaining: float, capacity: float, "
        "step: int, total_bins: int) -> float:\n"
        f"    return -{w} * ((remaining - item) / capacity)\n"
    )
    return CandidateProposal(
        source_code=safe_fallback,
        operator="cpu_insert",
        parent_ids=[parent.candidate_id],
        rationale="Fallback safe normalized slack heuristic.",
    )


# ---------------------------------------------------------------------------
# Hybrid Evolution Engine (CPU micro-evolution + Z3 repair + Plateau LLM hook)
# ---------------------------------------------------------------------------


@dataclass
class EvolutionRunResult:
    """Typed summary emitted after running HybridEngine."""

    run_id: str
    track: TrackId
    generations_completed: int
    evaluations_count: int
    migrations_count: int
    repairs_attempted: int
    repairs_proven: int
    llm_hook_calls: int
    snapshot: ArchiveSnapshot
    held_out_best_metrics: dict[str, float] = field(default_factory=dict)


class HybridEngine:
    """Deterministic 3-island hybrid evolutionary engine with Voyager & LLM hook."""

    def __init__(
        self,
        *,
        problem: SortingNetworkProblem | BinPackingProblem,
        archive: MultiIslandMapElites,
        skill_library: VoyagerSkillLibrary,
        seed: int = 42,
        plateau_window: int = 4,
        migration_interval: int = 4,
        z3_timeout_ms: int = 10_000,
        hypothesis_examples: int = 50,
        llm_hook: LLMProposalHook | None = None,
    ) -> None:
        self.problem = problem
        self.archive = archive
        self.skill_library = skill_library
        self.seed = seed
        self.migration_interval = max(1, migration_interval)
        self.z3_timeout_ms = z3_timeout_ms
        self.hypothesis_examples = hypothesis_examples
        self.llm_hook = llm_hook

        self._island_rngs: dict[int, random.Random] = {
            i: random.Random(seed * 997 + i * 31 + 7)  # noqa: S311 - deterministic evolution PRNG
            for i in range(NUM_ISLANDS)
        }
        self._detectors: dict[int, PlateauDetector] = {
            i: PlateauDetector(window=plateau_window) for i in range(NUM_ISLANDS)
        }
        self._last_ce: dict[int, Counterexample | None] = {i: None for i in range(NUM_ISLANDS)}
        self._seq = 0

    def _next_candidate_id(self, island_id: int, generation: int, code_sha: str) -> str:
        self._seq += 1
        return (
            f"{self.archive.run_id}_i{island_id}_g{generation:03d}_s{self._seq:04d}_{code_sha[:6]}"
        )

    def _evaluate_and_record(
        self,
        proposal: CandidateProposal,
        *,
        island_id: int,
        generation: int,
    ) -> tuple[Candidate, ArchiveInsertResult, VerificationResult]:
        code_sha = sha256_text(proposal.source_code)
        cid = self._next_candidate_id(island_id, generation, code_sha)
        draft = Candidate(
            candidate_id=cid,
            run_id=self.archive.run_id,
            track=self.problem.track_id,
            problem_instance=self.problem.problem_instance,
            island_id=island_id,
            generation=generation,
            parent_ids=proposal.parent_ids,
            operator=proposal.operator,
            source_code=proposal.source_code,
            ir_payload=dict(proposal.ir_payload),
            diff_sha256=code_sha,
            seed=self.seed,
            behavior_descriptor=(0.0, 0.0),
            fitness=-1_000.0,
        )
        outcome = self.problem.evaluate(draft, seed=self.seed)
        ver = self.problem.verify(
            draft,
            timeout_ms=self.z3_timeout_ms,
            z3_seed=self.seed,
            hypothesis_examples=self.hypothesis_examples,
        )
        final_cand = Candidate(
            candidate_id=cid,
            run_id=self.archive.run_id,
            track=self.problem.track_id,
            problem_instance=self.problem.problem_instance,
            island_id=island_id,
            generation=generation,
            parent_ids=proposal.parent_ids,
            operator=proposal.operator,
            source_code=proposal.source_code,
            ir_payload=dict(proposal.ir_payload),
            diff_sha256=code_sha,
            seed=self.seed,
            behavior_descriptor=outcome.behavior_descriptor,
            fitness=outcome.fitness if outcome.succeeded else -1_000.0,
            metrics=outcome.metrics,
            verification=ver,
        )
        ins = self.archive.record_candidate(final_cand)
        if ver.counterexample is not None:
            self._last_ce[island_id] = ver.counterexample
            self.skill_library.store_failure_postmortem(
                track=self.problem.track_id,
                counterexample=ver.counterexample,
                title=f"{self.problem.track_id}: {ver.counterexample.violated_invariant}",
                summary=ver.counterexample.failure_hypothesis[:2000],
                constraint_rule=(
                    f"Avoid violating '{ver.counterexample.violated_invariant}' "
                    f"(witness={ver.counterexample.witness_repr[:120]})."
                ),
                pattern_tags=[self.problem.track_id, ver.counterexample.violated_invariant],
                source_candidate_id=cid,
            )
        elif ins.improved_best and ver.is_formally_proven:
            self.skill_library.store_verified_primitive(
                track=self.problem.track_id,
                title=f"Verified breakthrough {cid[-12:]}",
                summary=(
                    f"Proven improvement at behavior={final_cand.behavior_descriptor}, "
                    f"fitness={final_cand.fitness:.4f} via {proposal.operator}."
                ),
                code_or_ir=proposal.source_code,
                pattern_tags=[self.problem.track_id, proposal.operator, "breakthrough"],
                source_candidate_id=cid,
                z3_proven=True,
                signature=f"{self.problem.problem_instance}|{code_sha}",
            )
        return final_cand, ins, ver

    def seed_archive(self, initial_candidates: list[Candidate] | None = None) -> int:
        """Seed all 3 islands deterministically with verified initial candidates."""
        raw_seeds = (
            initial_candidates
            if initial_candidates is not None
            else self.problem.seed_candidates(run_id=self.archive.run_id, seed=self.seed)
        )
        if not raw_seeds:
            raise ValueError("ProblemSpec returned zero seed candidates.")
        recorded = 0
        # Ensure every island starts with at least one verified elite.
        for island_id in range(NUM_ISLANDS):
            seed_cand = raw_seeds[island_id % len(raw_seeds)]
            prop = CandidateProposal(
                source_code=seed_cand.source_code,
                operator="seed_baseline",
                parent_ids=[],
                rationale="Initial seed baseline.",
                ir_payload=dict(seed_cand.ir_payload),
            )
            self._evaluate_and_record(prop, island_id=island_id, generation=0)
            recorded += 1
        return recorded

    def _propose_cpu(self, island_id: int) -> CandidateProposal:
        rng = self._island_rngs[island_id]
        parent = self.archive.sample_parent(island_id, rng)
        other_elites = self.archive.get_island_elites(island_id)
        partner: Candidate | None = None
        if len(other_elites) >= 2 and rng.random() < 0.35:
            candidates = [c for c in other_elites if c.candidate_id != parent.candidate_id]
            if candidates:
                partner = rng.choice(candidates)
        if isinstance(self.problem, SortingNetworkProblem):
            return mutate_sorting_network(parent, rng=rng, partner=partner)
        return mutate_bin_packing_ast(parent, rng=rng, partner=partner)

    async def run(
        self,
        *,
        generations: int = 12,
        children_per_island: int = 4,
        enable_z3_repair: bool = True,
        held_out_seed_offset: int = 10_000,
        initial_candidates: list[Candidate] | None = None,
    ) -> EvolutionRunResult:
        """Execute hybrid CPU evolution with migration, Z3 repair, and plateau LLM hooks."""
        evaluations = self.seed_archive(initial_candidates=initial_candidates)
        migrations = 0
        repairs_attempted = 0
        repairs_proven = 0
        llm_calls = 0

        for gen in range(1, generations + 1):
            for island_id in range(NUM_ISLANDS):
                elites = self.archive.get_island_elites(island_id)
                if not elites:
                    continue
                for _ in range(children_per_island):
                    proposal = self._propose_cpu(island_id)
                    cand, _ins, ver = self._evaluate_and_record(
                        proposal, island_id=island_id, generation=gen
                    )
                    evaluations += 1

                    # Deterministic Z3-guided repair loop for near-miss Track A networks.
                    if (
                        enable_z3_repair
                        and isinstance(self.problem, SortingNetworkProblem)
                        and ver.status == "DISPROVEN_SAT"
                        and ver.counterexample is not None
                    ):
                        best_in_island = self.archive.get_island_elites(island_id)[0]
                        cand_size = cand.behavior_descriptor[0]
                        if cand_size <= best_in_island.behavior_descriptor[0] + 1.0:
                            for rep_prop in build_sorting_repair_proposals(
                                cand, ver.counterexample
                            ):
                                repairs_attempted += 1
                                _rep_cand, _rep_ins, rep_ver = self._evaluate_and_record(
                                    rep_prop, island_id=island_id, generation=gen
                                )
                                evaluations += 1
                                if rep_ver.is_formally_proven:
                                    repairs_proven += 1
                                    break

                # Update island plateau detector & fire injectable LLM hook if stagnant.
                refreshed = self.archive.get_island_elites(island_id)
                best_fit = refreshed[0].fitness if refreshed else None
                cov = self.archive.get_island_coverage(island_id)
                if (
                    self._detectors[island_id].observe(best_fitness=best_fit, coverage=cov)
                    and self.llm_hook is not None
                    and refreshed
                ):
                    ctx = LLMProposalContext(
                        run_id=self.archive.run_id,
                        track=self.problem.track_id,
                        island_id=island_id,
                        generation=gen,
                        stagnant_generations=self._detectors[island_id].stagnant_generations,
                        parent=refreshed[0],
                        skills_context=self.skill_library.format_prompt_context(
                            query=f"{self.problem.track_id} {self.problem.problem_instance}",
                            track=self.problem.track_id,
                        ),
                        last_counterexample=self._last_ce[island_id],
                    )
                    llm_calls += 1
                    hook_proposals = await self.llm_hook(ctx)
                    for hp in hook_proposals:
                        self._evaluate_and_record(hp, island_id=island_id, generation=gen)
                        evaluations += 1
                    self._detectors[island_id].reset_after_leap()

            if gen % self.migration_interval == 0:
                mig_res = self.archive.migrate_ring(generation=gen, top_k=1)
                migrations += len(mig_res)

        snap = self.archive.snapshot()
        held_out: dict[str, float] = {}
        if isinstance(self.problem, BinPackingProblem):
            elites_all = self.archive.get_all_elites()
            if elites_all:
                best = max(elites_all, key=lambda c: (c.fitness, c.candidate_id))
                out = self.problem.evaluate(best, seed=self.seed + held_out_seed_offset)
                if out.succeeded:
                    held_out = out.metrics

        return EvolutionRunResult(
            run_id=self.archive.run_id,
            track=self.problem.track_id,
            generations_completed=generations,
            evaluations_count=evaluations,
            migrations_count=migrations,
            repairs_attempted=repairs_attempted,
            repairs_proven=repairs_proven,
            llm_hook_calls=llm_calls,
            snapshot=snap,
            held_out_best_metrics=held_out,
        )
