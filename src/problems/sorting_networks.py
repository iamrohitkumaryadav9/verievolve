"""Track A: Formal Sorting Network discovery via Z3 Zero-One Principle."""

from __future__ import annotations

import ast
import math
import time
import uuid

import z3

from src.core.ast_patcher import sha256_text, validate_ast
from src.core.schemas import Candidate, Counterexample, TrackId, VerificationResult
from src.problems.base import BaselineResult, EvaluationOutcome, ProblemSpec

SUPPORTED_WIRE_COUNTS: tuple[int, ...] = (6, 8, 9, 10)
Comparator = tuple[int, int]

# Reference literature bounds (size, depth) from Knuth TAOCP Vol. 3 & Bundala-Zavodny (2014).
# Clearly tagged as external literature reference bounds, NOT VeriEvolve discoveries.
LITERATURE_REFERENCE_BOUNDS: dict[int, tuple[int, int]] = {
    6: (12, 5),
    8: (19, 6),
    9: (25, 7),
    10: (29, 7),
}


def validate_comparators(n_wires: int, comparators: list[Comparator]) -> list[Comparator]:
    """Validate bounds/non-degeneracy and canonicalize every comparator as (min, max)."""
    if n_wires < 2 or n_wires > 32:
        raise ValueError(f"n_wires must be in [2, 32], got {n_wires}.")
    canonical: list[Comparator] = []
    for idx, (i, j) in enumerate(comparators):
        if not (0 <= i < n_wires and 0 <= j < n_wires):
            raise ValueError(
                f"Comparator #{idx} ({i}, {j}) out of bounds for {n_wires}-wire network."
            )
        if i == j:
            raise ValueError(f"Comparator #{idx} ({i}, {j}) is a degenerate self-loop.")
        canonical.append((i, j) if i < j else (j, i))
    return canonical


def assign_parallel_layers(n_wires: int, comparators: list[Comparator]) -> list[list[Comparator]]:
    """Schedule comparators into ASAP parallel dependency layers."""
    canonical = validate_comparators(n_wires, comparators)
    wire_ready = [0] * n_wires
    layers: list[list[Comparator]] = []
    for i, j in canonical:
        layer_idx = max(wire_ready[i], wire_ready[j])
        while len(layers) <= layer_idx:
            layers.append([])
        layers[layer_idx].append((i, j))
        next_ready = layer_idx + 1
        wire_ready[i] = next_ready
        wire_ready[j] = next_ready
    return layers


def compute_parallel_depth(n_wires: int, comparators: list[Comparator]) -> int:
    """Return parallel depth (number of ASAP layers)."""
    return len(assign_parallel_layers(n_wires, comparators))


def simulate_binary_with_trace(
    n_wires: int,
    comparators: list[Comparator],
    bits: list[int],
) -> tuple[list[int], list[dict[str, object]]]:
    """Simulate a binary vector through ASAP layers and record per-layer trace."""
    if len(bits) != n_wires:
        raise ValueError(f"Expected {n_wires} input bits, got {len(bits)}.")
    if any(b not in (0, 1) for b in bits):
        raise ValueError("Binary input vector must contain only 0 and 1 values.")
    state = list(bits)
    layers = assign_parallel_layers(n_wires, comparators)
    trace: list[dict[str, object]] = []
    for layer_idx, layer_comps in enumerate(layers):
        before = list(state)
        swapped: list[list[int]] = []
        comp_list: list[list[int]] = []
        for i, j in layer_comps:
            comp_list.append([i, j])
            if state[i] > state[j]:
                state[i], state[j] = state[j], state[i]
                swapped.append([i, j])
        trace.append(
            {
                "layer": layer_idx,
                "comparators": comp_list,
                "swapped": swapped,
                "wires_before": before,
                "wires_after": list(state),
            }
        )
    return state, trace


def find_first_inversion(bits: list[int]) -> tuple[int, int] | None:
    """Return the first adjacent inversion pair (k, k+1) where bits[k] > bits[k+1]."""
    for k in range(len(bits) - 1):
        if bits[k] > bits[k + 1]:
            return (k, k + 1)
    return None


def _next_power_of_two(n: int) -> int:
    return 1 << math.ceil(math.log2(max(n, 2)))


def build_insertion_network(n_wires: int) -> list[Comparator]:
    """Construct a classical odd-even / insertion sorting network programmatically."""
    comps: list[Comparator] = []
    for end in range(n_wires, 1, -1):
        for i in range(end - 1):
            comps.append((i, i + 1))
    return validate_comparators(n_wires, comps)


def build_odd_even_mergesort_network(n_wires: int) -> list[Comparator]:
    """Construct Batcher's Odd-Even Mergesort network filtered to [0, n_wires)."""
    m = _next_power_of_two(n_wires)
    raw: list[Comparator] = []

    def merge(lo: int, count: int, step: int) -> None:
        double_step = step * 2
        if double_step < count:
            merge(lo, count, double_step)
            merge(lo + step, count, double_step)
            for i in range(lo + step, lo + count - step, double_step):
                raw.append((i, i + step))
        else:
            raw.append((lo, lo + step))

    def sort(lo: int, count: int) -> None:
        if count > 1:
            half = count // 2
            sort(lo, half)
            sort(lo + half, half)
            merge(lo, count, 1)

    sort(0, m)
    filtered = [(i, j) for i, j in raw if i < n_wires and j < n_wires]
    return validate_comparators(n_wires, filtered)


def build_bitonic_network(n_wires: int) -> list[Comparator]:
    """Construct the standard all-ascending (i < j) Bitonic network filtered to [0, n_wires).

    Uses the mirrored first merge pass (b + t, b + k - 1 - t) followed by standard
    halving passes (b + t, b + t + j), so every comparator is strictly oriented i < j
    and remains mathematically valid when virtual padding wires >= n_wires are dropped.
    """
    m = _next_power_of_two(n_wires)
    raw: list[Comparator] = []
    k = 2
    while k <= m:
        half = k // 2
        # Mirrored first pass turns two ascending halves into a valid bitonic split.
        for block in range(0, m, k):
            for offset in range(half):
                raw.append((block + offset, block + k - 1 - offset))
        # Standard halving passes merge each half ascending.
        j = half // 2
        while j >= 1:
            step = j * 2
            for block in range(0, m, step):
                for offset in range(j):
                    raw.append((block + offset, block + offset + j))
            j //= 2
        k *= 2
    filtered = [(i, j) for i, j in raw if i < n_wires and j < n_wires]
    return validate_comparators(n_wires, filtered)


def format_network_source(n_wires: int, comparators: list[Comparator]) -> str:
    """Render canonical AST-gate-compliant Python source for a sorting network."""
    canonical = validate_comparators(n_wires, comparators)
    comp_lines = ",\n".join(f"        ({i}, {j})" for i, j in canonical)
    return (
        "def get_n_wires() -> int:\n"
        f"    return {n_wires}\n\n\n"
        "def get_comparators() -> list[tuple[int, int]]:\n"
        "    return [\n"
        f"{comp_lines},\n"
        "    ]\n"
    )


def parse_network_from_source(source_code: str) -> tuple[int, list[Comparator]]:
    """Safely extract (n_wires, comparators) via AST literal inspection (zero exec/eval)."""
    gate = validate_ast(source_code)
    if not gate.passed:
        raise ValueError(
            "Network source rejected by AST gate: " + "; ".join(v.message for v in gate.violations)
        )
    tree = ast.parse(source_code, mode="exec")
    n_wires: int | None = None
    comparators: list[Comparator] | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_n_wires":
            for stmt in node.body:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    val = ast.literal_eval(stmt.value)
                    if isinstance(val, int) and not isinstance(val, bool):
                        n_wires = val
        elif isinstance(node, ast.FunctionDef) and node.name == "get_comparators":
            for stmt in node.body:
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    raw = ast.literal_eval(stmt.value)
                    if isinstance(raw, list):
                        parsed: list[Comparator] = []
                        for pair in raw:
                            if (
                                isinstance(pair, (tuple, list))
                                and len(pair) == 2
                                and isinstance(pair[0], int)
                                and isinstance(pair[1], int)
                            ):
                                parsed.append((pair[0], pair[1]))
                            else:
                                raise ValueError(f"Invalid comparator literal: {pair!r}")
                        comparators = parsed
    if n_wires is None or comparators is None:
        raise ValueError("Source must define get_n_wires() and get_comparators() literal returns.")
    return n_wires, validate_comparators(n_wires, comparators)


def _extract_rlimit(solver: z3.Solver) -> int | None:
    stats = solver.statistics()
    # z3.Statistics lacks __iter__/__contains__, so stats.keys() is required.
    for key in stats.keys():  # noqa: SIM118
        if key == "rlimit count":
            raw = stats.get_key_value(key)
            return int(raw) if isinstance(raw, (int, float)) else None
    return None


def _build_counterexample_trace(
    n_wires: int,
    comparators: list[Comparator],
    bits: list[int],
    *,
    minimized: bool,
) -> Counterexample:
    out_bits, layer_trace = simulate_binary_with_trace(n_wires, comparators, bits)
    inv = find_first_inversion(out_bits)
    # Identify the last layer touching either wire of the inversion pair.
    last_touch_layer: int | None = None
    if inv is not None:
        a, b = inv
        for entry in layer_trace:
            comps_raw = entry["comparators"]
            layer_raw = entry["layer"]
            if isinstance(comps_raw, list) and isinstance(layer_raw, int):
                for pair in comps_raw:
                    if isinstance(pair, list) and (a in pair or b in pair):
                        last_touch_layer = layer_raw
    if last_touch_layer is not None:
        for entry in layer_trace:
            layer_raw = entry["layer"]
            entry["touches_inversion_after_final_sync"] = (
                isinstance(layer_raw, int) and layer_raw == last_touch_layer
            )
    witness_str = "".join(str(b) for b in bits)
    out_str = "".join(str(b) for b in out_bits)
    hypothesis = (
        f"Binary input {witness_str} exits unsorted as {out_str}; "
        f"first surviving inversion at wires {inv}."
        if inv is not None
        else f"Binary input {witness_str} violated sorting specification."
    )
    return Counterexample(
        track="sorting_networks",
        source="z3_smt",
        witness_repr=witness_str,
        minimized=minimized,
        binary_input=bits,
        binary_output=out_bits,
        first_inversion_pair=inv,
        layer_trace=layer_trace,
        violated_invariant="zero_one_principle_non_decreasing_output",
        failure_hypothesis=hypothesis,
    )


def verify_sorting_network_z3(
    *,
    candidate_id: str,
    n_wires: int,
    comparators: list[Comparator],
    timeout_ms: int = 10_000,
    z3_seed: int = 0,
    max_min_iterations: int | None = None,
) -> VerificationResult:
    """Prove or refute sorting network correctness via Z3 SMT Zero-One Principle.

    Uses `z3.PbLe([(w, 1) for w in init_wires], current_weight - 1)` for exact
    minimal-Hamming-weight counterexample minimization (strictly equivalent to
    `< current_weight` over integer-weighted Booleans; z3-solver 5.5.0 exports
    `PbLe`/`PbGe`/`PbEq` and does not define `PbLt`).
    """
    t0 = time.perf_counter()
    z3_ver = z3.get_version_string()
    try:
        canonical = validate_comparators(n_wires, comparators)
    except ValueError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VerificationResult(
            candidate_id=candidate_id,
            track="sorting_networks",
            status="DISPROVEN_SAT",
            is_formally_proven=False,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=elapsed_ms,
            counterexample=Counterexample(
                track="sorting_networks",
                source="z3_smt",
                witness_repr="invalid_network_structure",
                minimized=True,
                violated_invariant="valid_comparator_structure",
                failure_hypothesis=str(exc),
            ),
            error_code="RUNTIME_ERROR",
            error_message=str(exc),
        )

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.set("random_seed", z3_seed)

    init_wires: list[z3.BoolRef] = [z3.Bool(f"w0_{k}") for k in range(n_wires)]
    wires: list[z3.BoolRef] = list(init_wires)
    for i, j in canonical:
        wi = wires[i]
        wj = wires[j]
        wires[i] = z3.And(wi, wj)
        wires[j] = z3.Or(wi, wj)

    unsorted_expr = z3.Or([z3.And(wires[k], z3.Not(wires[k + 1])) for k in range(n_wires - 1)])
    solver.add(unsorted_expr)

    verdict = solver.check()
    if verdict == z3.unsat:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VerificationResult(
            candidate_id=candidate_id,
            track="sorting_networks",
            status="PROVEN_UNSAT",
            is_formally_proven=True,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=elapsed_ms,
            rlimit_used=_extract_rlimit(solver),
            invariants_proven=[
                f"zero_one_principle_all_{n_wires}_factorial_permutations",
                "valid_wire_bounds",
                "no_self_loops",
            ],
        )

    if verdict == z3.sat:
        model = solver.model()
        bits = [1 if z3.is_true(model.eval(w, model_completion=True)) else 0 for w in init_wires]
        minimized = False
        iter_limit = max_min_iterations if max_min_iterations is not None else n_wires
        weighted_wires: list[tuple[z3.BoolRef, int]] = [(w, 1) for w in init_wires]

        for _ in range(iter_limit):
            current_weight = sum(bits)
            if current_weight <= 1:
                minimized = True
                break
            solver.push()
            solver.add(z3.PbLe(weighted_wires, current_weight - 1))
            check_smaller = solver.check()
            if check_smaller == z3.sat:
                small_model = solver.model()
                bits = [
                    1 if z3.is_true(small_model.eval(w, model_completion=True)) else 0
                    for w in init_wires
                ]
                solver.pop()
                # Tighten permanently for the next round? Use fresh push next iteration
                # directly against the reduced bound so we never backtrack needlessly.
                solver.add(z3.PbLe(weighted_wires, current_weight - 1))
            elif check_smaller == z3.unsat:
                solver.pop()
                minimized = True
                break
            else:
                solver.pop()
                minimized = False
                break

        counterexample = _build_counterexample_trace(n_wires, canonical, bits, minimized=minimized)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VerificationResult(
            candidate_id=candidate_id,
            track="sorting_networks",
            status="DISPROVEN_SAT",
            is_formally_proven=False,
            z3_version=z3_ver,
            z3_seed=z3_seed,
            timeout_ms=timeout_ms,
            solver_ms=elapsed_ms,
            rlimit_used=_extract_rlimit(solver),
            counterexample=counterexample,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    reason = solver.reason_unknown()
    return VerificationResult(
        candidate_id=candidate_id,
        track="sorting_networks",
        status="UNKNOWN",
        is_formally_proven=False,
        z3_version=z3_ver,
        z3_seed=z3_seed,
        timeout_ms=timeout_ms,
        solver_ms=elapsed_ms,
        rlimit_used=_extract_rlimit(solver),
        error_code="Z3_UNKNOWN",
        error_message=f"Z3 returned unknown: {reason}",
    )


class SortingNetworkProblem(ProblemSpec):
    """Track A ProblemSpec discovering minimal-size and minimal-depth sorting networks."""

    def __init__(self, n_wires: int = 8) -> None:
        if n_wires not in SUPPORTED_WIRE_COUNTS:
            raise ValueError(f"n_wires must be one of {SUPPORTED_WIRE_COUNTS}; got {n_wires}.")
        self._n_wires = n_wires

    @property
    def n_wires(self) -> int:
        return self._n_wires

    @property
    def track_id(self) -> TrackId:
        return "sorting_networks"

    @property
    def problem_instance(self) -> str:
        return f"sort_n{self._n_wires}"

    def behavior_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        opt_size, opt_depth = LITERATURE_REFERENCE_BOUNDS[self._n_wires]
        max_size = float(self._n_wires * (self._n_wires - 1))
        max_depth = float(2 * self._n_wires + 2)
        return ((float(opt_size), max_size), (float(opt_depth), max_depth))

    def compute_baselines(self, *, seed: int) -> dict[str, BaselineResult]:
        _ = seed
        builders = {
            "insertion": build_insertion_network(self._n_wires),
            "odd_even_mergesort": build_odd_even_mergesort_network(self._n_wires),
            "bitonic": build_bitonic_network(self._n_wires),
        }
        results: dict[str, BaselineResult] = {}
        opt_size, opt_depth = LITERATURE_REFERENCE_BOUNDS[self._n_wires]
        for name, comps in builders.items():
            depth = compute_parallel_depth(self._n_wires, comps)
            ver = verify_sorting_network_z3(
                candidate_id=f"baseline_{self._n_wires}_{name}",
                n_wires=self._n_wires,
                comparators=comps,
            )
            results[name] = BaselineResult(
                name=name,
                offline=False,
                is_formally_proven=ver.is_formally_proven,
                metrics={
                    "size": float(len(comps)),
                    "depth": float(depth),
                    "size_gap_vs_lit_ref": float(len(comps) - opt_size),
                    "depth_gap_vs_lit_ref": float(depth - opt_depth),
                    "solver_ms": ver.solver_ms,
                },
                source_code=format_network_source(self._n_wires, comps),
                ir_payload={
                    "n_wires": self._n_wires,
                    "comparators": [[i, j] for i, j in comps],
                },
            )
        return results

    def seed_candidates(self, *, run_id: str, seed: int) -> list[Candidate]:
        baselines = self.compute_baselines(seed=seed)
        candidates: list[Candidate] = []
        for island_id, (_name, base) in enumerate(baselines.items()):
            comps_raw = base.ir_payload["comparators"]
            comps: list[Comparator] = (
                [(int(p[0]), int(p[1])) for p in comps_raw if isinstance(p, list)]
                if isinstance(comps_raw, list)
                else []
            )
            size = float(len(comps))
            depth = float(compute_parallel_depth(self._n_wires, comps))
            fitness = -(size + 0.5 * depth)
            candidates.append(
                Candidate(
                    candidate_id=f"cand_{uuid.uuid4().hex[:12]}",
                    run_id=run_id,
                    track=self.track_id,
                    problem_instance=self.problem_instance,
                    island_id=island_id % 3,
                    generation=0,
                    parent_ids=[],
                    operator="seed_baseline",
                    source_code=base.source_code,
                    ir_payload=base.ir_payload,
                    diff_sha256=sha256_text(base.source_code),
                    seed=seed,
                    behavior_descriptor=(size, depth),
                    fitness=fitness,
                    metrics=base.metrics,
                )
            )
        return candidates

    def evaluate(self, candidate: Candidate, *, seed: int) -> EvaluationOutcome:
        _ = seed
        try:
            n_wires, comps = parse_network_from_source(candidate.source_code)
            if n_wires != self._n_wires:
                return EvaluationOutcome(
                    succeeded=False,
                    fitness=-1_000.0,
                    behavior_descriptor=(0.0, 0.0),
                    error_message=f"Expected n_wires={self._n_wires}, got {n_wires}.",
                )
            size = float(len(comps))
            depth = float(compute_parallel_depth(n_wires, comps))
            opt_size, opt_depth = LITERATURE_REFERENCE_BOUNDS[self._n_wires]
            return EvaluationOutcome(
                succeeded=True,
                fitness=-(size + 0.5 * depth),
                behavior_descriptor=(size, depth),
                metrics={
                    "size": size,
                    "depth": depth,
                    "size_gap_vs_lit_ref": size - float(opt_size),
                    "depth_gap_vs_lit_ref": depth - float(opt_depth),
                },
            )
        except ValueError as exc:
            return EvaluationOutcome(
                succeeded=False,
                fitness=-1_000.0,
                behavior_descriptor=(0.0, 0.0),
                error_message=str(exc),
            )

    def verify(
        self,
        candidate: Candidate,
        *,
        timeout_ms: int = 10_000,
        z3_seed: int = 0,
        hypothesis_examples: int = 100,
    ) -> VerificationResult:
        _ = hypothesis_examples
        try:
            n_wires, comps = parse_network_from_source(candidate.source_code)
        except ValueError as exc:
            return VerificationResult(
                candidate_id=candidate.candidate_id,
                track=self.track_id,
                status="SKIPPED_AST_REJECTED",
                is_formally_proven=False,
                z3_version=z3.get_version_string(),
                z3_seed=z3_seed,
                timeout_ms=timeout_ms,
                solver_ms=0.0,
                error_code="AST_REJECTED",
                error_message=str(exc),
            )
        return verify_sorting_network_z3(
            candidate_id=candidate.candidate_id,
            n_wires=n_wires,
            comparators=comps,
            timeout_ms=timeout_ms,
            z3_seed=z3_seed,
        )
