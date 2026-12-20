"""Orchestrator A2A service (port 8100): drives HybridEngine + A2A mesh + checkpoints."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import a2a_pb2
from fastapi import FastAPI

from src.agents.common import (
    InProcessMeshHandle,
    MCPClientPool,
    begin_task_work,
    build_agent_card,
    build_uvicorn_server,
    complete_with_json,
    extract_request_envelope,
    fail_with_json,
    find_free_loopback_port,
    get_env_port,
    make_a2a_fastapi_app,
    send_a2a_skill,
)
from src.agents.critic_a2a import create_critic_app
from src.agents.librarian_a2a import create_librarian_app
from src.agents.mutator_a2a import create_mutator_app
from src.agents.task_store import CheckpointStore, EvolutionCheckpoint, SQLiteTaskStore
from src.core.ast_patcher import sha256_text
from src.core.config import VeriEvolveConfig
from src.core.db import init_db
from src.core.ollama_gateway import OllamaGateway
from src.core.schemas import Candidate, TrackId
from src.core.telemetry import TelemetryRuntime
from src.evolution.genetic_ops import (
    CandidateProposal,
    HybridEngine,
    LLMProposalContext,
    PlateauDetector,
    build_sorting_repair_proposals,
)
from src.evolution.map_elites import NUM_ISLANDS, MultiIslandMapElites
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import BinPackingProblem
from src.problems.sorting_networks import (
    SortingNetworkProblem,
    build_insertion_network,
    compute_parallel_depth,
    format_network_source,
)

AGENT_NAME = "orchestrator_a2a"


@dataclass(frozen=True)
class PeerUrls:
    """Loopback base URLs for orchestrator's peer A2A services."""

    mutator: str
    critic: str
    librarian: str


class A2ALLMProposalHook:
    """Phase 4 plug-in implementing Phase 3's `LLMProposalHook` over live A2A JSON-RPC."""

    def __init__(
        self,
        *,
        peers: PeerUrls,
        max_repair_rounds: int = 1,
        hypothesis_examples: int = 30,
        timeout_s: float = 120.0,
        enable_voyager: bool = True,
        enable_counterexample_repair: bool = True,
    ) -> None:
        self._peers = peers
        self._max_repair_rounds = max(0, max_repair_rounds)
        self._hypothesis_examples = hypothesis_examples
        self._timeout_s = timeout_s
        self._enable_voyager = enable_voyager
        self._enable_counterexample_repair = enable_counterexample_repair
        self.dispatch_log: list[dict[str, object]] = []

    async def __call__(self, context: LLMProposalContext) -> list[CandidateProposal]:
        run_id = context.run_id
        query = f"{context.track} {context.parent.problem_instance} {context.parent.operator}"
        steps_list: list[str] = []
        retrieved_ctx = ""
        # 1) Retrieve Voyager memory from librarian_a2a (disabled in B4 ablation).
        if self._enable_voyager:
            lib_resp = await send_a2a_skill(
                base_url=self._peers.librarian,
                skill="retrieve_skills",
                payload={"track": context.track, "query": query, "limit": 5},
                context_id=run_id,
                timeout_s=self._timeout_s,
            )
            retrieved_ctx = (
                str(lib_resp.payload.get("prompt_context", "")) or context.skills_context
            )
            steps_list.append("librarian.retrieve_skills")
        n_wires = 6
        if context.track == "sorting_networks":
            nw = context.parent.ir_payload.get("n_wires", 6)
            n_wires = int(nw) if isinstance(nw, (int, float)) else 6

        # 2) Propose AST diff from mutator_a2a.
        mut_resp = await send_a2a_skill(
            base_url=self._peers.mutator,
            skill="propose_ast_diff",
            payload={
                "track": context.track,
                "parent_candidate_id": context.parent.candidate_id,
                "parent_source": context.parent.source_code,
                "skills_context": retrieved_ctx,
                "n_wires": n_wires,
                "seed": context.parent.seed + context.generation * 13 + context.island_id,
            },
            context_id=run_id,
            timeout_s=self._timeout_s,
        )
        steps_list.append("mutator.propose_ast_diff")
        trace_entry: dict[str, object] = {
            "generation": context.generation,
            "island_id": context.island_id,
            "steps": steps_list,
        }
        proposals: list[CandidateProposal] = []
        if not mut_resp.succeeded or not mut_resp.payload.get("accepted", False):
            trace_entry["outcome"] = "mutator_rejected"
            self.dispatch_log.append(trace_entry)
            return proposals

        patched_src = str(mut_resp.payload.get("patched_source", ""))
        rationale = str(mut_resp.payload.get("rationale", ""))
        operator_str = str(mut_resp.payload.get("operator", "llm_ast_diff"))

        # 3) Verify & diagnose via critic_a2a (which calls MCP sandbox + verifier).
        crit_resp = await send_a2a_skill(
            base_url=self._peers.critic,
            skill="verify_and_diagnose",
            payload={
                "track": context.track,
                "candidate_id": f"llm_{run_id}_g{context.generation}_i{context.island_id}",
                "source_code": patched_src,
                "seed": context.parent.seed,
                "hypothesis_examples": self._hypothesis_examples,
            },
            context_id=run_id,
            timeout_s=self._timeout_s,
        )
        steps_list.append("critic.verify_and_diagnose")
        cur_src = patched_src
        cur_op: str = operator_str
        cur_crit = crit_resp

        # 4) If disproven/failed, record post-mortem & run bounded repair loop.
        repair_round = 0
        while (
            not bool(cur_crit.payload.get("verified", False))
            and repair_round < self._max_repair_rounds
        ):
            repair_round += 1
            ver_dict = cur_crit.payload.get("verification")
            ce_dict = ver_dict.get("counterexample") if isinstance(ver_dict, dict) else None
            if self._enable_voyager and isinstance(ce_dict, dict):
                await send_a2a_skill(
                    base_url=self._peers.librarian,
                    skill="record_postmortem",
                    payload={
                        "track": context.track,
                        "counterexample": ce_dict,
                        "title": (
                            f"{context.track}: {cur_crit.payload.get('failure_pattern', 'bug')}"
                        ),
                        "summary": str(cur_crit.payload.get("failure_hypothesis", "")),
                        "constraint_rule": str(cur_crit.payload.get("constraint_rule", "")),
                        "pattern_tags": cur_crit.payload.get("pattern_tags", []),
                        "source_candidate_id": (
                            f"llm_{run_id}_g{context.generation}_r{repair_round}"
                        ),
                    },
                    context_id=run_id,
                    timeout_s=self._timeout_s,
                )
                steps_list.append("librarian.record_postmortem")

            # In B4 ablation, strip Z3 counterexample details & Critic rule (pass/fail only).
            critic_rule_text = (
                str(cur_crit.payload.get("constraint_rule", ""))
                if self._enable_counterexample_repair
                else ""
            )
            ce_text = (
                str(cur_crit.payload.get("failure_hypothesis", ""))
                if self._enable_counterexample_repair
                else "Verification failed (no counterexample diagnostic provided)."
            )
            rep_resp = await send_a2a_skill(
                base_url=self._peers.mutator,
                skill="repair_from_counterexample",
                payload={
                    "track": context.track,
                    "parent_candidate_id": context.parent.candidate_id,
                    "parent_source": cur_src,
                    "skills_context": retrieved_ctx,
                    "critic_rule": critic_rule_text,
                    "counterexample": ce_text,
                    "n_wires": n_wires,
                    "seed": context.parent.seed + 100 + repair_round,
                },
                context_id=run_id,
                timeout_s=self._timeout_s,
            )
            steps_list.append("mutator.repair_from_counterexample")
            if not rep_resp.succeeded or not rep_resp.payload.get("accepted", False):
                break
            cur_src = str(rep_resp.payload.get("patched_source", cur_src))
            cur_op = "llm_repair_diff"
            rationale = str(rep_resp.payload.get("rationale", rationale))
            cur_crit = await send_a2a_skill(
                base_url=self._peers.critic,
                skill="verify_and_diagnose",
                payload={
                    "track": context.track,
                    "candidate_id": (
                        f"llm_{run_id}_g{context.generation}_i{context.island_id}_r{repair_round}"
                    ),
                    "source_code": cur_src,
                    "seed": context.parent.seed,
                    "hypothesis_examples": self._hypothesis_examples,
                },
                context_id=run_id,
                timeout_s=self._timeout_s,
            )
            steps_list.append("critic.verify_and_diagnose")

        # 5) Distill verified breakthrough into Voyager Skill Library.
        if bool(cur_crit.payload.get("verified", False)):
            if self._enable_voyager:
                await send_a2a_skill(
                    base_url=self._peers.librarian,
                    skill="distill_breakthrough",
                    payload={
                        "track": context.track,
                        "title": (
                            f"A2A verified leap gen={context.generation} i={context.island_id}"
                        ),
                        "summary": rationale or "Verified LLM AST leap.",
                        "code_or_ir": cur_src,
                        "pattern_tags": [context.track, cur_op, "a2a_verified"],
                        "source_candidate_id": context.parent.candidate_id,
                        "z3_proven": True,
                    },
                    context_id=run_id,
                    timeout_s=self._timeout_s,
                )
                steps_list.append("librarian.distill_breakthrough")
            trace_entry["outcome"] = "verified"
        else:
            trace_entry["outcome"] = str(cur_crit.payload.get("failure_pattern", "unverified"))

        self.dispatch_log.append(trace_entry)
        proposals.append(
            CandidateProposal(
                source_code=cur_src,
                operator="llm_repair_diff" if cur_op == "llm_repair_diff" else "llm_ast_diff",
                parent_ids=[context.parent.candidate_id],
                rationale=rationale,
            )
        )
        return proposals


def _build_problem(
    *,
    track: TrackId,
    n_wires: int,
    eval_seed_offsets: list[int],
) -> SortingNetworkProblem | BinPackingProblem:
    if track == "sorting_networks":
        return SortingNetworkProblem(n_wires=n_wires)
    offsets = tuple(eval_seed_offsets) if eval_seed_offsets else (0,)
    return BinPackingProblem(capacity=100.0, num_items=128, eval_seed_offsets=offsets)


def _snapshot_plateau_states(detectors: dict[int, PlateauDetector]) -> dict[str, dict[str, object]]:
    return {
        str(island_id): {
            "window": det.window,
            "min_delta": det.min_delta,
            "best_fitness": det.best_fitness,
            "best_coverage": det.best_coverage,
            "stagnant_generations": det.stagnant_generations,
            "triggers_count": det.triggers_count,
        }
        for island_id, det in detectors.items()
    }


def _restore_plateau_states(
    detectors: dict[int, PlateauDetector],
    saved: dict[str, dict[str, object]],
) -> None:
    for island_id, det in detectors.items():
        data = saved.get(str(island_id))
        if not isinstance(data, dict):
            continue
        bf = data.get("best_fitness")
        det.best_fitness = float(bf) if isinstance(bf, (int, float)) else None
        bc = data.get("best_coverage", 0)
        det.best_coverage = int(bc) if isinstance(bc, (int, float)) else 0
        sg = data.get("stagnant_generations", 0)
        det.stagnant_generations = int(sg) if isinstance(sg, (int, float)) else 0
        tc = data.get("triggers_count", 0)
        det.triggers_count = int(tc) if isinstance(tc, (int, float)) else 0


async def _run_checkpointed_evolution(
    *,
    config: VeriEvolveConfig,
    telemetry: TelemetryRuntime,
    checkpoint_store: CheckpointStore,
    hook: A2ALLMProposalHook,
    run_id: str,
    track: TrackId,
    seed: int,
    target_generations: int,
    children_per_island: int,
    plateau_window: int,
    migration_interval: int,
    n_wires: int,
    eval_seed_offsets: list[int],
    hypothesis_examples: int,
    seed_mode: str = "all_baselines",
    enable_z3_repair: bool = True,
    max_llm_hook_calls: int | None = None,
    enable_voyager_in_engine: bool = True,
    resume_from: EvolutionCheckpoint | None = None,
) -> dict[str, object]:
    conn = init_db(config.db_path)
    try:
        problem = _build_problem(
            track=track,
            n_wires=n_wires,
            eval_seed_offsets=eval_seed_offsets,
        )
        archive = MultiIslandMapElites(
            conn,
            run_id=run_id,
            track=track,
            problem_instance=problem.problem_instance,
            seed=seed,
        )
        lib = VoyagerSkillLibrary(conn)
        engine = HybridEngine(
            problem=problem,
            archive=archive,
            skill_library=lib,
            seed=seed,
            plateau_window=plateau_window,
            migration_interval=migration_interval,
            z3_timeout_ms=config.z3_timeout_ms,
            hypothesis_examples=hypothesis_examples,
            llm_hook=hook,
        )

        if resume_from is not None:
            start_gen = resume_from.generation + 1
            evaluations = resume_from.evaluations_count
            migrations = resume_from.migrations_count
            repairs_attempted = resume_from.repairs_attempted
            repairs_proven = resume_from.repairs_proven
            llm_calls = resume_from.llm_hook_calls
            engine._seq = resume_from.seq_counter
            for island_id in range(NUM_ISLANDS):
                saved_state: Any = resume_from.island_rng_states.get(str(island_id))
                if saved_state is not None:
                    engine._island_rngs[island_id].setstate(saved_state)
            _restore_plateau_states(engine._detectors, resume_from.plateau_states)
        else:
            start_gen = 1
            if seed_mode == "insertion_only" and isinstance(problem, SortingNetworkProblem):
                ins = build_insertion_network(problem.n_wires)
                ins_src = format_network_source(problem.n_wires, ins)
                ins_cand = Candidate(
                    candidate_id=f"seed_ins_{problem.n_wires}",
                    run_id=run_id,
                    track=track,
                    problem_instance=problem.problem_instance,
                    island_id=0,
                    generation=0,
                    parent_ids=[],
                    operator="seed_baseline",
                    source_code=ins_src,
                    ir_payload={
                        "n_wires": problem.n_wires,
                        "comparators": [[i, j] for i, j in ins],
                    },
                    diff_sha256=sha256_text(ins_src),
                    seed=seed,
                    behavior_descriptor=(
                        float(len(ins)),
                        float(compute_parallel_depth(problem.n_wires, ins)),
                    ),
                    fitness=-(len(ins) + 0.5 * compute_parallel_depth(problem.n_wires, ins)),
                )
                evaluations = engine.seed_archive(initial_candidates=[ins_cand])
            else:
                evaluations = engine.seed_archive()
            migrations = 0
            repairs_attempted = 0
            repairs_proven = 0
            llm_calls = 0
            checkpoint_store.save(
                EvolutionCheckpoint(
                    run_id=run_id,
                    track=track,
                    problem_instance=problem.problem_instance,
                    seed=seed,
                    generation=0,
                    evaluations_count=evaluations,
                    migrations_count=0,
                    repairs_attempted=0,
                    repairs_proven=0,
                    llm_hook_calls=0,
                    seq_counter=engine._seq,
                    n_wires=n_wires,
                    eval_seed_offsets=eval_seed_offsets,
                    island_rng_states={
                        str(i): engine._island_rngs[i].getstate() for i in range(NUM_ISLANDS)
                    },
                    plateau_states=_snapshot_plateau_states(engine._detectors),
                )
            )

        for gen in range(start_gen, target_generations + 1):
            for island_id in range(NUM_ISLANDS):
                elites = archive.get_island_elites(island_id)
                if not elites:
                    continue
                for _ in range(children_per_island):
                    proposal = engine._propose_cpu(island_id)
                    cand, _ins, ver = engine._evaluate_and_record(
                        proposal, island_id=island_id, generation=gen
                    )
                    evaluations += 1
                    if (
                        enable_z3_repair
                        and isinstance(problem, SortingNetworkProblem)
                        and ver.status == "DISPROVEN_SAT"
                        and ver.counterexample is not None
                    ):
                        best_in_island = archive.get_island_elites(island_id)[0]
                        if cand.behavior_descriptor[0] <= best_in_island.behavior_descriptor[0] + 1:
                            for rep_prop in build_sorting_repair_proposals(
                                cand, ver.counterexample
                            ):
                                repairs_attempted += 1
                                _rc, _ri, rver = engine._evaluate_and_record(
                                    rep_prop, island_id=island_id, generation=gen
                                )
                                evaluations += 1
                                if rver.is_formally_proven:
                                    repairs_proven += 1
                                    break

                refreshed = archive.get_island_elites(island_id)
                best_fit = refreshed[0].fitness if refreshed else None
                cov = archive.get_island_coverage(island_id)
                if (
                    engine._detectors[island_id].observe(best_fitness=best_fit, coverage=cov)
                    and refreshed
                    and (max_llm_hook_calls is None or llm_calls < max_llm_hook_calls)
                ):
                    telemetry.emit_event(
                        run_id=run_id,
                        event_type="plateau_detected",
                        agent_name=AGENT_NAME,
                        island_id=island_id,
                        payload={"generation": gen},
                    )
                    skills_ctx = (
                        lib.format_prompt_context(
                            query=f"{track} {problem.problem_instance}",
                            track=track,
                        )
                        if enable_voyager_in_engine
                        else ""
                    )
                    ctx = LLMProposalContext(
                        run_id=run_id,
                        track=track,
                        island_id=island_id,
                        generation=gen,
                        stagnant_generations=engine._detectors[island_id].stagnant_generations,
                        parent=refreshed[0],
                        skills_context=skills_ctx,
                        last_counterexample=(
                            engine._last_ce[island_id] if enable_z3_repair else None
                        ),
                    )
                    llm_calls += 1
                    hook_props = await hook(ctx)
                    for hp in hook_props:
                        engine._evaluate_and_record(hp, island_id=island_id, generation=gen)
                        evaluations += 1
                    engine._detectors[island_id].reset_after_leap()

            if gen % migration_interval == 0:
                mig_res = archive.migrate_ring(generation=gen, top_k=1)
                migrations += len(mig_res)
                telemetry.emit_event(
                    run_id=run_id,
                    event_type="island_migrated",
                    agent_name=AGENT_NAME,
                    payload={"generation": gen, "count": len(mig_res)},
                )

            checkpoint_store.save(
                EvolutionCheckpoint(
                    run_id=run_id,
                    track=track,
                    problem_instance=problem.problem_instance,
                    seed=seed,
                    generation=gen,
                    evaluations_count=evaluations,
                    migrations_count=migrations,
                    repairs_attempted=repairs_attempted,
                    repairs_proven=repairs_proven,
                    llm_hook_calls=llm_calls,
                    seq_counter=engine._seq,
                    n_wires=n_wires,
                    eval_seed_offsets=eval_seed_offsets,
                    island_rng_states={
                        str(i): engine._island_rngs[i].getstate() for i in range(NUM_ISLANDS)
                    },
                    plateau_states=_snapshot_plateau_states(engine._detectors),
                )
            )
            telemetry.emit_event(
                run_id=run_id,
                event_type="checkpoint_saved",
                agent_name=AGENT_NAME,
                payload={"generation": gen, "evaluations": evaluations},
            )

        snap = archive.snapshot()
        return {
            "run_id": run_id,
            "track": track,
            "completed_generation": max(target_generations, start_gen - 1),
            "resumed_from_generation": resume_from.generation if resume_from is not None else None,
            "evaluations_count": evaluations,
            "migrations_count": migrations,
            "repairs_attempted": repairs_attempted,
            "repairs_proven": repairs_proven,
            "llm_hook_calls": llm_calls,
            "dispatch_log": hook.dispatch_log,
            "snapshot": snap.model_dump(mode="json"),
        }
    finally:
        conn.close()


class OrchestratorExecutor(AgentExecutor):
    """Handles run_evolution, resume_checkpoint, and trigger_migration."""

    def __init__(
        self,
        *,
        config: VeriEvolveConfig,
        peers: PeerUrls,
        telemetry: TelemetryRuntime,
    ) -> None:
        self._config = config
        self._peers = peers
        self._telemetry = telemetry
        self._checkpoints = CheckpointStore(config.db_path)

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        envelope = extract_request_envelope(context)
        run_id = str(envelope.payload.get("run_id") or envelope.context_id)
        updater = await begin_task_work(
            context,
            event_queue,
            agent_name=AGENT_NAME,
            telemetry=self._telemetry,
            run_id=run_id,
            skill=envelope.skill,
        )
        try:
            p = envelope.payload
            if envelope.skill == "run_evolution":
                track: TrackId = (
                    "sorting_networks" if p.get("track") == "sorting_networks" else "bin_packing"
                )

                def _int_arg(key: str, default: int) -> int:
                    raw = p.get(key)
                    return int(raw) if isinstance(raw, (int, float)) else default

                seed = _int_arg("seed", 42)
                gens = _int_arg("generations", 4)
                cpi = _int_arg("children_per_island", 2)
                pw = _int_arg("plateau_window", 2)
                mig_iv = _int_arg("migration_interval", 2)
                n_wires = _int_arg("n_wires", 6)
                raw_offsets = p.get("eval_seed_offsets", [0])
                offsets = (
                    [int(x) for x in raw_offsets if isinstance(x, (int, float))]
                    if isinstance(raw_offsets, list)
                    else [0]
                )
                hyp_ex = _int_arg("hypothesis_examples", 25)
                seed_mode = str(p.get("seed_mode", "all_baselines"))
                enable_voyager = bool(p.get("enable_voyager", True))
                enable_ce_repair = bool(p.get("enable_counterexample_repair", True))
                raw_max_llm = p.get("max_llm_hook_calls")
                max_llm_calls = int(raw_max_llm) if isinstance(raw_max_llm, (int, float)) else None
                hook = A2ALLMProposalHook(
                    peers=self._peers,
                    hypothesis_examples=hyp_ex,
                    timeout_s=self._config.ollama_timeout_s,
                    enable_voyager=enable_voyager,
                    enable_counterexample_repair=enable_ce_repair,
                )
                result = await _run_checkpointed_evolution(
                    config=self._config,
                    telemetry=self._telemetry,
                    checkpoint_store=self._checkpoints,
                    hook=hook,
                    run_id=run_id,
                    track=track,
                    seed=seed,
                    target_generations=gens,
                    children_per_island=cpi,
                    plateau_window=pw,
                    migration_interval=mig_iv,
                    n_wires=n_wires,
                    eval_seed_offsets=offsets,
                    hypothesis_examples=hyp_ex,
                    seed_mode=seed_mode,
                    enable_z3_repair=enable_ce_repair,
                    max_llm_hook_calls=max_llm_calls,
                    enable_voyager_in_engine=enable_voyager,
                )
                await complete_with_json(
                    updater,
                    result,
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
            elif envelope.skill == "resume_checkpoint":
                ckpt = self._checkpoints.load(run_id)
                if ckpt is None:
                    raise ValueError(f"No checkpoint found for run_id='{run_id}'.")

                def _resume_int(key: str, default: int) -> int:
                    raw = p.get(key)
                    return int(raw) if isinstance(raw, (int, float)) else default

                target_gens = _resume_int("target_generations", ckpt.generation + 2)
                cpi = _resume_int("children_per_island", 2)
                pw = _resume_int("plateau_window", 2)
                mig_iv = _resume_int("migration_interval", 2)
                hyp_ex = _resume_int("hypothesis_examples", 25)
                hook = A2ALLMProposalHook(
                    peers=self._peers,
                    hypothesis_examples=hyp_ex,
                    timeout_s=self._config.ollama_timeout_s,
                )
                result = await _run_checkpointed_evolution(
                    config=self._config,
                    telemetry=self._telemetry,
                    checkpoint_store=self._checkpoints,
                    hook=hook,
                    run_id=run_id,
                    track=ckpt.track,
                    seed=ckpt.seed,
                    target_generations=target_gens,
                    children_per_island=cpi,
                    plateau_window=pw,
                    migration_interval=mig_iv,
                    n_wires=ckpt.n_wires,
                    eval_seed_offsets=ckpt.eval_seed_offsets,
                    hypothesis_examples=hyp_ex,
                    resume_from=ckpt,
                )
                await complete_with_json(
                    updater,
                    result,
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
            elif envelope.skill == "trigger_migration":
                track_m: TrackId = (
                    "sorting_networks" if p.get("track") == "sorting_networks" else "bin_packing"
                )
                raw_gen = p.get("generation")
                gen_m = int(raw_gen) if isinstance(raw_gen, (int, float)) else 0
                conn = init_db(self._config.db_path)
                try:
                    archive = MultiIslandMapElites(
                        conn,
                        run_id=run_id,
                        track=track_m,
                        problem_instance=str(p.get("problem_instance", "manual")),
                        seed=42,
                    )
                    mig = archive.migrate_ring(generation=gen_m, top_k=1)
                    await complete_with_json(
                        updater,
                        {"migrated": len(mig), "promoted": sum(1 for r in mig if r.promoted)},
                        agent_name=AGENT_NAME,
                        telemetry=self._telemetry,
                        run_id=run_id,
                        skill=envelope.skill,
                    )
                finally:
                    conn.close()
            else:
                await fail_with_json(
                    updater,
                    {"error_code": "UNKNOWN_SKILL", "message": f"Unknown skill: {envelope.skill}"},
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
        except Exception as exc:
            await fail_with_json(
                updater,
                {"error_code": "ORCHESTRATOR_ERROR", "message": str(exc)},
                agent_name=AGENT_NAME,
                telemetry=self._telemetry,
                run_id=run_id,
                skill=envelope.skill,
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id or "unknown",
            context_id=context.context_id or "default",
        )
        await updater.cancel()


def create_orchestrator_app(
    *,
    config: VeriEvolveConfig | None = None,
    peers: PeerUrls | None = None,
    port: int | None = None,
    telemetry: TelemetryRuntime | None = None,
) -> FastAPI:
    cfg = config or VeriEvolveConfig.from_env()
    bind_port = port or cfg.orchestrator_port
    peer_urls = peers or PeerUrls(
        mutator=f"http://{cfg.a2a_host}:{cfg.mutator_port}",
        critic=f"http://{cfg.a2a_host}:{cfg.critic_port}",
        librarian=f"http://{cfg.a2a_host}:{cfg.librarian_port}",
    )
    tel = telemetry or TelemetryRuntime(
        service_name=AGENT_NAME,
        span_log_path=cfg.span_log_path,
        event_log_path=cfg.jsonl_log_path,
    )
    card = build_agent_card(
        name=AGENT_NAME,
        description="Master A2A orchestrator driving HybridEngine, migration, and checkpoints.",
        host=cfg.a2a_host,
        port=bind_port,
        skills=[
            a2a_pb2.AgentSkill(
                id="run_evolution",
                name="Run Checkpointed Evolution",
                description="Execute HybridEngine with live A2A plateau hooks and checkpoints.",
                tags=["evolution", "map-elites", "a2a"],
            ),
            a2a_pb2.AgentSkill(
                id="resume_checkpoint",
                name="Resume Evolution Checkpoint",
                description="Restore SQLite RNG/plateau checkpoint and continue generations.",
                tags=["checkpoint", "resume"],
            ),
            a2a_pb2.AgentSkill(
                id="trigger_migration",
                name="Trigger Ring Migration",
                description="Perform deterministic 3-island ring elitist migration.",
                tags=["migration", "islands"],
            ),
        ],
    )
    task_store = SQLiteTaskStore(cfg.db_path)
    return make_a2a_fastapi_app(
        agent_card=card,
        executor=OrchestratorExecutor(config=cfg, peers=peer_urls, telemetry=tel),
        task_store=task_store,
    )


def create_in_process_mesh(
    *,
    config: VeriEvolveConfig,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
    use_ephemeral_ports: bool = False,
) -> tuple[InProcessMeshHandle, MCPClientPool, OllamaGateway, TelemetryRuntime]:
    """Build all 4 A2A services sharing one OllamaGateway and one pooled MCPClientPool."""
    if use_ephemeral_ports:
        p_orch = find_free_loopback_port()
        p_mut = find_free_loopback_port()
        p_crit = find_free_loopback_port()
        p_lib = find_free_loopback_port()
    else:
        p_orch = config.orchestrator_port
        p_mut = config.mutator_port
        p_crit = config.critic_port
        p_lib = config.librarian_port

    tel = TelemetryRuntime(
        service_name="verievolve-a2a-mesh",
        span_log_path=config.span_log_path,
        event_log_path=config.jsonl_log_path,
    )
    gw = OllamaGateway(
        db_path=config.db_path,
        base_url=config.ollama_base_url,
        model=config.active_model,
        num_ctx=config.ollama_num_ctx,
        num_predict=config.ollama_num_predict,
        timeout_s=config.ollama_timeout_s,
        transport=ollama_transport,
        telemetry=tel,
    )
    mcp_pool = MCPClientPool(workspace_root=config.workspace_root, db_path=config.db_path)
    peers = PeerUrls(
        mutator=f"http://{config.a2a_host}:{p_mut}",
        critic=f"http://{config.a2a_host}:{p_crit}",
        librarian=f"http://{config.a2a_host}:{p_lib}",
    )

    apps: dict[str, tuple[FastAPI, int]] = {
        "orchestrator": (
            create_orchestrator_app(config=config, peers=peers, port=p_orch, telemetry=tel),
            p_orch,
        ),
        "mutator": (
            create_mutator_app(config=config, gateway=gw, port=p_mut, telemetry=tel),
            p_mut,
        ),
        "critic": (
            create_critic_app(config=config, mcp_pool=mcp_pool, port=p_crit, telemetry=tel),
            p_crit,
        ),
        "librarian": (
            create_librarian_app(config=config, port=p_lib, telemetry=tel),
            p_lib,
        ),
    }
    servers = {
        name: (build_uvicorn_server(app, host=config.a2a_host, port=port), port)
        for name, (app, port) in apps.items()
    }
    return InProcessMeshHandle(servers), mcp_pool, gw, tel


async def run_mesh_forever(config: VeriEvolveConfig) -> None:
    """Single-process multi-port launcher (127.0.0.1:8100-8103) saving host RAM."""
    mesh, mcp_pool, _gw, tel = create_in_process_mesh(config=config, use_ephemeral_ports=False)
    await mesh.start()
    try:
        await asyncio.Event().wait()
    finally:
        await mesh.stop()
        await mcp_pool.close()
        tel.shutdown()


def main() -> None:
    cfg = VeriEvolveConfig.from_env()
    port = get_env_port("VERIEVOLVE_ORCHESTRATOR_PORT", cfg.orchestrator_port)
    app = create_orchestrator_app(config=cfg, port=port)
    uvicorn.run(app, host=cfg.a2a_host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
