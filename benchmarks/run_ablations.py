"""Seed-locked 5-configuration ablation harness for VeriEvolve (B1-B5 x 3 seeds x 2 tracks)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Literal

os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")

import httpx
from pydantic import BaseModel, ConfigDict
from src.agents.common import send_a2a_skill
from src.agents.mutator_a2a import _SYSTEM_PROMPT, _extract_json_dict
from src.agents.orchestrator_a2a import create_in_process_mesh
from src.core.ast_patcher import ASTPatchError, apply_ast_diff, sha256_text, validate_ast
from src.core.config import DEFAULT_DEV_MODEL, VeriEvolveConfig, get_workspace_root
from src.core.db import _row_to_candidate, init_db
from src.core.ollama_gateway import OllamaGateway, OllamaGatewayError
from src.core.schemas import ASTPatchOp, Candidate, TrackId
from src.evolution.genetic_ops import HybridEngine
from src.evolution.map_elites import MultiIslandMapElites
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import BEST_FIT_SOURCE, BinPackingProblem
from src.problems.sorting_networks import (
    LITERATURE_REFERENCE_BOUNDS,
    SortingNetworkProblem,
    build_insertion_network,
    compute_parallel_depth,
    format_network_source,
    validate_comparators,
)

ConfigId = Literal["B1", "B2", "B3", "B4", "B5"]
ALL_CONFIGS: tuple[ConfigId, ...] = ("B1", "B2", "B3", "B4", "B5")
ALL_TRACKS: tuple[TrackId, ...] = ("sorting_networks", "bin_packing")
DEFAULT_SEEDS: tuple[int, ...] = (42, 137, 2026)
HELD_OUT_SEEDS: tuple[int, ...] = (10042, 10043, 10044, 10045, 10046)
TRAIN_SEED_OFFSETS: tuple[int, ...] = (0, 17, 37)
TRACK_A_N_WIRES = 6
DEFAULT_NUM_PREDICT = 384


class AblationRecord(BaseModel):
    """Strict schema for a single seed-locked ablation run written to JSONL."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    config_id: ConfigId
    track: TrackId
    problem_instance: str
    seed: int
    model: str
    wall_clock_s: float
    total_candidates: int
    valid_candidates: int
    formally_proven_candidates: int
    formal_validity_rate: float
    pass_at_1: bool | None = None
    best_of_k: bool | None = None
    best_train_fitness: float | None = None
    best_size: float | None = None
    best_depth: float | None = None
    best_heldout_waste: float | None = None
    first_fit_heldout_waste: float | None = None
    best_fit_heldout_waste: float | None = None
    ffd_offline_heldout_waste: float | None = None
    optimality_gap_pct: float | None = None
    depth_gap_pct: float | None = None
    improvement_vs_best_fit_pct: float | None = None
    llm_calls: int
    tokens_in: int
    tokens_out: int
    voyager_primitives: int
    voyager_postmortems: int
    max_ollama_concurrency: int
    a2a_tasks_completed: int
    notes: str = ""


def _make_insertion_seed(run_id: str, seed: int) -> Candidate:
    ins = build_insertion_network(TRACK_A_N_WIRES)
    ins_src = format_network_source(TRACK_A_N_WIRES, ins)
    depth = compute_parallel_depth(TRACK_A_N_WIRES, ins)
    return Candidate(
        candidate_id=f"{run_id}_seed_ins",
        run_id=run_id,
        track="sorting_networks",
        problem_instance=f"sort_n{TRACK_A_N_WIRES}",
        island_id=0,
        generation=0,
        parent_ids=[],
        operator="seed_baseline",
        source_code=ins_src,
        ir_payload={"n_wires": TRACK_A_N_WIRES, "comparators": [[i, j] for i, j in ins]},
        diff_sha256=sha256_text(ins_src),
        seed=seed,
        behavior_descriptor=(float(len(ins)), float(depth)),
        fitness=-(len(ins) + 0.5 * depth),
    )


def _compute_heldout_baselines(
    capacity: float = 100.0, num_items: int = 128
) -> tuple[float, float, float]:
    eval_problem = BinPackingProblem(capacity=capacity, num_items=num_items)
    ff_vals: list[float] = []
    bf_vals: list[float] = []
    ffd_vals: list[float] = []
    for s in HELD_OUT_SEEDS:
        bl = eval_problem.compute_baselines(seed=s)
        ff_vals.append(bl["first_fit"].metrics["mean_waste_ratio"])
        bf_vals.append(bl["best_fit"].metrics["mean_waste_ratio"])
        ffd_vals.append(bl["first_fit_decreasing"].metrics["mean_waste_ratio"])
    return (
        sum(ff_vals) / len(ff_vals),
        sum(bf_vals) / len(bf_vals),
        sum(ffd_vals) / len(ffd_vals),
    )


def _eval_track_b_heldout(cand: Candidate) -> float:
    eval_problem = BinPackingProblem(capacity=100.0, num_items=128)
    vals: list[float] = []
    for s in HELD_OUT_SEEDS:
        out = eval_problem.evaluate(cand, seed=s)
        if not out.succeeded:
            return 1.0
        vals.append(out.metrics["mean_waste_ratio"])
    return sum(vals) / len(vals)


def _parse_llm_candidate(
    raw_text: str,
    *,
    track: TrackId,
    parent_source: str,
    parent_id: str,
    cand_id: str,
    run_id: str,
    seed: int,
) -> tuple[Candidate | None, str]:
    try:
        data = _extract_json_dict(raw_text)
        ops_raw = data.get("ops")
        comps_raw = data.get("comparators")
        ops: list[ASTPatchOp]
        if isinstance(ops_raw, list) and ops_raw:
            ops = [ASTPatchOp.model_validate(item) for item in ops_raw]
        elif track == "sorting_networks" and isinstance(comps_raw, list) and comps_raw:
            pairs = [
                (int(pair[0]), int(pair[1]))
                for pair in comps_raw
                if isinstance(pair, list) and len(pair) == 2
            ]
            canonical = validate_comparators(TRACK_A_N_WIRES, pairs)
            new_src = format_network_source(TRACK_A_N_WIRES, canonical)
            comp_fn = new_src.split("\n\n\n", 1)[1]
            ops = [
                ASTPatchOp(
                    op="replace_node",
                    target_symbol="get_comparators",
                    new_code=comp_fn,
                )
            ]
        else:
            return None, "missing_ops_or_comparators"

        patched_src, ast_diff = apply_ast_diff(
            parent_source,
            parent_candidate_id=parent_id,
            track=track,
            ops=ops,
            rationale=str(data.get("rationale", ""))[:500],
            raise_on_violation=False,
        )
        if not ast_diff.ast_gate_passed or not validate_ast(patched_src).passed:
            return None, "ast_rejected: " + "; ".join(ast_diff.ast_violations)[:200]
        return (
            Candidate(
                candidate_id=cand_id,
                run_id=run_id,
                track=track,
                problem_instance=(
                    f"sort_n{TRACK_A_N_WIRES}"
                    if track == "sorting_networks"
                    else "pack_cap100_n128"
                ),
                island_id=0,
                generation=1,
                parent_ids=[parent_id],
                operator="llm_ast_diff",
                source_code=patched_src,
                diff_sha256=sha256_text(patched_src),
                seed=seed,
                behavior_descriptor=(0.0, 0.0),
                fitness=-1_000.0,
            ),
            "",
        )
    except (ValueError, ASTPatchError, json.JSONDecodeError) as exc:
        return None, str(exc)[:200]


def _prompt_for_baseline(
    *,
    track: TrackId,
    parent_source: str,
    feedback: str = "",
) -> str:
    base = f"Track: {track}\nBaseline source:\n{parent_source.strip()}\n\n"
    if track == "sorting_networks":
        base += (
            f"Propose a valid {TRACK_A_N_WIRES}-wire sorting network as JSON: "
            '{"rationale": "...", "comparators": [[i, j], ...]}. '
            "All pairs must satisfy 0 <= i < j < 6. Aim for <= 12 comparators and low depth."
        )
    else:
        base += (
            "Propose an improved online bin-packing scoring function as JSON: "
            '{"rationale": "...", "ops": [{"op": "replace_node", "target_symbol": "score_bin", '
            '"new_code": "def score_bin(item: float, remaining: float, capacity: float, '
            'step: int, total_bins: int) -> float:\\n    return ..."}]}. '
            "Avoid division by zero."
        )
    if feedback:
        base += f"\n\nPrevious attempt execution feedback:\n{feedback}"
    return base


def _track_a_gaps(
    best_size: float | None, best_depth: float | None
) -> tuple[float | None, float | None]:
    opt_size, opt_depth = LITERATURE_REFERENCE_BOUNDS[TRACK_A_N_WIRES]
    size_gap = ((best_size - opt_size) / opt_size) * 100.0 if best_size is not None else None
    depth_gap = ((best_depth - opt_depth) / opt_depth) * 100.0 if best_depth is not None else None
    return size_gap, depth_gap


async def _run_b1_or_b2(
    *,
    config_id: Literal["B1", "B2"],
    track: TrackId,
    seed: int,
    model: str,
    run_dir: Path,
    k_samples: int,
    hypothesis_examples: int,
    ff_ho: float,
    bf_ho: float,
    ffd_ho: float,
    ollama_transport: httpx.AsyncBaseTransport | None,
) -> AblationRecord:
    t0 = time.perf_counter()
    run_id = f"abl_{config_id}_{track}_s{seed}"
    db_path = run_dir / "dbs" / f"{run_id}.db"
    gw = OllamaGateway(
        db_path=db_path,
        model=model,
        num_ctx=4096,
        num_predict=DEFAULT_NUM_PREDICT,
        timeout_s=120.0,
        max_retries=1,
        transport=ollama_transport,
    )
    if track == "sorting_networks":
        problem: SortingNetworkProblem | BinPackingProblem = SortingNetworkProblem(
            n_wires=TRACK_A_N_WIRES
        )
        parent_src = _make_insertion_seed(run_id, seed).source_code
    else:
        problem = BinPackingProblem(
            capacity=100.0, num_items=128, eval_seed_offsets=TRAIN_SEED_OFFSETS
        )
        parent_src = BEST_FIT_SOURCE

    valid_cnt = 0
    proven_cnt = 0
    pass_at_1 = False
    best_train_fit: float | None = None
    best_size: float | None = None
    best_depth: float | None = None
    best_proven_cand_b: Candidate | None = None
    feedback = ""

    for idx in range(k_samples):
        prompt = _prompt_for_baseline(
            track=track,
            parent_source=parent_src,
            feedback=feedback if config_id == "B2" else "",
        )
        temp = 0.6 if config_id == "B1" else 0.25
        try:
            llm_res = await gw.generate(
                prompt=prompt,
                system=_SYSTEM_PROMPT,
                json_mode=True,
                temperature=temp,
                seed=seed + idx * 17,
                num_predict=DEFAULT_NUM_PREDICT,
                run_id=run_id,
                agent_name=f"ablation_{config_id}",
            )
            cand, err = _parse_llm_candidate(
                llm_res.response_text,
                track=track,
                parent_source=parent_src,
                parent_id="baseline",
                cand_id=f"{run_id}_k{idx}",
                run_id=run_id,
                seed=seed,
            )
        except OllamaGatewayError as exc:
            cand, err = None, f"ollama_error: {exc}"

        if cand is None:
            if config_id == "B2":
                feedback = f"Parse/AST error: {err}"
            continue

        outcome = problem.evaluate(cand, seed=seed)
        if outcome.succeeded:
            valid_cnt += 1
        # Post-hoc formal verification (never fed back into B1 or B2!).
        ver = problem.verify(
            cand,
            timeout_ms=10_000,
            z3_seed=seed,
            hypothesis_examples=hypothesis_examples,
        )
        if ver.is_formally_proven:
            proven_cnt += 1
            if idx == 0:
                pass_at_1 = True
            if best_train_fit is None or outcome.fitness > best_train_fit:
                best_train_fit = outcome.fitness
                if track == "sorting_networks":
                    best_size, best_depth = outcome.behavior_descriptor
                else:
                    best_proven_cand_b = cand
        if config_id == "B2":
            if outcome.succeeded:
                feedback = (
                    f"Raw execution metrics={outcome.metrics}, fitness={outcome.fitness:.4f}. "
                    "Try to improve score further."
                )
                parent_src = cand.source_code
            else:
                feedback = f"Execution failed: {outcome.error_message}"

    wall_s = time.perf_counter() - t0
    size_gap, depth_gap = _track_a_gaps(best_size, best_depth)
    best_ho_waste: float | None = None
    opt_gap_pct = size_gap
    imp_vs_bf: float | None = None
    if track == "bin_packing" and best_proven_cand_b is not None:
        best_ho_waste = _eval_track_b_heldout(best_proven_cand_b)
        opt_gap_pct = ((ff_ho - best_ho_waste) / max(ff_ho, 1e-9)) * 100.0
        imp_vs_bf = ((bf_ho - best_ho_waste) / max(bf_ho, 1e-9)) * 100.0

    return AblationRecord(
        config_id=config_id,
        track=track,
        problem_instance=problem.problem_instance,
        seed=seed,
        model=model,
        wall_clock_s=round(wall_s, 3),
        total_candidates=k_samples,
        valid_candidates=valid_cnt,
        formally_proven_candidates=proven_cnt,
        formal_validity_rate=round(proven_cnt / max(k_samples, 1), 6),
        pass_at_1=pass_at_1,
        best_of_k=(proven_cnt > 0),
        best_train_fitness=best_train_fit,
        best_size=best_size,
        best_depth=best_depth,
        best_heldout_waste=round(best_ho_waste, 6) if best_ho_waste is not None else None,
        first_fit_heldout_waste=round(ff_ho, 6) if track == "bin_packing" else None,
        best_fit_heldout_waste=round(bf_ho, 6) if track == "bin_packing" else None,
        ffd_offline_heldout_waste=round(ffd_ho, 6) if track == "bin_packing" else None,
        optimality_gap_pct=round(opt_gap_pct, 4) if opt_gap_pct is not None else None,
        depth_gap_pct=round(depth_gap, 4) if depth_gap is not None else None,
        improvement_vs_best_fit_pct=round(imp_vs_bf, 4) if imp_vs_bf is not None else None,
        llm_calls=gw.metrics.total_calls,
        tokens_in=gw.metrics.total_tokens_in,
        tokens_out=gw.metrics.total_tokens_out,
        voyager_primitives=0,
        voyager_postmortems=0,
        max_ollama_concurrency=gw.metrics.max_observed_concurrency,
        a2a_tasks_completed=0,
        notes="no_feedback_samples" if config_id == "B1" else "raw_exec_feedback_only",
    )


async def _run_b3(
    *,
    track: TrackId,
    seed: int,
    model: str,
    run_dir: Path,
    generations: int,
    children_per_island: int,
    hypothesis_examples: int,
    ff_ho: float,
    bf_ho: float,
    ffd_ho: float,
) -> AblationRecord:
    t0 = time.perf_counter()
    run_id = f"abl_B3_{track}_s{seed}"
    db_path = run_dir / "dbs" / f"{run_id}.db"
    conn = init_db(db_path)
    try:
        if track == "sorting_networks":
            problem: SortingNetworkProblem | BinPackingProblem = SortingNetworkProblem(
                n_wires=TRACK_A_N_WIRES
            )
            init_cands: list[Candidate] | None = [_make_insertion_seed(run_id, seed)]
        else:
            problem = BinPackingProblem(
                capacity=100.0, num_items=128, eval_seed_offsets=TRAIN_SEED_OFFSETS
            )
            init_cands = None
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
            plateau_window=2,
            migration_interval=3,
            hypothesis_examples=hypothesis_examples,
            llm_hook=None,
        )
        res = await engine.run(
            generations=generations,
            children_per_island=children_per_island,
            enable_z3_repair=True,
            initial_candidates=init_cands,
        )
        elites = archive.get_all_elites()
        valid_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM candidates WHERE run_id = ? AND fitness > -999.0;",
                (run_id,),
            ).fetchone()[0]
        )
        best_size: float | None = None
        best_depth: float | None = None
        best_ho_waste: float | None = None
        if elites:
            best = max(elites, key=lambda c: (c.fitness, c.candidate_id))
            if track == "sorting_networks":
                best_size, best_depth = best.behavior_descriptor
            else:
                best_ho_waste = _eval_track_b_heldout(best)
        wall_s = time.perf_counter() - t0
        size_gap, depth_gap = _track_a_gaps(best_size, best_depth)
        opt_gap = size_gap
        imp_bf: float | None = None
        if track == "bin_packing" and best_ho_waste is not None:
            opt_gap = ((ff_ho - best_ho_waste) / max(ff_ho, 1e-9)) * 100.0
            imp_bf = ((bf_ho - best_ho_waste) / max(bf_ho, 1e-9)) * 100.0
        total_c = res.snapshot.total_candidates
        proven_c = res.snapshot.total_proven
        return AblationRecord(
            config_id="B3",
            track=track,
            problem_instance=problem.problem_instance,
            seed=seed,
            model=model,
            wall_clock_s=round(wall_s, 3),
            total_candidates=total_c,
            valid_candidates=valid_cnt,
            formally_proven_candidates=proven_c,
            formal_validity_rate=round(proven_c / max(total_c, 1), 6),
            best_train_fitness=res.snapshot.best_fitness,
            best_size=best_size,
            best_depth=best_depth,
            best_heldout_waste=round(best_ho_waste, 6) if best_ho_waste is not None else None,
            first_fit_heldout_waste=round(ff_ho, 6) if track == "bin_packing" else None,
            best_fit_heldout_waste=round(bf_ho, 6) if track == "bin_packing" else None,
            ffd_offline_heldout_waste=round(ffd_ho, 6) if track == "bin_packing" else None,
            optimality_gap_pct=round(opt_gap, 4) if opt_gap is not None else None,
            depth_gap_pct=round(depth_gap, 4) if depth_gap is not None else None,
            improvement_vs_best_fit_pct=round(imp_bf, 4) if imp_bf is not None else None,
            llm_calls=0,
            tokens_in=0,
            tokens_out=0,
            voyager_primitives=lib.count_skills(track=track, kind="verified_primitive"),
            voyager_postmortems=lib.count_skills(track=track, kind="failure_postmortem"),
            max_ollama_concurrency=0,
            a2a_tasks_completed=0,
            notes="pure_cpu_map_elites_zero_llm",
        )
    finally:
        conn.close()


async def _run_b4_or_b5(
    *,
    config_id: Literal["B4", "B5"],
    track: TrackId,
    seed: int,
    model: str,
    run_dir: Path,
    generations: int,
    children_per_island: int,
    max_llm_hook_calls: int,
    hypothesis_examples: int,
    ff_ho: float,
    bf_ho: float,
    ffd_ho: float,
    ollama_transport: httpx.AsyncBaseTransport | None,
) -> AblationRecord:
    t0 = time.perf_counter()
    run_id = f"abl_{config_id}_{track}_s{seed}"
    db_path = run_dir / "dbs" / f"{run_id}.db"
    log_dir = run_dir / "logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg = VeriEvolveConfig(
        workspace_root=get_workspace_root(),
        db_path=db_path.resolve(),
        jsonl_log_path=(log_dir / "events.jsonl").resolve(),
        span_log_path=(log_dir / "spans.jsonl").resolve(),
        active_model=model,
        ollama_num_predict=DEFAULT_NUM_PREDICT,
        ollama_timeout_s=120.0,
    )
    enable_full = config_id == "B5"

    mesh, mcp_pool, gw, tel = create_in_process_mesh(
        config=cfg,
        ollama_transport=ollama_transport,
        use_ephemeral_ports=True,
    )
    await mesh.start()
    try:
        resp = await send_a2a_skill(
            base_url=mesh.urls["orchestrator"],
            skill="run_evolution",
            payload={
                "run_id": run_id,
                "track": track,
                "seed": seed,
                "generations": generations,
                "children_per_island": children_per_island,
                "plateau_window": 2,
                "migration_interval": 3,
                "n_wires": TRACK_A_N_WIRES,
                "eval_seed_offsets": list(TRAIN_SEED_OFFSETS) if track == "bin_packing" else [0],
                "hypothesis_examples": hypothesis_examples,
                "seed_mode": "insertion_only" if track == "sorting_networks" else "all_baselines",
                "enable_voyager": enable_full,
                "enable_counterexample_repair": enable_full,
                "max_llm_hook_calls": max_llm_hook_calls,
            },
            context_id=run_id,
            timeout_s=600.0,
            max_retries=1,
        )
        if not resp.succeeded:
            raise RuntimeError(f"{run_id} failed: {resp.payload}")
    finally:
        await mesh.stop()
        await mcp_pool.close()
        tel.shutdown()

    wall_s = time.perf_counter() - t0
    conn = init_db(db_path)
    try:
        snap_raw = resp.payload["snapshot"]
        assert isinstance(snap_raw, dict)
        total_c = int(str(snap_raw["total_candidates"]))
        proven_c = int(str(snap_raw["total_proven"]))
        valid_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM candidates WHERE run_id = ? AND fitness > -999.0;",
                (run_id,),
            ).fetchone()[0]
        )
        best_row = conn.execute(
            """
            SELECT c.*
            FROM map_elites_cells m
            JOIN candidates c ON c.candidate_id = m.candidate_id
            WHERE m.run_id = ?
            ORDER BY m.fitness DESC, m.candidate_id ASC
            LIMIT 1;
            """,
            (run_id,),
        ).fetchone()
        best_size: float | None = None
        best_depth: float | None = None
        best_ho_waste: float | None = None
        best_fit: float | None = None
        if best_row is not None:
            best_cand = _row_to_candidate(best_row)
            best_fit = best_cand.fitness
            if track == "sorting_networks":
                best_size, best_depth = best_cand.behavior_descriptor
            else:
                best_ho_waste = _eval_track_b_heldout(best_cand)
        a2a_done = int(
            conn.execute(
                "SELECT COUNT(*) FROM a2a_tasks WHERE context_id = ? "
                "AND state = 'TASK_STATE_COMPLETED';",
                (run_id,),
            ).fetchone()[0]
        )
        lib = VoyagerSkillLibrary(conn)
        prim_cnt = lib.count_skills(track=track, kind="verified_primitive") if enable_full else 0
        pm_cnt = lib.count_skills(track=track, kind="failure_postmortem") if enable_full else 0
    finally:
        conn.close()

    size_gap, depth_gap = _track_a_gaps(best_size, best_depth)
    opt_gap = size_gap
    imp_bf: float | None = None
    if track == "bin_packing" and best_ho_waste is not None:
        opt_gap = ((ff_ho - best_ho_waste) / max(ff_ho, 1e-9)) * 100.0
        imp_bf = ((bf_ho - best_ho_waste) / max(bf_ho, 1e-9)) * 100.0

    return AblationRecord(
        config_id=config_id,
        track=track,
        problem_instance=(
            f"sort_n{TRACK_A_N_WIRES}" if track == "sorting_networks" else "pack_cap100_n128"
        ),
        seed=seed,
        model=model,
        wall_clock_s=round(wall_s, 3),
        total_candidates=total_c,
        valid_candidates=valid_cnt,
        formally_proven_candidates=proven_c,
        formal_validity_rate=round(proven_c / max(total_c, 1), 6),
        best_train_fitness=best_fit,
        best_size=best_size,
        best_depth=best_depth,
        best_heldout_waste=round(best_ho_waste, 6) if best_ho_waste is not None else None,
        first_fit_heldout_waste=round(ff_ho, 6) if track == "bin_packing" else None,
        best_fit_heldout_waste=round(bf_ho, 6) if track == "bin_packing" else None,
        ffd_offline_heldout_waste=round(ffd_ho, 6) if track == "bin_packing" else None,
        optimality_gap_pct=round(opt_gap, 4) if opt_gap is not None else None,
        depth_gap_pct=round(depth_gap, 4) if depth_gap is not None else None,
        improvement_vs_best_fit_pct=round(imp_bf, 4) if imp_bf is not None else None,
        llm_calls=gw.metrics.total_calls,
        tokens_in=gw.metrics.total_tokens_in,
        tokens_out=gw.metrics.total_tokens_out,
        voyager_primitives=prim_cnt,
        voyager_postmortems=pm_cnt,
        max_ollama_concurrency=gw.metrics.max_observed_concurrency,
        a2a_tasks_completed=a2a_done,
        notes="no_voyager_no_ce_repair" if config_id == "B4" else "full_verievolve",
    )


def _load_completed_keys(results_path: Path) -> set[tuple[str, str, int]]:
    keys: set[tuple[str, str, int]] = set()
    if not results_path.is_file():
        return keys
    for line in results_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = AblationRecord.model_validate_json(line)
        keys.add((rec.config_id, rec.track, rec.seed))
    return keys


def _append_record(results_path: Path, record: AblationRecord) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as fh:
        fh.write(record.model_dump_json() + "\n")
        fh.flush()
        os.fsync(fh.fileno())


async def run_suite(
    *,
    output_dir: Path,
    model: str = DEFAULT_DEV_MODEL,
    configs: tuple[ConfigId, ...] = ALL_CONFIGS,
    tracks: tuple[TrackId, ...] = ALL_TRACKS,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    generations: int = 6,
    children_per_island: int = 4,
    k_samples: int = 4,
    max_llm_hook_calls: int = 2,
    hypothesis_examples: int = 25,
    resume: bool = True,
    ollama_transport: httpx.AsyncBaseTransport | None = None,
) -> list[AblationRecord]:
    """Execute the configured ablation matrix with incremental JSONL persistence."""
    results_path = output_dir / "ablations_results.jsonl"
    completed = _load_completed_keys(results_path) if resume else set()
    if not resume and results_path.exists():
        results_path.unlink()

    ff_ho, bf_ho, ffd_ho = _compute_heldout_baselines()
    emitted: list[AblationRecord] = []

    for track in tracks:
        for config_id in configs:
            for seed in seeds:
                key = (config_id, track, seed)
                if key in completed:
                    print(f"[SKIP] {config_id} | {track} | seed={seed} (already in JSONL)")
                    continue
                print(f"[RUN ] {config_id} | {track} | seed={seed} | model={model}", flush=True)
                if config_id in {"B1", "B2"}:
                    rec = await _run_b1_or_b2(
                        config_id=config_id,
                        track=track,
                        seed=seed,
                        model=model,
                        run_dir=output_dir,
                        k_samples=k_samples,
                        hypothesis_examples=hypothesis_examples,
                        ff_ho=ff_ho,
                        bf_ho=bf_ho,
                        ffd_ho=ffd_ho,
                        ollama_transport=ollama_transport,
                    )
                elif config_id == "B3":
                    rec = await _run_b3(
                        track=track,
                        seed=seed,
                        model=model,
                        run_dir=output_dir,
                        generations=generations,
                        children_per_island=children_per_island,
                        hypothesis_examples=hypothesis_examples,
                        ff_ho=ff_ho,
                        bf_ho=bf_ho,
                        ffd_ho=ffd_ho,
                    )
                else:
                    rec = await _run_b4_or_b5(
                        config_id=config_id,
                        track=track,
                        seed=seed,
                        model=model,
                        run_dir=output_dir,
                        generations=generations,
                        children_per_island=children_per_island,
                        max_llm_hook_calls=max_llm_hook_calls,
                        hypothesis_examples=hypothesis_examples,
                        ff_ho=ff_ho,
                        bf_ho=bf_ho,
                        ffd_ho=ffd_ho,
                        ollama_transport=ollama_transport,
                    )
                _append_record(results_path, rec)
                emitted.append(rec)
                print(
                    f"[DONE] {config_id} | {track} | seed={seed} | "
                    f"t={rec.wall_clock_s:.1f}s | valid={rec.formal_validity_rate:.3f} | "
                    f"llm={rec.llm_calls} (tok={rec.tokens_in}/{rec.tokens_out}) | "
                    f"size={rec.best_size} depth={rec.best_depth} ho={rec.best_heldout_waste}",
                    flush=True,
                )
    return emitted


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run VeriEvolve 5-config ablation harness.")
    p.add_argument("--output-dir", default="benchmarks/raw_runs")
    p.add_argument("--model", default=DEFAULT_DEV_MODEL)
    p.add_argument("--configs", default=",".join(ALL_CONFIGS))
    p.add_argument("--tracks", default=",".join(ALL_TRACKS))
    p.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--children-per-island", type=int, default=4)
    p.add_argument("--k-samples", type=int, default=4)
    p.add_argument("--max-llm-hook-calls", type=int, default=2)
    p.add_argument("--hypothesis-examples", type=int, default=25)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.set_defaults(resume=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configs_raw = [c.strip() for c in args.configs.split(",") if c.strip()]
    tracks_raw = [t.strip() for t in args.tracks.split(",") if t.strip()]
    configs: list[ConfigId] = [c for c in ALL_CONFIGS if c in configs_raw]
    tracks: list[TrackId] = [t for t in ALL_TRACKS if t in tracks_raw]
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    asyncio.run(
        run_suite(
            output_dir=Path(args.output_dir),
            model=args.model,
            configs=tuple(configs),
            tracks=tuple(tracks),
            seeds=seeds,
            generations=args.generations,
            children_per_island=args.children_per_island,
            k_samples=args.k_samples,
            max_llm_hook_calls=args.max_llm_hook_calls,
            hypothesis_examples=args.hypothesis_examples,
            resume=args.resume,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
