"""Production CLI entrypoint for VeriEvolve (`python -m src.cli`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")

from src.agents.common import MCPClientPool, send_a2a_skill
from src.agents.orchestrator_a2a import create_in_process_mesh
from src.agents.task_store import CheckpointStore
from src.core.config import DEFAULT_DEV_MODEL, VeriEvolveConfig, get_workspace_root
from src.core.db import _row_to_candidate, init_db
from src.core.schemas import TrackId
from src.evolution.map_elites import MultiIslandMapElites, compute_pareto_frontier
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import BinPackingProblem


def _parse_instance(track: TrackId, instance: str) -> tuple[int, list[int]]:
    if track == "sorting_networks":
        digits = "".join(ch for ch in instance if ch.isdigit())
        n_wires = int(digits) if digits else 6
        if n_wires not in {6, 8, 9, 10}:
            raise ValueError(f"Unsupported sorting_networks instance '{instance}' (use n6/8/9/10).")
        return n_wires, [0]
    return 6, [0, 17, 37]


def _make_runtime_config(
    *,
    db_path: Path,
    model: str,
    log_dir: Path,
) -> VeriEvolveConfig:
    log_dir.mkdir(parents=True, exist_ok=True)
    return VeriEvolveConfig(
        workspace_root=get_workspace_root(),
        db_path=db_path.resolve(),
        jsonl_log_path=(log_dir / "events.jsonl").resolve(),
        span_log_path=(log_dir / "spans.jsonl").resolve(),
        active_model=model,
        ollama_timeout_s=120.0,
    )


def _resolve_db_path(db_path: Path) -> Path:
    return db_path.resolve()


async def certify_elites_in_docker(
    *,
    db_path: Path,
    run_id: str,
    top_k: int = 3,
    timeout_s: float = 10.0,
) -> dict[str, object]:
    """Re-execute the top-K verified elites inside hardened `--sandbox=docker` via MCP stdio."""
    resolved_db = _resolve_db_path(db_path)
    conn = init_db(resolved_db)
    try:
        rows = conn.execute(
            """
            SELECT c.*
            FROM map_elites_cells m
            JOIN candidates c ON c.candidate_id = m.candidate_id
            WHERE m.run_id = ?
            ORDER BY m.fitness DESC, m.candidate_id ASC
            LIMIT ?;
            """,
            (run_id, max(1, min(top_k, 20))),
        ).fetchall()
        elites = [_row_to_candidate(r) for r in rows]
    finally:
        conn.close()

    if not elites:
        return {
            "run_id": run_id,
            "backend": "docker",
            "certified_count": 0,
            "total_checked": 0,
            "all_passed": False,
            "results": [],
        }

    pool = MCPClientPool(workspace_root=get_workspace_root(), db_path=resolved_db)
    results: list[dict[str, object]] = []
    try:
        for cand in elites:
            exec_res = await pool.call_tool(
                "sandbox",
                "execute_candidate",
                {
                    "source_code": cand.source_code,
                    "track": cand.track,
                    "problem_instance": cand.problem_instance,
                    "candidate_id": cand.candidate_id,
                    "backend": "docker",
                    "timeout_s": timeout_s,
                    "memory_mb": 256,
                    "seed": cand.seed,
                },
            )
            results.append(
                {
                    "candidate_id": cand.candidate_id,
                    "track": cand.track,
                    "behavior": list(cand.behavior_descriptor),
                    "is_formally_proven": bool(
                        cand.verification is not None and cand.verification.is_formally_proven
                    ),
                    "docker_succeeded": bool(exec_res.get("succeeded", False)),
                    "docker_backend": str(exec_res.get("backend", "")),
                    "docker_wall_time_ms": float(str(exec_res.get("wall_time_ms", 0.0))),
                    "docker_metrics": exec_res.get("metrics", {}),
                    "error_code": exec_res.get("error_code"),
                    "error_message": exec_res.get("error_message"),
                }
            )
    finally:
        await pool.close()

    passed_count = sum(1 for r in results if r["docker_succeeded"])
    return {
        "run_id": run_id,
        "backend": "docker",
        "certified_count": passed_count,
        "total_checked": len(results),
        "all_passed": passed_count == len(results),
        "results": results,
    }


def inspect_run(*, db_path: Path, run_id: str) -> dict[str, object]:
    """Return structured archive, Pareto frontier, Voyager skills, and checkpoint state."""
    resolved_db = Path(os.path.abspath(str(db_path)))
    conn = init_db(resolved_db)
    try:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?;", (run_id,)).fetchone()
        if row is None:
            raise ValueError(f"Run '{run_id}' not found in '{db_path}'.")
        track_raw = str(row["track"])
        track: TrackId = "sorting_networks" if track_raw == "sorting_networks" else "bin_packing"
        archive = MultiIslandMapElites(
            conn,
            run_id=run_id,
            track=track,
            problem_instance=str(row["problem_instance"]),
            seed=int(row["seed"]),
        )
        snap = archive.snapshot()
        elites = archive.get_all_elites()
        frontier = compute_pareto_frontier(elites)
        lib = VoyagerSkillLibrary(conn)
        ckpt = CheckpointStore(db_path).load(run_id)
        max_gen_row = conn.execute(
            "SELECT MAX(generation) AS mg FROM candidates WHERE run_id = ?;",
            (run_id,),
        ).fetchone()
        max_gen = int(max_gen_row["mg"]) if max_gen_row and max_gen_row["mg"] is not None else 0
        task_cnt = int(
            conn.execute(
                "SELECT COUNT(*) FROM a2a_tasks WHERE context_id = ?;", (run_id,)
            ).fetchone()[0]
        )
        return {
            "run_id": run_id,
            "track": track,
            "problem_instance": str(row["problem_instance"]),
            "seed": int(row["seed"]),
            "max_generation": max_gen,
            "checkpoint_generation": ckpt.generation if ckpt is not None else None,
            "a2a_task_count": task_cnt,
            "voyager_primitives": lib.count_skills(track=track, kind="verified_primitive"),
            "voyager_postmortems": lib.count_skills(track=track, kind="failure_postmortem"),
            "snapshot": snap.model_dump(mode="json"),
            "pareto_frontier": [
                {
                    "candidate_id": c.candidate_id,
                    "behavior": list(c.behavior_descriptor),
                    "fitness": c.fitness,
                    "operator": c.operator,
                    "is_formally_proven": bool(
                        c.verification is not None and c.verification.is_formally_proven
                    ),
                }
                for c in frontier
            ],
        }
    finally:
        conn.close()


def _compute_track_b_held_out(db_path: Path, run_id: str, base_seed: int) -> dict[str, object]:
    resolved_db = Path(os.path.abspath(str(db_path)))
    conn = init_db(resolved_db)
    try:
        rows = conn.execute(
            """
            SELECT c.*
            FROM map_elites_cells m
            JOIN candidates c ON c.candidate_id = m.candidate_id
            WHERE m.run_id = ?
            ORDER BY m.fitness DESC, m.candidate_id ASC
            LIMIT 5;
            """,
            (run_id,),
        ).fetchall()
        top_elites = [_row_to_candidate(r) for r in rows]
    finally:
        conn.close()

    if not top_elites:
        return {}
    held_out_seeds = [base_seed + 10_000 + i for i in range(5)]
    eval_problem = BinPackingProblem(capacity=100.0, num_items=128)
    ff_vals: list[float] = []
    bf_vals: list[float] = []
    ffd_vals: list[float] = []
    for s in held_out_seeds:
        bl = eval_problem.compute_baselines(seed=s)
        ff_vals.append(bl["first_fit"].metrics["mean_waste_ratio"])
        bf_vals.append(bl["best_fit"].metrics["mean_waste_ratio"])
        ffd_vals.append(bl["first_fit_decreasing"].metrics["mean_waste_ratio"])

    top1_ho = sum(
        eval_problem.evaluate(top_elites[0], seed=s).metrics["mean_waste_ratio"]
        for s in held_out_seeds
    ) / len(held_out_seeds)
    top5_best_ho = min(
        sum(eval_problem.evaluate(c, seed=s).metrics["mean_waste_ratio"] for s in held_out_seeds)
        / len(held_out_seeds)
        for c in top_elites
    )
    return {
        "held_out_seeds": held_out_seeds,
        "first_fit_mean_waste": round(sum(ff_vals) / len(ff_vals), 6),
        "best_fit_mean_waste": round(sum(bf_vals) / len(bf_vals), 6),
        "ffd_offline_mean_waste": round(sum(ffd_vals) / len(ffd_vals), 6),
        "evolved_top1_mean_waste": round(top1_ho, 6),
        "evolved_top5_best_mean_waste": round(top5_best_ho, 6),
    }


async def _cmd_run(args: argparse.Namespace) -> int:
    track: TrackId = args.track
    n_wires, eval_offsets = _parse_instance(track, args.instance)
    run_id: str = args.run_id or f"run_{track}_{args.instance}_s{args.seed}"
    db_path = Path(args.db_path)
    log_dir = db_path.parent / f"{db_path.stem}_logs"
    cfg = _make_runtime_config(db_path=db_path, model=args.model, log_dir=log_dir)

    mesh, mcp_pool, gw, tel = create_in_process_mesh(
        config=cfg, use_ephemeral_ports=bool(args.ephemeral_ports)
    )
    await mesh.start()
    try:
        resp = await send_a2a_skill(
            base_url=mesh.urls["orchestrator"],
            skill="run_evolution",
            payload={
                "run_id": run_id,
                "track": track,
                "seed": args.seed,
                "generations": args.generations,
                "children_per_island": args.children_per_island,
                "plateau_window": args.plateau_window,
                "migration_interval": args.migration_interval,
                "n_wires": n_wires,
                "eval_seed_offsets": eval_offsets,
                "hypothesis_examples": args.hypothesis_examples,
                "seed_mode": args.seed_mode,
            },
            context_id=run_id,
            timeout_s=600.0,
            max_retries=1,
        )
        output: dict[str, object] = {
            "command": "run",
            "succeeded": resp.succeeded,
            "state": resp.state,
            "model": cfg.active_model,
            "max_ollama_concurrency": gw.metrics.max_observed_concurrency,
            "ollama_calls": gw.metrics.total_calls,
            "payload": resp.payload,
        }
        if track == "bin_packing" and resp.succeeded:
            output["held_out_eval"] = _compute_track_b_held_out(db_path, run_id, args.seed)
    finally:
        await mesh.stop()
        await mcp_pool.close()
        tel.shutdown()

    if args.certify_docker and resp.succeeded:
        output["docker_certification"] = await certify_elites_in_docker(
            db_path=db_path, run_id=run_id, top_k=args.top_k
        )
    sys.stdout.write(json.dumps(output, indent=2) + "\n")
    return 0 if resp.succeeded else 1


async def _cmd_resume(args: argparse.Namespace) -> int:
    db_path = Path(args.db_path)
    ckpt = CheckpointStore(db_path).load(args.run_id)
    if ckpt is None:
        sys.stderr.write(f"No checkpoint found for run_id='{args.run_id}' in '{db_path}'.\n")
        return 1
    log_dir = db_path.parent / f"{db_path.stem}_logs"
    cfg = _make_runtime_config(db_path=db_path, model=args.model, log_dir=log_dir)
    target_gens = ckpt.generation + args.extra_generations

    mesh, mcp_pool, gw, tel = create_in_process_mesh(
        config=cfg, use_ephemeral_ports=bool(args.ephemeral_ports)
    )
    await mesh.start()
    try:
        resp = await send_a2a_skill(
            base_url=mesh.urls["orchestrator"],
            skill="resume_checkpoint",
            payload={
                "run_id": args.run_id,
                "target_generations": target_gens,
                "children_per_island": args.children_per_island,
                "plateau_window": args.plateau_window,
                "migration_interval": args.migration_interval,
                "hypothesis_examples": args.hypothesis_examples,
            },
            context_id=args.run_id,
            timeout_s=600.0,
            max_retries=1,
        )
        out = {
            "command": "resume",
            "succeeded": resp.succeeded,
            "state": resp.state,
            "model": cfg.active_model,
            "max_ollama_concurrency": gw.metrics.max_observed_concurrency,
            "payload": resp.payload,
        }
        sys.stdout.write(json.dumps(out, indent=2) + "\n")
        return 0 if resp.succeeded else 1
    finally:
        await mesh.stop()
        await mcp_pool.close()
        tel.shutdown()


async def _cmd_certify(args: argparse.Namespace) -> int:
    result = await certify_elites_in_docker(
        db_path=Path(args.db_path),
        run_id=args.run_id,
        top_k=args.top_k,
        timeout_s=args.timeout_s,
    )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0 if bool(result["all_passed"]) else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    result = inspect_run(db_path=Path(args.db_path), run_id=args.run_id)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verievolve",
        description="VeriEvolve Neuro-Symbolic Discovery CLI (A2A + MCP + Z3 + Voyager).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run an autonomous evolution session over the A2A mesh.")
    p_run.add_argument("--track", choices=["sorting_networks", "bin_packing"], required=True)
    p_run.add_argument("--instance", required=True)
    p_run.add_argument("--run-id", default="")
    p_run.add_argument("--generations", type=int, default=6)
    p_run.add_argument("--children-per-island", type=int, default=4)
    p_run.add_argument("--plateau-window", type=int, default=2)
    p_run.add_argument("--migration-interval", type=int, default=3)
    p_run.add_argument("--seed", type=int, default=42)
    p_run.add_argument("--hypothesis-examples", type=int, default=30)
    p_run.add_argument(
        "--seed-mode", choices=["all_baselines", "insertion_only"], default="insertion_only"
    )
    p_run.add_argument("--model", default=DEFAULT_DEV_MODEL)
    p_run.add_argument("--db-path", default="runs/phase5_demo.db")
    p_run.add_argument("--certify-docker", action="store_true")
    p_run.add_argument("--top-k", type=int, default=3)
    p_run.add_argument("--ephemeral-ports", action="store_true")

    p_res = sub.add_parser("resume", help="Resume an interrupted run from its SQLite checkpoint.")
    p_res.add_argument("--run-id", required=True)
    p_res.add_argument("--db-path", default="runs/phase5_demo.db")
    p_res.add_argument("--extra-generations", type=int, default=2)
    p_res.add_argument("--children-per-island", type=int, default=3)
    p_res.add_argument("--plateau-window", type=int, default=2)
    p_res.add_argument("--migration-interval", type=int, default=3)
    p_res.add_argument("--hypothesis-examples", type=int, default=30)
    p_res.add_argument("--model", default=DEFAULT_DEV_MODEL)
    p_res.add_argument("--ephemeral-ports", action="store_true")

    p_cert = sub.add_parser("certify", help="Re-execute top-K elites in hardened Docker.")
    p_cert.add_argument("--run-id", required=True)
    p_cert.add_argument("--db-path", default="runs/phase5_demo.db")
    p_cert.add_argument("--top-k", type=int, default=3)
    p_cert.add_argument("--timeout-s", type=float, default=10.0)

    p_insp = sub.add_parser("inspect", help="Inspect archive, Pareto frontier, and Voyager state.")
    p_insp.add_argument("--run-id", required=True)
    p_insp.add_argument("--db-path", default="runs/phase5_demo.db")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return asyncio.run(_cmd_run(args))
    if args.command == "resume":
        return asyncio.run(_cmd_resume(args))
    if args.command == "certify":
        return asyncio.run(_cmd_certify(args))
    if args.command == "inspect":
        return _cmd_inspect(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
