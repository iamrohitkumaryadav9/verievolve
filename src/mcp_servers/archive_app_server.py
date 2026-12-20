"""MCP v2 Archive Inspector & Interactive MCP App server (`ui://verievolve/archive.html`)."""

from __future__ import annotations

import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, Field

from src.core.ast_patcher import ASTPatchError, apply_ast_diff, sha256_text
from src.core.config import VeriEvolveConfig
from src.core.db import (
    ensure_run,
    get_candidate,
    init_db,
    insert_candidate,
)
from src.core.schemas import (
    ASTPatchOp,
    Candidate,
    SkillEntry,
    SkillKind,
    TrackId,
    VerificationResult,
    utc_now,
)
from src.core.telemetry import TelemetryRuntime
from src.evolution.map_elites import (
    compute_pareto_frontier,
    is_eligible_for_elite,
    quantize_behavior,
)
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import BinPackingProblem
from src.problems.sorting_networks import SortingNetworkProblem, parse_network_from_source

APP_URI = "ui://verievolve/archive.html"
APP_MIME = "text/html;profile=mcp-app"
MAX_APP_HTML_BYTES = 10 * 1024 * 1024

_INLINE_DASHBOARD_META: dict[str, Any] = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "VeriEvolve Archive"},
            {"type": "global", "title": "VeriEvolve Archive"},
        ]
    },
}
_APP_ONLY_META: dict[str, Any] = {"ui": {"visibility": ["app"]}}
_APP_RESOURCE_META: dict[str, Any] = {
    "ui": {
        "prefersBorder": True,
        "csp": {
            "connectDomains": [],
            "resourceDomains": [],
            "frameDomains": [],
            "baseUriDomains": [],
        },
    }
}


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    run_id: str
    track: str
    problem_instance: str
    status: str
    total_candidates: int
    proven_candidates: int
    best_fitness: float | None


class ArchiveSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    active_run_id: str | None
    runs: list[RunSummary]
    total_candidates: int
    total_proven: int
    total_skills: int
    best_fitness: float | None


class GridCellView(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    island_id: int
    cell_x: int
    cell_y: int
    candidate_id: str
    fitness: float
    behavior_x: float
    behavior_y: float
    is_formally_proven: bool
    operator: str
    generation: int


class ConvergencePoint(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    generation: int
    best_fitness: float
    proven_count: int


class LineageNode(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    candidate_id: str
    parent_ids: list[str]
    generation: int
    island_id: int
    operator: str
    fitness: float
    is_formally_proven: bool


class LineageGraph(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    root_candidate_id: str
    nodes: list[LineageNode]


class DashboardPayload(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    summary: ArchiveSummary
    cells: list[GridCellView]
    convergence: list[ConvergencePoint]
    lineage: list[LineageNode]


class ElitesGridPage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    run_id: str | None
    page: int
    page_size: int
    total_cells: int
    cells: list[GridCellView]


class CandidateDetail(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    found: bool
    candidate: Candidate | None = None
    counterexample_summary: str = ""


class OracleSubmissionResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    accepted: bool
    promoted_to_archive: bool
    candidate_id: str | None = None
    ast_gate_passed: bool
    ast_violations: list[str] = Field(default_factory=list)
    verification: VerificationResult | None = None
    fitness: float | None = None
    reason: str


def _default_app_html_path(workspace_root: Path) -> Path:
    return workspace_root / "ui" / "archive_app" / "dist" / "archive.html"


def _load_archive_summary(
    conn: sqlite3.Connection,
    *,
    run_id: str | None = None,
    track: TrackId | None = None,
) -> ArchiveSummary:
    params: list[object] = []
    where = ""
    if track is not None:
        where = "WHERE r.track = ?"
        params.append(track)
    rows = conn.execute(
        f"""
        SELECT r.run_id, r.track, r.problem_instance, r.status,
               COUNT(c.candidate_id) AS total_cands,
               COALESCE(SUM(c.is_formally_proven), 0) AS proven_cands,
               MAX(c.fitness) AS best_fit
        FROM runs r
        LEFT JOIN candidates c ON c.run_id = r.run_id
        {where}
        GROUP BY r.run_id
        ORDER BY r.updated_at DESC
        LIMIT 50;
        """,  # noqa: S608 - where is hardcoded literal clause using '?' binding
        params,
    ).fetchall()
    runs: list[RunSummary] = [
        RunSummary(
            run_id=str(row["run_id"]),
            track=str(row["track"]),
            problem_instance=str(row["problem_instance"]),
            status=str(row["status"]),
            total_candidates=int(row["total_cands"]),
            proven_candidates=int(row["proven_cands"]),
            best_fitness=float(row["best_fit"]) if row["best_fit"] is not None else None,
        )
        for row in rows
    ]
    chosen_run = run_id or (runs[0].run_id if runs else None)
    skill_cnt = int(conn.execute("SELECT COUNT(*) FROM skills;").fetchone()[0])
    total_cands = sum(r.total_candidates for r in runs)
    total_proven = sum(r.proven_candidates for r in runs)
    best_vals = [r.best_fitness for r in runs if r.best_fitness is not None]
    return ArchiveSummary(
        active_run_id=chosen_run,
        runs=runs,
        total_candidates=total_cands,
        total_proven=total_proven,
        total_skills=skill_cnt,
        best_fitness=max(best_vals) if best_vals else None,
    )


def _fetch_grid_page(
    conn: sqlite3.Connection,
    *,
    run_id: str | None,
    island_id: int | None,
    page: int,
    page_size: int,
) -> ElitesGridPage:
    clauses: list[str] = []
    params: list[object] = []
    if run_id is not None:
        clauses.append("m.run_id = ?")
        params.append(run_id)
    if island_id is not None:
        clauses.append("m.island_id = ?")
        params.append(island_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    total = int(
        conn.execute(
            f"SELECT COUNT(*) FROM map_elites_cells m {where};",  # noqa: S608 - literal predicates
            params,
        ).fetchone()[0]
    )
    offset = max(0, page) * page_size
    rows = conn.execute(
        f"""
        SELECT m.island_id, m.cell_x, m.cell_y, m.candidate_id, m.fitness,
               c.behavior_x, c.behavior_y, c.is_formally_proven, c.operator, c.generation
        FROM map_elites_cells m
        JOIN candidates c ON c.candidate_id = m.candidate_id
        {where}
        ORDER BY m.fitness DESC
        LIMIT ? OFFSET ?;
        """,  # noqa: S608 - literal predicates with '?' parameter binding
        [*params, page_size, offset],
    ).fetchall()
    cells = [
        GridCellView(
            island_id=int(r["island_id"]),
            cell_x=int(r["cell_x"]),
            cell_y=int(r["cell_y"]),
            candidate_id=str(r["candidate_id"]),
            fitness=float(r["fitness"]),
            behavior_x=float(r["behavior_x"]),
            behavior_y=float(r["behavior_y"]),
            is_formally_proven=bool(r["is_formally_proven"]),
            operator=str(r["operator"]),
            generation=int(r["generation"]),
        )
        for r in rows
    ]
    return ElitesGridPage(
        run_id=run_id,
        page=max(0, page),
        page_size=page_size,
        total_cells=total,
        cells=cells,
    )


def _fetch_convergence(conn: sqlite3.Connection, run_id: str | None) -> list[ConvergencePoint]:
    if run_id is None:
        return []
    rows = conn.execute(
        """
        SELECT generation, MAX(fitness) AS max_fit, SUM(is_formally_proven) AS proven_cnt
        FROM candidates
        WHERE run_id = ?
        GROUP BY generation
        ORDER BY generation ASC
        LIMIT 200;
        """,
        (run_id,),
    ).fetchall()
    running_best: float | None = None
    cum_proven = 0
    points: list[ConvergencePoint] = []
    for row in rows:
        gen_best = float(row["max_fit"])
        running_best = gen_best if running_best is None else max(running_best, gen_best)
        cum_proven += int(row["proven_cnt"] or 0)
        points.append(
            ConvergencePoint(
                generation=int(row["generation"]),
                best_fitness=running_best,
                proven_count=cum_proven,
            )
        )
    return points


def _fetch_recent_lineage(conn: sqlite3.Connection, run_id: str | None) -> list[LineageNode]:
    if run_id is None:
        return []
    rows = conn.execute(
        """
        SELECT candidate_id, parent_ids_json, generation, island_id,
               operator, fitness, is_formally_proven
        FROM candidates
        WHERE run_id = ?
        ORDER BY generation DESC, fitness DESC
        LIMIT 60;
        """,
        (run_id,),
    ).fetchall()
    return [
        LineageNode(
            candidate_id=str(r["candidate_id"]),
            parent_ids=[str(p) for p in json.loads(str(r["parent_ids_json"]))],
            generation=int(r["generation"]),
            island_id=int(r["island_id"]),
            operator=str(r["operator"]),
            fitness=float(r["fitness"]),
            is_formally_proven=bool(r["is_formally_proven"]),
        )
        for r in rows
    ]


def _walk_lineage_dag(conn: sqlite3.Connection, root_id: str, max_depth: int) -> LineageGraph:
    visited: set[str] = set()
    frontier: list[tuple[str, int]] = [(root_id, 0)]
    nodes: list[LineageNode] = []
    bounded_depth = max(1, min(max_depth, 20))
    while frontier and len(nodes) < 120:
        cid, depth = frontier.pop(0)
        if cid in visited:
            continue
        visited.add(cid)
        row = conn.execute(
            """
            SELECT candidate_id, parent_ids_json, generation, island_id,
                   operator, fitness, is_formally_proven
            FROM candidates
            WHERE candidate_id = ?;
            """,
            (cid,),
        ).fetchone()
        if row is None:
            continue
        parents = [str(p) for p in json.loads(str(row["parent_ids_json"]))]
        nodes.append(
            LineageNode(
                candidate_id=str(row["candidate_id"]),
                parent_ids=parents,
                generation=int(row["generation"]),
                island_id=int(row["island_id"]),
                operator=str(row["operator"]),
                fitness=float(row["fitness"]),
                is_formally_proven=bool(row["is_formally_proven"]),
            )
        )
        if depth < bounded_depth:
            for pid in parents:
                if pid not in visited:
                    frontier.append((pid, depth + 1))
    return LineageGraph(root_candidate_id=root_id, nodes=nodes)


def create_archive_app_server(
    *,
    config: VeriEvolveConfig | None = None,
    app_html_path: Path | None = None,
) -> tuple[MCPServer, TelemetryRuntime]:
    """Construct the MCP v2 Archive Inspector + Interactive MCP App server."""
    cfg = config or VeriEvolveConfig.from_env()
    html_path = app_html_path or _default_app_html_path(cfg.workspace_root)
    init_db(cfg.db_path).close()

    telemetry = TelemetryRuntime(
        service_name="verievolve-archive",
        span_log_path=cfg.span_log_path,
        event_log_path=cfg.jsonl_log_path,
        mirror_stderr=False,
    )
    mcp = MCPServer(
        name="verievolve-archive",
        title="VeriEvolve MAP-Elites Archive & Dashboard",
        instructions=(
            "Inspects the SQLite WAL MAP-Elites archive, lineage DAG, and Voyager FTS5 "
            "skill library, renders the interactive MCP App dashboard, and validates "
            "candidate AST diffs submitted by the Interactive Strategist Oracle."
        ),
        version="0.1.0",
        log_level="ERROR",
    )

    @mcp.resource(
        APP_URI,
        name="VeriEvolve Archive Dashboard",
        description="Self-contained interactive MAP-Elites heatmap, convergence, and lineage UI.",
        mime_type=APP_MIME,
        meta=_APP_RESOURCE_META,
    )
    def archive_app_html() -> str:
        if not html_path.is_file():
            raise FileNotFoundError(
                f"MCP App bundle not found at '{html_path}'. Build ui/archive_app first."
            )
        raw = html_path.read_text(encoding="utf-8")
        encoded_len = len(raw.encode("utf-8"))
        if encoded_len == 0 or encoded_len > MAX_APP_HTML_BYTES:
            raise ValueError(f"MCP App HTML size ({encoded_len} bytes) outside (0, 10 MiB].")
        return raw

    @mcp.tool(
        name="open_archive_dashboard",
        title="Open VeriEvolve Archive Dashboard",
        description="Render the interactive 2D MAP-Elites, convergence, and lineage MCP App.",
        meta=_INLINE_DASHBOARD_META,
    )
    def open_archive_dashboard(
        run_id: str | None = None,
        track: TrackId | None = None,
    ) -> DashboardPayload:
        conn = init_db(cfg.db_path)
        try:
            summary = _load_archive_summary(conn, run_id=run_id, track=track)
            target_run = summary.active_run_id
            grid = _fetch_grid_page(conn, run_id=target_run, island_id=None, page=0, page_size=120)
            convergence = _fetch_convergence(conn, target_run)
            lineage = _fetch_recent_lineage(conn, target_run)
            return DashboardPayload(
                summary=summary,
                cells=grid.cells,
                convergence=convergence,
                lineage=lineage,
            )
        finally:
            conn.close()

    @mcp.tool(
        name="query_archive_summary",
        title="Query Archive Summary",
        description="Return run counts, proven candidate counts, skill counts, and best fitness.",
    )
    def query_archive_summary(
        run_id: str | None = None,
        track: TrackId | None = None,
    ) -> ArchiveSummary:
        conn = init_db(cfg.db_path)
        try:
            return _load_archive_summary(conn, run_id=run_id, track=track)
        finally:
            conn.close()

    @mcp.tool(
        name="get_lineage_dag",
        title="Get Candidate Lineage DAG",
        description="Traverse ancestor lineage nodes for a candidate in the MAP-Elites archive.",
    )
    def get_lineage_dag(candidate_id: str, max_depth: int = 8) -> LineageGraph:
        conn = init_db(cfg.db_path)
        try:
            return _walk_lineage_dag(conn, candidate_id, max_depth)
        finally:
            conn.close()

    @mcp.tool(
        name="search_voyager_skills",
        title="Search Voyager Skill Library",
        description="Search verified primitives and failure post-mortems using SQLite FTS5 BM25.",
    )
    def search_voyager_skills(
        query: str,
        track: TrackId,
        kind: SkillKind | None = None,
        limit: int = 10,
    ) -> list[SkillEntry]:
        conn = init_db(cfg.db_path)
        try:
            lib = VoyagerSkillLibrary(conn)
            return lib.retrieve(query=query, track=track, kind=kind, limit=limit)
        finally:
            conn.close()

    @mcp.tool(
        name="get_pareto_frontier",
        title="Get Pareto Frontier",
        description="Return exact non-dominated verified elites across behavior descriptor axes.",
    )
    def get_pareto_frontier(run_id: str) -> list[LineageNode]:
        conn = init_db(cfg.db_path)
        try:
            from src.core.db import _row_to_candidate

            rows = conn.execute(
                """
                SELECT c.*
                FROM map_elites_cells m
                JOIN candidates c ON c.candidate_id = m.candidate_id
                WHERE m.run_id = ?;
                """,
                (run_id,),
            ).fetchall()
            elites = [_row_to_candidate(r) for r in rows]
            frontier = compute_pareto_frontier(elites)
            return [
                LineageNode(
                    candidate_id=c.candidate_id,
                    parent_ids=c.parent_ids,
                    generation=c.generation,
                    island_id=c.island_id,
                    operator=c.operator,
                    fitness=c.fitness,
                    is_formally_proven=bool(
                        c.verification is not None and c.verification.is_formally_proven
                    ),
                )
                for c in frontier
            ]
        finally:
            conn.close()

    @mcp.tool(
        name="submit_oracle_candidate",
        title="Submit Oracle AST Diff Candidate",
        description=(
            "Apply a structured ASTDiff onto a parent candidate, unconditionally run the strict "
            "AST gate and live Z3 (+ Hypothesis for Track B) verification, and persist only "
            "with its true verification status."
        ),
    )
    def submit_oracle_candidate(
        track: TrackId,
        parent_candidate_id: str,
        diff_ops: list[ASTPatchOp],
        rationale: str,
        run_id: str | None = None,
        timeout_ms: int = 10_000,
        hypothesis_examples: int = 80,
    ) -> OracleSubmissionResult:
        with telemetry.tracer.start_as_current_span("mcp.submit_oracle_candidate") as span:
            span.set_attribute("track", track)
            conn = init_db(cfg.db_path)
            try:
                parent = get_candidate(conn, parent_candidate_id)
                if parent is None:
                    return OracleSubmissionResult(
                        accepted=False,
                        promoted_to_archive=False,
                        ast_gate_passed=False,
                        reason=f"Parent candidate '{parent_candidate_id}' not found.",
                    )
                if parent.track != track:
                    return OracleSubmissionResult(
                        accepted=False,
                        promoted_to_archive=False,
                        ast_gate_passed=False,
                        reason=f"Track mismatch: parent is '{parent.track}', requested '{track}'.",
                    )

                try:
                    patched_src, ast_diff = apply_ast_diff(
                        parent.source_code,
                        parent_candidate_id=parent.candidate_id,
                        track=track,
                        ops=diff_ops,
                        rationale=rationale,
                        raise_on_violation=False,
                    )
                except ASTPatchError as exc:
                    return OracleSubmissionResult(
                        accepted=False,
                        promoted_to_archive=False,
                        ast_gate_passed=False,
                        ast_violations=[str(exc)],
                        reason=f"AST diff application failed: {exc}",
                    )

                if not ast_diff.ast_gate_passed:
                    return OracleSubmissionResult(
                        accepted=False,
                        promoted_to_archive=False,
                        ast_gate_passed=False,
                        ast_violations=ast_diff.ast_violations,
                        reason="Patched candidate rejected by strict AST allowlist gate.",
                    )

                target_run = run_id or parent.run_id
                new_id = f"cand_oracle_{uuid.uuid4().hex[:10]}"
                draft = Candidate(
                    candidate_id=new_id,
                    run_id=target_run,
                    track=track,
                    problem_instance=parent.problem_instance,
                    island_id=parent.island_id,
                    generation=parent.generation + 1,
                    parent_ids=[parent.candidate_id],
                    operator="oracle_mcp_submit",
                    source_code=patched_src,
                    ir_payload={},
                    diff_sha256=sha256_text(patched_src),
                    seed=parent.seed,
                    behavior_descriptor=(0.0, 0.0),
                    fitness=-1_000.0,
                )

                bounded_timeout = max(100, min(int(timeout_ms), 60_000))
                bounded_examples = max(10, min(int(hypothesis_examples), 500))
                if track == "sorting_networks":
                    n_wires_raw = parent.ir_payload.get("n_wires", 8)
                    n_wires = int(n_wires_raw) if isinstance(n_wires_raw, (int, float)) else 8
                    problem_a = SortingNetworkProblem(n_wires=n_wires)
                    outcome = problem_a.evaluate(draft, seed=parent.seed)
                    ver = problem_a.verify(draft, timeout_ms=bounded_timeout, z3_seed=parent.seed)
                else:
                    problem_b = BinPackingProblem()
                    outcome = problem_b.evaluate(draft, seed=parent.seed)
                    ver = problem_b.verify(
                        draft,
                        timeout_ms=bounded_timeout,
                        z3_seed=parent.seed,
                        hypothesis_examples=bounded_examples,
                    )

                if not outcome.succeeded:
                    return OracleSubmissionResult(
                        accepted=False,
                        promoted_to_archive=False,
                        ast_gate_passed=True,
                        verification=ver,
                        reason=outcome.error_message or "Candidate evaluation failed.",
                    )

                parsed_ir: dict[str, object] = {}
                if track == "sorting_networks":
                    nw_parsed, comps_parsed = parse_network_from_source(patched_src)
                    parsed_ir = {
                        "n_wires": nw_parsed,
                        "comparators": [[i, j] for i, j in comps_parsed],
                    }
                final_cand = Candidate(
                    candidate_id=new_id,
                    run_id=target_run,
                    track=track,
                    problem_instance=parent.problem_instance,
                    island_id=parent.island_id,
                    generation=parent.generation + 1,
                    parent_ids=[parent.candidate_id],
                    operator="oracle_mcp_submit",
                    source_code=patched_src,
                    ir_payload=parsed_ir,
                    diff_sha256=draft.diff_sha256,
                    seed=parent.seed,
                    behavior_descriptor=outcome.behavior_descriptor,
                    fitness=outcome.fitness,
                    metrics=outcome.metrics,
                    verification=ver,
                    created_at=utc_now(),
                )

                ensure_run(
                    conn,
                    run_id=target_run,
                    track=track,
                    problem_instance=parent.problem_instance,
                    config={"source": "oracle_mcp_submit"},
                    seed=parent.seed,
                )
                insert_candidate(conn, final_cand)

                promoted = False
                if is_eligible_for_elite(final_cand):
                    cell_x, cell_y = quantize_behavior(track, final_cand.behavior_descriptor)
                    existing = conn.execute(
                        """
                        SELECT fitness FROM map_elites_cells
                        WHERE run_id = ? AND island_id = ? AND cell_x = ? AND cell_y = ?;
                        """,
                        (target_run, final_cand.island_id, cell_x, cell_y),
                    ).fetchone()
                    if existing is None or final_cand.fitness > float(existing["fitness"]):
                        conn.execute(
                            """
                            INSERT INTO map_elites_cells(
                                run_id, island_id, cell_x, cell_y, candidate_id,
                                fitness, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(run_id, island_id, cell_x, cell_y) DO UPDATE SET
                                candidate_id = excluded.candidate_id,
                                fitness = excluded.fitness,
                                updated_at = excluded.updated_at;
                            """,
                            (
                                target_run,
                                final_cand.island_id,
                                cell_x,
                                cell_y,
                                final_cand.candidate_id,
                                final_cand.fitness,
                                utc_now().isoformat(),
                            ),
                        )
                        promoted = True

                return OracleSubmissionResult(
                    accepted=True,
                    promoted_to_archive=promoted,
                    candidate_id=final_cand.candidate_id,
                    ast_gate_passed=True,
                    verification=ver,
                    fitness=final_cand.fitness,
                    reason=(
                        "Verified (PROVEN_UNSAT) and promoted."
                        if ver.is_formally_proven
                        else (
                            f"Empirical Hypothesis pass (Z3 status '{ver.status}', not formally "
                            "proven); promoted."
                            if promoted
                            else f"Recorded with non-proven status '{ver.status}' (not promoted)."
                        )
                    ),
                )
            finally:
                conn.close()

    @mcp.tool(
        name="app_fetch_elites_grid",
        title="Fetch MAP-Elites Grid Page",
        description="App-only paginated MAP-Elites cell query for the MCP App dashboard.",
        meta=_APP_ONLY_META,
    )
    def app_fetch_elites_grid(
        run_id: str | None = None,
        island_id: int | None = None,
        page: int = 0,
        page_size: int = 200,
    ) -> ElitesGridPage:
        bounded_size = max(1, min(int(page_size), 500))
        conn = init_db(cfg.db_path)
        try:
            return _fetch_grid_page(
                conn,
                run_id=run_id,
                island_id=island_id,
                page=max(0, int(page)),
                page_size=bounded_size,
            )
        finally:
            conn.close()

    @mcp.tool(
        name="app_fetch_candidate_detail",
        title="Fetch Candidate Detail",
        description="App-only candidate source, metrics, and Z3 counterexample fetcher.",
        meta=_APP_ONLY_META,
    )
    def app_fetch_candidate_detail(candidate_id: str) -> CandidateDetail:
        conn = init_db(cfg.db_path)
        try:
            cand = get_candidate(conn, candidate_id)
            if cand is None:
                return CandidateDetail(found=False)
            ce_summary = ""
            if cand.verification is not None and cand.verification.counterexample is not None:
                ce = cand.verification.counterexample
                ce_summary = (
                    f"[{ce.source}] {ce.violated_invariant}: {ce.witness_repr} — "
                    f"{ce.failure_hypothesis}"
                )
            return CandidateDetail(
                found=True,
                candidate=cand,
                counterexample_summary=ce_summary,
            )
        finally:
            conn.close()

    return mcp, telemetry


def main() -> None:
    server, telemetry = create_archive_app_server()
    try:
        server.run(transport="stdio")
    finally:
        telemetry.shutdown()


if __name__ == "__main__":
    main()
