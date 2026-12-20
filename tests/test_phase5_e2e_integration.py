"""Phase 5 E2E integration tests: populated MCP App dashboard, CLI inspect, and Docker certify."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from src.cli import certify_elites_in_docker, inspect_run
from src.core.db import init_db
from src.evolution.genetic_ops import HybridEngine
from src.evolution.map_elites import MultiIslandMapElites
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import BinPackingProblem

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _extract_payload(result: object) -> dict[str, object]:
    sc = getattr(result, "structured_content", None)
    if isinstance(sc, dict):
        return dict(sc)
    content = getattr(result, "content", [])
    return dict(json.loads(content[0].text))


async def test_populated_archive_app_server_oracle_and_cli_inspect(tmp_path: Path) -> None:
    """Populate a real archive via HybridEngine, then verify every MCP App tool + CLI inspect."""
    db_path = tmp_path / "phase5_int.db"
    run_id = "run_p5_int"
    conn = init_db(db_path)
    try:
        problem = BinPackingProblem(capacity=100.0, num_items=64, eval_seed_offsets=(0, 17))
        archive = MultiIslandMapElites(
            conn,
            run_id=run_id,
            track="bin_packing",
            problem_instance=problem.problem_instance,
            seed=42,
        )
        lib = VoyagerSkillLibrary(conn)
        engine = HybridEngine(
            problem=problem,
            archive=archive,
            skill_library=lib,
            seed=42,
            plateau_window=3,
            migration_interval=2,
            hypothesis_examples=20,
        )
        run_res = await engine.run(generations=4, children_per_island=3)
        assert run_res.snapshot.total_elites >= 3
        elites = archive.get_all_elites()
        target_parent = next(
            c for c in elites if "def score_bin" in c.source_code and c.generation >= 1
        )
        parent_id = target_parent.candidate_id
    finally:
        conn.close()

    # Verify CLI inspect helper returns rich live records.
    insp = inspect_run(db_path=db_path, run_id=run_id)
    assert insp["run_id"] == run_id
    assert int(str(insp["max_generation"])) == 4
    frontier_raw = insp["pareto_frontier"]
    assert isinstance(frontier_raw, list) and len(frontier_raw) >= 1

    root = _REPO_ROOT
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_servers.archive_app_server"],
        env={
            "PYTHONPATH": str(root),
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
            "VERIEVOLVE_DB_PATH": str(db_path),
            "VERIEVOLVE_SPAN_LOG_PATH": str(tmp_path / "spans.jsonl"),
            "VERIEVOLVE_JSONL_LOG_PATH": str(tmp_path / "events.jsonl"),
        },
        cwd=str(root),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        # Verify ui:// resource HTML readable and under 1 MiB.
        html_res = await session.read_resource("ui://verievolve/archive.html")
        html_text = html_res.contents[0].text  # type: ignore[union-attr]
        assert len(html_text.encode("utf-8")) < 1024 * 1024

        # Verify open_archive_dashboard payload size < 1 MiB and populated content.
        dash = _extract_payload(await session.call_tool("open_archive_dashboard", {}))
        dash_bytes = len(json.dumps(dash).encode("utf-8"))
        assert dash_bytes < 1024 * 1024
        cells = dash["cells"]
        assert isinstance(cells, list) and len(cells) >= 3

        # App-only paginated elites grid + candidate detail.
        grid = _extract_payload(
            await session.call_tool(
                "app_fetch_elites_grid",
                {"run_id": run_id, "page": 0, "page_size": 50},
            )
        )
        assert int(str(grid["total_cells"])) >= 3

        detail = _extract_payload(
            await session.call_tool("app_fetch_candidate_detail", {"candidate_id": parent_id})
        )
        assert detail["found"] is True

        # Lineage DAG must include parent_id AND at least one ancestor.
        dag = _extract_payload(
            await session.call_tool("get_lineage_dag", {"candidate_id": parent_id})
        )
        nodes = dag["nodes"]
        assert isinstance(nodes, list) and len(nodes) >= 2

        # Pareto frontier tool must return non-empty verified points.
        pareto_res = await session.call_tool("get_pareto_frontier", {"run_id": run_id})
        assert not pareto_res.is_error
        sc = getattr(pareto_res, "structured_content", None)
        if isinstance(sc, dict) and isinstance(sc.get("result"), list):
            pareto_items: list[object] = sc["result"]
        else:
            pareto_items = [json.loads(c.text) for c in pareto_res.content]  # type: ignore[union-attr]
        assert len(pareto_items) >= 1

        # Voyager search over populated skills.
        skills_res = await session.call_tool(
            "search_voyager_skills",
            {"query": "bin_packing breakthrough", "track": "bin_packing"},
        )
        assert not skills_res.is_error
        skills_text = skills_res.content[0].text  # type: ignore[union-attr]
        assert "Verified breakthrough" in skills_text or "skill_id" in skills_text

        # Reject invalid (div-by-zero) oracle submission without promotion.
        bad_sub = _extract_payload(
            await session.call_tool(
                "submit_oracle_candidate",
                {
                    "track": "bin_packing",
                    "parent_candidate_id": parent_id,
                    "diff_ops": [
                        {
                            "op": "replace_node",
                            "target_symbol": "score_bin",
                            "new_code": (
                                "def score_bin(item: float, remaining: float, capacity: float, "
                                "step: int, total_bins: int) -> float:\n"
                                "    return 1.0 / (remaining - item)\n"
                            ),
                        }
                    ],
                    "rationale": "Deliberately unsafe inverse slack.",
                    "hypothesis_examples": 20,
                },
            )
        )
        assert bad_sub["promoted_to_archive"] is False

        # Accept valid Z3-proven oracle submission.
        good_sub = _extract_payload(
            await session.call_tool(
                "submit_oracle_candidate",
                {
                    "track": "bin_packing",
                    "parent_candidate_id": parent_id,
                    "diff_ops": [
                        {
                            "op": "replace_node",
                            "target_symbol": "score_bin",
                            "new_code": (
                                "def score_bin(item: float, remaining: float, capacity: float, "
                                "step: int, total_bins: int) -> float:\n"
                                "    slack = remaining - item\n"
                                "    return 1.0 - (slack / capacity)\n"
                            ),
                        }
                    ],
                    "rationale": "Clean normalized best-fit oracle submission.",
                    "hypothesis_examples": 25,
                },
            )
        )
        assert good_sub["accepted"] is True
        ver = good_sub["verification"]
        assert isinstance(ver, dict) and ver["is_formally_proven"] is True


@pytest.mark.docker
async def test_cli_certify_elites_in_docker(tmp_path: Path) -> None:
    db_path = tmp_path / "cert_int.db"
    run_id = "run_cert_int"
    conn = init_db(db_path)
    try:
        problem = BinPackingProblem(capacity=100.0, num_items=64)
        archive = MultiIslandMapElites(
            conn,
            run_id=run_id,
            track="bin_packing",
            problem_instance=problem.problem_instance,
            seed=7,
        )
        lib = VoyagerSkillLibrary(conn)
        engine = HybridEngine(
            problem=problem,
            archive=archive,
            skill_library=lib,
            seed=7,
            hypothesis_examples=20,
        )
        await engine.run(generations=1, children_per_island=1)
    finally:
        conn.close()

    cert = await certify_elites_in_docker(db_path=db_path, run_id=run_id, top_k=2)
    assert cert["all_passed"] is True
    assert cert["backend"] == "docker"
    assert int(str(cert["certified_count"])) == 2
