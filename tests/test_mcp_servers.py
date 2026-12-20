"""End-to-end stdio integration tests for all three MCP v2 VeriEvolve servers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from src.core.ast_patcher import sha256_text
from src.core.db import ensure_run, init_db, insert_candidate, upsert_skill
from src.core.schemas import Candidate, SkillEntry
from src.problems.bin_packing import BEST_FIT_SOURCE
from src.problems.sorting_networks import build_odd_even_mergesort_network


def _server_params(module: str, extra_env: dict[str, str] | None = None) -> StdioServerParameters:
    root = Path(__file__).resolve().parents[1]
    env = {
        "PYTHONPATH": str(root),
        "PYTHONUNBUFFERED": "1",
        "PYTHONIOENCODING": "utf-8",
    }
    if extra_env:
        env.update(extra_env)
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", module],
        env=env,
        cwd=str(root),
    )


def _extract_payload(result: object) -> dict[str, object]:
    sc = getattr(result, "structured_content", None)
    if isinstance(sc, dict):
        return sc
    content = getattr(result, "content", [])
    return dict(json.loads(content[0].text))


async def test_sandbox_server_stdio_roundtrip() -> None:
    params = _server_params("src.mcp_servers.sandbox_server")
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        names = {t.name for t in tools.tools}
        assert {"check_ast_safety", "execute_candidate", "get_sandbox_health"} <= names

        health = _extract_payload(await session.call_tool("get_sandbox_health", {}))
        assert health["default_backend"] == "subprocess"
        assert health["runner_script_exists"] is True

        exec_res = _extract_payload(
            await session.call_tool(
                "execute_candidate",
                {
                    "source_code": BEST_FIT_SOURCE,
                    "track": "bin_packing",
                    "candidate_id": "bf_mcp",
                    "backend": "subprocess",
                    "seed": 42,
                },
            )
        )
        assert exec_res["succeeded"] is True
        metrics = exec_res["metrics"]
        assert isinstance(metrics, dict)
        assert 0.0 <= float(metrics["mean_waste_ratio"]) < 1.0


async def test_verifier_server_stdio_roundtrip() -> None:
    params = _server_params("src.mcp_servers.verifier_server")
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        assert {
            "verify_sorting_network",
            "verify_bin_packing_heuristic",
            "explain_counterexample",
        } <= {t.name for t in tools.tools}

        oe6 = [[i, j] for i, j in build_odd_even_mergesort_network(6)]
        proven = _extract_payload(
            await session.call_tool(
                "verify_sorting_network",
                {"n_wires": 6, "comparators": oe6, "candidate_id": "oe6"},
            )
        )
        assert proven["status"] == "PROVEN_UNSAT"
        assert proven["is_formally_proven"] is True

        mutant = _extract_payload(
            await session.call_tool(
                "verify_sorting_network",
                {"n_wires": 6, "comparators": oe6[:-1], "candidate_id": "oe6_mut"},
            )
        )
        assert mutant["status"] == "DISPROVEN_SAT"
        assert mutant["is_formally_proven"] is False

        expl = _extract_payload(
            await session.call_tool(
                "explain_counterexample",
                {"verification_result_json": json.dumps(mutant)},
            )
        )
        assert expl["has_counterexample"] is True
        assert expl["suggested_constraint_rule"]

        bp_buggy = (
            "def score_bin(item: float, remaining: float, capacity: float, "
            "step: int, total_bins: int) -> float:\n"
            "    return 1.0 / (remaining - item)\n"
        )
        bp_res = _extract_payload(
            await session.call_tool(
                "verify_bin_packing_heuristic",
                {"source_code": bp_buggy, "hypothesis_examples": 20},
            )
        )
        assert bp_res["status"] == "DISPROVEN_SAT"


async def test_archive_app_server_stdio_resource_and_oracle_submit(tmp_path: Path) -> None:
    db_path = tmp_path / "archive_test.db"
    conn = init_db(db_path)
    try:
        ensure_run(
            conn,
            run_id="run_arc",
            track="bin_packing",
            problem_instance="pack_cap100_n128",
            config={"seed": 42},
            seed=42,
        )
        parent = Candidate(
            candidate_id="cand_parent",
            run_id="run_arc",
            track="bin_packing",
            problem_instance="pack_cap100_n128",
            island_id=0,
            generation=0,
            parent_ids=[],
            operator="seed_baseline",
            source_code=BEST_FIT_SOURCE,
            diff_sha256=sha256_text(BEST_FIT_SOURCE),
            seed=42,
            behavior_descriptor=(0.0485, 19.0),
            fitness=-0.0485,
            metrics={"mean_waste_ratio": 0.0485},
        )
        insert_candidate(conn, parent)
        upsert_skill(
            conn,
            SkillEntry(
                skill_id="sk_fit",
                kind="failure_postmortem",
                track="bin_packing",
                title="Exact fit slack zero guard",
                pattern_tags=["slack", "division"],
                summary="Avoid unguarded division by remaining - item.",
                constraint_rule="Check remaining > item first.",
                source_candidate_id="cand_parent",
                z3_proven=False,
            ),
        )
    finally:
        conn.close()

    params = _server_params(
        "src.mcp_servers.archive_app_server",
        extra_env={
            "VERIEVOLVE_DB_PATH": str(db_path),
            "VERIEVOLVE_SPAN_LOG_PATH": str(tmp_path / "spans.jsonl"),
            "VERIEVOLVE_JSONL_LOG_PATH": str(tmp_path / "events.jsonl"),
        },
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        resources = await session.list_resources()
        res_map = {str(r.uri): r for r in resources.resources}
        assert "ui://verievolve/archive.html" in res_map
        assert res_map["ui://verievolve/archive.html"].mime_type == "text/html;profile=mcp-app"

        html_res = await session.read_resource("ui://verievolve/archive.html")
        text_content = html_res.contents[0].text  # type: ignore[union-attr]
        assert "VeriEvolve Archive" in text_content
        assert len(text_content.encode("utf-8")) < 1024 * 1024

        dash = _extract_payload(await session.call_tool("open_archive_dashboard", {}))
        summary = dash["summary"]
        assert isinstance(summary, dict)
        assert summary["active_run_id"] == "run_arc"

        skills_res = await session.call_tool(
            "search_voyager_skills",
            {"query": "slack division", "track": "bin_packing"},
        )
        assert not skills_res.is_error
        assert "Exact fit slack zero guard" in skills_res.content[0].text  # type: ignore[union-attr]

        # Malicious oracle patch must be rejected by Layer 1 AST gate.
        bad_ast = _extract_payload(
            await session.call_tool(
                "submit_oracle_candidate",
                {
                    "track": "bin_packing",
                    "parent_candidate_id": "cand_parent",
                    "diff_ops": [
                        {
                            "op": "replace_node",
                            "target_symbol": "score_bin",
                            "new_code": (
                                "def score_bin(item: float, remaining: float, capacity: float, "
                                "step: int, total_bins: int) -> float:\n"
                                "    return float(eval('1'))\n"
                            ),
                        }
                    ],
                    "rationale": "Attempt forbidden eval.",
                },
            )
        )
        assert bad_ast["accepted"] is False
        assert bad_ast["ast_gate_passed"] is False

        # Division-by-zero oracle patch passes AST but is NOT promoted as proven!
        buggy_z3 = _extract_payload(
            await session.call_tool(
                "submit_oracle_candidate",
                {
                    "track": "bin_packing",
                    "parent_candidate_id": "cand_parent",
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
                    "rationale": "Buggy inverse slack.",
                    "hypothesis_examples": 20,
                },
            )
        )
        assert buggy_z3["promoted_to_archive"] is False
        ver_buggy = buggy_z3["verification"]
        assert isinstance(ver_buggy, dict)
        assert ver_buggy["is_formally_proven"] is False

        # Clean verified oracle patch passes AST + Z3 + Hypothesis and IS promoted!
        good = _extract_payload(
            await session.call_tool(
                "submit_oracle_candidate",
                {
                    "track": "bin_packing",
                    "parent_candidate_id": "cand_parent",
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
                    "rationale": "Normalized best-fit heuristic.",
                    "hypothesis_examples": 30,
                },
            )
        )
        assert good["accepted"] is True
        assert good["promoted_to_archive"] is True
        ver_good = good["verification"]
        assert isinstance(ver_good, dict)
        assert ver_good["status"] == "PROVEN_UNSAT"
        assert ver_good["is_formally_proven"] is True

        # App-only detail and grid fetch work via session.
        grid = _extract_payload(
            await session.call_tool("app_fetch_elites_grid", {"run_id": "run_arc"})
        )
        assert int(str(grid["total_cells"])) >= 1

        detail = _extract_payload(
            await session.call_tool(
                "app_fetch_candidate_detail",
                {"candidate_id": str(good["candidate_id"])},
            )
        )
        assert detail["found"] is True

        dag = _extract_payload(
            await session.call_tool(
                "get_lineage_dag",
                {"candidate_id": str(good["candidate_id"])},
            )
        )
        nodes = dag["nodes"]
        assert isinstance(nodes, list)
        assert len(nodes) == 2
