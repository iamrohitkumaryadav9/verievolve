"""Phase 4 tests: A2A v1.4 mesh, Protobuf SQLiteTaskStore, Ollama lease, and checkpoint resume."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from a2a.server.context import ServerCallContext
from a2a.types import a2a_pb2
from src.agents.common import send_a2a_skill
from src.agents.orchestrator_a2a import create_in_process_mesh
from src.agents.task_store import CheckpointStore, SQLiteTaskStore
from src.core.config import VeriEvolveConfig
from src.core.db import init_db
from src.core.ollama_gateway import (
    OllamaGateway,
    OllamaGatewayError,
    SQLiteLeaseLock,
    probe_ollama_model,
)
from src.evolution.skill_library import VoyagerSkillLibrary
from src.problems.bin_packing import BEST_FIT_SOURCE


def _make_config(tmp_path: Path, *, active_model: str = "llama3.2:3b") -> VeriEvolveConfig:
    root = Path(__file__).resolve().parents[1]
    return VeriEvolveConfig(
        workspace_root=root,
        db_path=tmp_path / "mesh.db",
        jsonl_log_path=tmp_path / "events.jsonl",
        span_log_path=tmp_path / "spans.jsonl",
        active_model=active_model,
        ollama_timeout_s=90.0,
    )


def _ollama_json_response(payload: dict[str, object], *, prompt_tokens: int = 80) -> httpx.Response:
    body = {
        "model": "mock-coder",
        "response": json.dumps(payload),
        "done": True,
        "prompt_eval_count": prompt_tokens,
        "eval_count": 48,
    }
    return httpx.Response(200, json=body)


async def test_agent_cards_and_sqlite_task_store_roundtrip(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    store = SQLiteTaskStore(cfg.db_path)
    ctx = ServerCallContext()

    for state in (
        a2a_pb2.TASK_STATE_SUBMITTED,
        a2a_pb2.TASK_STATE_WORKING,
        a2a_pb2.TASK_STATE_COMPLETED,
    ):
        task = a2a_pb2.Task(
            id="task_rt_1",
            context_id="run_rt",
            status=a2a_pb2.TaskStatus(state=state),
            artifacts=[
                a2a_pb2.Artifact(
                    artifact_id="art_1",
                    name="result",
                    parts=[a2a_pb2.Part(text='{"ok": true}')],
                )
            ],
        )
        await store.save(task, ctx)
        loaded = await store.get("task_rt_1", ctx)
        assert loaded is not None
        assert loaded.status.state == state
        assert loaded.artifacts[0].parts[0].text == '{"ok": true}'

    listed = await store.list(
        a2a_pb2.ListTasksRequest(context_id="run_rt", status=a2a_pb2.TASK_STATE_COMPLETED),
        ctx,
    )
    assert listed.total_size == 1
    assert listed.tasks[0].id == "task_rt_1"

    mesh, mcp_pool, _gw, tel = create_in_process_mesh(
        config=cfg,
        ollama_transport=httpx.MockTransport(lambda _req: _ollama_json_response({"ok": True})),
        use_ephemeral_ports=True,
    )
    await mesh.start()
    try:
        expected_skills = {
            "orchestrator": {"run_evolution", "resume_checkpoint", "trigger_migration"},
            "mutator": {"propose_ast_diff", "repair_from_counterexample"},
            "critic": {"verify_and_diagnose", "classify_failure_pattern"},
            "librarian": {"retrieve_skills", "distill_breakthrough", "record_postmortem"},
        }
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            for name, url in mesh.urls.items():
                resp = await client.get(f"{url}/.well-known/agent-card.json")
                assert resp.status_code == 200
                card = resp.json()
                assert card["name"] == f"{name}_a2a"
                interfaces = card["supportedInterfaces"]
                assert interfaces[0]["protocolBinding"] == "JSONRPC"
                assert interfaces[0]["url"].startswith("http://127.0.0.1:")
                skill_ids = {s["id"] for s in card["skills"]}
                assert expected_skills[name] <= skill_ids
    finally:
        await mesh.stop()
        await mcp_pool.close()
        tel.shutdown()


async def test_ollama_gateway_concurrency_and_stale_lease_takeover(tmp_path: Path) -> None:
    db_path = tmp_path / "lease.db"
    # Non-loopback endpoints must fail closed.
    with pytest.raises(OllamaGatewayError, match="non-loopback"):
        OllamaGateway(db_path=db_path, base_url="https://api.openai.com")

    # Competing SQLite lease owners + stale TTL takeover.
    lock_a = SQLiteLeaseLock(db_path, owner_id="owner_a", ttl_s=1.0)
    lock_b = SQLiteLeaseLock(db_path, owner_id="owner_b", ttl_s=1.0)
    now = time.time()
    acq_a, stale_a = lock_a.try_acquire(now_epoch=now)
    assert acq_a is True and stale_a is False
    acq_b_blocked, _ = lock_b.try_acquire(now_epoch=now + 0.2)
    assert acq_b_blocked is False
    acq_b_stale, stale_b = lock_b.try_acquire(now_epoch=now + 2.0)
    assert acq_b_stale is True and stale_b is True
    lock_b.release()

    # Fire 8 concurrent requests; verify max observed concurrency == 1 strictly.
    in_flight = 0
    max_in_flight = 0

    async def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.03)
        in_flight -= 1
        return _ollama_json_response({"rationale": "ok"})

    gw = OllamaGateway(
        db_path=db_path,
        transport=httpx.MockTransport(handler),
        backoff_base_s=0.05,
    )
    results = await asyncio.gather(
        *[gw.generate(prompt=f"p{i}", seed=i, run_id="conc_test") for i in range(8)]
    )
    assert len(results) == 8
    assert max_in_flight == 1
    assert gw.metrics.max_observed_concurrency == 1
    assert gw.metrics.active_calls == 0
    assert gw.metrics.total_calls == 8


async def test_e2e_a2a_to_mcp_repair_and_voyager_loop(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    call_idx = 0

    async def fake_ollama(request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        body = json.loads(request.content.decode("utf-8"))
        prompt_text = str(body.get("prompt", ""))
        if "repair_from_counterexample" in prompt_text:
            return _ollama_json_response(
                {
                    "rationale": "Guard remaining - item > 0 before dividing.",
                    "ops": [
                        {
                            "op": "replace_node",
                            "target_symbol": "score_bin",
                            "new_code": (
                                "def score_bin(item: float, remaining: float, capacity: float, "
                                "step: int, total_bins: int) -> float:\n"
                                "    slack = remaining - item\n"
                                "    if slack > 0.0:\n"
                                "        return 1.0 / slack\n"
                                "    return 1000.0\n"
                            ),
                        }
                    ],
                }
            )
        # First proposal deliberately introduces a division-by-zero bug caught by Z3 MCP!
        return _ollama_json_response(
            {
                "rationale": "Inverse slack heuristic (intentionally unguarded).",
                "ops": [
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
            }
        )

    mesh, mcp_pool, gw, tel = create_in_process_mesh(
        config=cfg,
        ollama_transport=httpx.MockTransport(fake_ollama),
        use_ephemeral_ports=True,
    )
    await mesh.start()
    try:
        resp = await send_a2a_skill(
            base_url=mesh.urls["orchestrator"],
            skill="run_evolution",
            payload={
                "run_id": "run_e2e_a2a",
                "track": "bin_packing",
                "seed": 42,
                "generations": 2,
                "children_per_island": 0,
                "plateau_window": 1,
                "migration_interval": 2,
                "hypothesis_examples": 20,
            },
            context_id="run_e2e_a2a",
        )
        assert resp.succeeded is True
        assert resp.state == "TASK_STATE_COMPLETED"
        assert int(str(resp.payload["llm_hook_calls"])) >= 1
        assert gw.metrics.max_observed_concurrency == 1

        dispatch_log = resp.payload["dispatch_log"]
        assert isinstance(dispatch_log, list) and dispatch_log
        first_steps = dispatch_log[0]["steps"]
        assert first_steps == [
            "librarian.retrieve_skills",
            "mutator.propose_ast_diff",
            "critic.verify_and_diagnose",
            "librarian.record_postmortem",
            "mutator.repair_from_counterexample",
            "critic.verify_and_diagnose",
            "librarian.distill_breakthrough",
        ]
        assert dispatch_log[0]["outcome"] == "verified"

        conn = init_db(cfg.db_path)
        try:
            lib = VoyagerSkillLibrary(conn)
            assert lib.count_skills(track="bin_packing", kind="failure_postmortem") >= 1
            assert lib.count_skills(track="bin_packing", kind="verified_primitive") >= 1
        finally:
            conn.close()
    finally:
        await mesh.stop()
        await mcp_pool.close()
        tel.shutdown()


async def test_kill_and_resume_checkpoint_determinism(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    transport = httpx.MockTransport(
        lambda _req: _ollama_json_response(
            {
                "rationale": "Clean normalized best-fit.",
                "ops": [
                    {
                        "op": "replace_node",
                        "target_symbol": "score_bin",
                        "new_code": (
                            "def score_bin(item: float, remaining: float, capacity: float, "
                            "step: int, total_bins: int) -> float:\n"
                            "    return 1.0 - ((remaining - item) / capacity)\n"
                        ),
                    }
                ],
            }
        )
    )

    # Phase A: run generations 1..2, then completely tear down mesh1.
    mesh1, pool1, _gw1, tel1 = create_in_process_mesh(
        config=cfg, ollama_transport=transport, use_ephemeral_ports=True
    )
    await mesh1.start()
    try:
        r1 = await send_a2a_skill(
            base_url=mesh1.urls["orchestrator"],
            skill="run_evolution",
            payload={
                "run_id": "run_ckpt",
                "track": "bin_packing",
                "seed": 77,
                "generations": 2,
                "children_per_island": 2,
                "plateau_window": 5,
                "migration_interval": 2,
                "hypothesis_examples": 20,
            },
            context_id="run_ckpt",
        )
        assert r1.succeeded is True
        assert r1.payload["completed_generation"] == 2
        evals_phase1 = int(str(r1.payload["evaluations_count"]))
    finally:
        await mesh1.stop()
        await pool1.close()
        tel1.shutdown()

    ckpt = CheckpointStore(cfg.db_path).load("run_ckpt")
    assert ckpt is not None
    assert ckpt.generation == 2

    # Phase B: boot a brand-new mesh2 against the same SQLite DB and resume generations 3..4.
    mesh2, pool2, _gw2, tel2 = create_in_process_mesh(
        config=cfg, ollama_transport=transport, use_ephemeral_ports=True
    )
    await mesh2.start()
    try:
        r2 = await send_a2a_skill(
            base_url=mesh2.urls["orchestrator"],
            skill="resume_checkpoint",
            payload={
                "run_id": "run_ckpt",
                "target_generations": 4,
                "children_per_island": 2,
                "plateau_window": 5,
                "migration_interval": 2,
                "hypothesis_examples": 20,
            },
            context_id="run_ckpt",
        )
        assert r2.succeeded is True
        assert r2.payload["resumed_from_generation"] == 2
        assert r2.payload["completed_generation"] == 4
        assert int(str(r2.payload["evaluations_count"])) > evals_phase1
    finally:
        await mesh2.stop()
        await pool2.close()
        tel2.shutdown()

    conn = init_db(cfg.db_path)
    try:
        gens = [
            int(row["generation"])
            for row in conn.execute(
                "SELECT DISTINCT generation FROM candidates "
                "WHERE run_id = 'run_ckpt' ORDER BY generation ASC;"
            ).fetchall()
        ]
        assert gens == [0, 1, 2, 3, 4]
        task_store = SQLiteTaskStore(cfg.db_path)
        assert task_store.count_tasks(context_id="run_ckpt") >= 2
    finally:
        conn.close()


@pytest.mark.ollama
async def test_live_ollama_llama32_3b_e2e_smoke(tmp_path: Path) -> None:
    if not await probe_ollama_model(model="llama3.2:3b", timeout_s=2.0):
        pytest.skip("Local Ollama or model 'llama3.2:3b' is not reachable on 127.0.0.1:11434.")

    cfg = _make_config(tmp_path, active_model="llama3.2:3b")
    mesh, mcp_pool, gw, tel = create_in_process_mesh(
        config=cfg,
        ollama_transport=None,
        use_ephemeral_ports=True,
    )
    await mesh.start()
    try:
        mut_resp = await send_a2a_skill(
            base_url=mesh.urls["mutator"],
            skill="propose_ast_diff",
            payload={
                "track": "bin_packing",
                "parent_candidate_id": "smoke_parent",
                "parent_source": BEST_FIT_SOURCE,
                "skills_context": (
                    "Return JSON with rationale and ops replacing score_bin. "
                    "Prefer normalized slack `1.0 - ((remaining - item) / capacity)`."
                ),
                "seed": 42,
            },
            context_id="run_ollama_smoke",
            timeout_s=90.0,
            max_retries=1,
        )
        print(
            f"\n[Live Ollama llama3.2:3b] state={mut_resp.state} "
            f"accepted={mut_resp.payload.get('accepted')} "
            f"tokens_in={mut_resp.payload.get('tokens_in')} "
            f"tokens_out={mut_resp.payload.get('tokens_out')} "
            f"duration_ms={mut_resp.payload.get('duration_ms')}"
        )
        assert mut_resp.succeeded is True
        assert gw.metrics.max_observed_concurrency == 1
        patched_src = str(mut_resp.payload.get("patched_source", ""))
        if mut_resp.payload.get("accepted") and patched_src:
            crit_resp = await send_a2a_skill(
                base_url=mesh.urls["critic"],
                skill="verify_and_diagnose",
                payload={
                    "track": "bin_packing",
                    "candidate_id": "ollama_smoke_cand",
                    "source_code": patched_src,
                    "hypothesis_examples": 20,
                    "seed": 42,
                },
                context_id="run_ollama_smoke",
            )
            assert crit_resp.succeeded is True
            print(
                f"[Live Critic MCP verify] pattern={crit_resp.payload.get('failure_pattern')} "
                f"verified={crit_resp.payload.get('verified')}"
            )
    finally:
        await mesh.stop()
        await mcp_pool.close()
        tel.shutdown()
