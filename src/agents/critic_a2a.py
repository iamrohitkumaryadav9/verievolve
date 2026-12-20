"""Critic A2A service (port 8102): calls verifier/sandbox MCP stdio servers and diagnoses."""

from __future__ import annotations

import json

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import a2a_pb2
from fastapi import FastAPI

from src.agents.common import (
    MCPClientPool,
    begin_task_work,
    build_agent_card,
    complete_with_json,
    extract_request_envelope,
    fail_with_json,
    get_env_port,
    make_a2a_fastapi_app,
)
from src.agents.task_store import SQLiteTaskStore
from src.core.config import VeriEvolveConfig
from src.core.schemas import TrackId, VerificationResult
from src.core.telemetry import TelemetryRuntime
from src.problems.sorting_networks import parse_network_from_source

AGENT_NAME = "critic_a2a"


def _classify_failure_pattern(ver: VerificationResult) -> tuple[str, str, list[str]]:
    if ver.is_formally_proven:
        return (
            "verified_clean",
            "Maintain proven mathematical invariants.",
            [ver.track, "proven"],
        )
    if ver.error_code == "AST_REJECTED":
        return (
            "ast_allowlist_violation",
            "Use only allowlisted Python AST nodes, pure builtins, and math.* calls.",
            [ver.track, "ast_rejected", "security"],
        )
    ce = ver.counterexample
    if ce is None:
        return (
            ver.status.lower(),
            "Stay inside the decidable Z3 fragment or simplify expressions.",
            [ver.track, ver.status.lower()],
        )
    inv = ce.violated_invariant
    if "div_by_zero" in inv:
        return (
            "division_by_zero",
            (
                "Guard every denominator against zero across 0 < item <= remaining <= capacity "
                "(e.g., check `if remaining > item:` or divide by `capacity`)."
            ),
            [ver.track, "division", "zero", "slack"],
        )
    if "all_paths_return_finite" in inv:
        return (
            "missing_or_nonfinite_return",
            "Ensure every branch returns a finite float expression.",
            [ver.track, "return", "branch"],
        )
    if "zero_one_principle" in inv:
        return (
            "unsorted_inversion",
            (
                f"Add or retarget comparator routing affecting output pair "
                f"{ce.first_inversion_pair} for minimal witness {ce.witness_repr}."
            ),
            [ver.track, "inversion", "zero_one"],
        )
    if "capacity_overflow" in inv:
        return (
            "capacity_overflow",
            "Admit items only when item <= remaining capacity.",
            [ver.track, "overflow", "capacity"],
        )
    return (
        inv,
        f"Enforce invariant '{inv}' against counterexample '{ce.witness_repr[:100]}'.",
        [ver.track, inv],
    )


class CriticExecutor(AgentExecutor):
    """Handles verify_and_diagnose and classify_failure_pattern via pooled MCP servers."""

    def __init__(
        self,
        *,
        config: VeriEvolveConfig,
        mcp_pool: MCPClientPool,
        telemetry: TelemetryRuntime,
    ) -> None:
        self._config = config
        self._mcp_pool = mcp_pool
        self._telemetry = telemetry

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        envelope = extract_request_envelope(context)
        run_id = envelope.context_id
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
            if envelope.skill == "verify_and_diagnose":
                track: TrackId = (
                    "sorting_networks" if p.get("track") == "sorting_networks" else "bin_packing"
                )
                candidate_id = str(p.get("candidate_id", "critic_cand"))
                source_code = str(p.get("source_code", ""))
                timeout_raw = p.get("timeout_ms", self._config.z3_timeout_ms)
                timeout_ms = int(timeout_raw) if isinstance(timeout_raw, (int, float)) else 10_000
                seed_raw = p.get("seed", 42)
                seed = int(seed_raw) if isinstance(seed_raw, (int, float)) else 42
                hyp_raw = p.get("hypothesis_examples", 40)
                hyp_examples = int(hyp_raw) if isinstance(hyp_raw, (int, float)) else 40

                # Step 1: Execute safely through sandbox_server over real MCP stdio.
                sandbox_res = await self._mcp_pool.call_tool(
                    "sandbox",
                    "execute_candidate",
                    {
                        "source_code": source_code,
                        "track": track,
                        "candidate_id": candidate_id,
                        "backend": "subprocess",
                        "seed": seed,
                    },
                )
                if not sandbox_res.get("succeeded", False):
                    err_code = str(sandbox_res.get("error_code", "RUNTIME_ERROR"))
                    err_msg = str(sandbox_res.get("error_message", "Sandbox execution failed."))
                    await complete_with_json(
                        updater,
                        {
                            "verified": False,
                            "sandbox_succeeded": False,
                            "failure_pattern": err_code.lower(),
                            "failure_hypothesis": err_msg,
                            "constraint_rule": (
                                "Emit only allowlisted AST code that executes cleanly."
                            ),
                            "pattern_tags": [track, err_code.lower()],
                            "sandbox_result": sandbox_res,
                            "verification": None,
                        },
                        agent_name=AGENT_NAME,
                        telemetry=self._telemetry,
                        run_id=run_id,
                        skill=envelope.skill,
                    )
                    return

                # Step 2: Formally verify through verifier_server over real MCP stdio.
                if track == "sorting_networks":
                    n_wires, comps = parse_network_from_source(source_code)
                    ver_dict = await self._mcp_pool.call_tool(
                        "verifier",
                        "verify_sorting_network",
                        {
                            "n_wires": n_wires,
                            "comparators": [[i, j] for i, j in comps],
                            "candidate_id": candidate_id,
                            "timeout_ms": timeout_ms,
                            "z3_seed": seed,
                        },
                    )
                else:
                    ver_dict = await self._mcp_pool.call_tool(
                        "verifier",
                        "verify_bin_packing_heuristic",
                        {
                            "source_code": source_code,
                            "candidate_id": candidate_id,
                            "timeout_ms": timeout_ms,
                            "hypothesis_examples": hyp_examples,
                            "seed": seed,
                        },
                    )

                ver = VerificationResult.model_validate(ver_dict)
                expl = await self._mcp_pool.call_tool(
                    "verifier",
                    "explain_counterexample",
                    {"verification_result_json": json.dumps(ver_dict)},
                )
                pattern, fallback_rule, tags = _classify_failure_pattern(ver)
                rule = str(expl.get("suggested_constraint_rule") or fallback_rule)
                diagnosis = str(expl.get("diagnosis") or "")

                self._telemetry.emit_event(
                    run_id=run_id,
                    event_type="verification_completed",
                    agent_name=AGENT_NAME,
                    candidate_id=candidate_id,
                    duration_ms=ver.solver_ms,
                    payload={"status": ver.status, "pattern": pattern},
                )
                await complete_with_json(
                    updater,
                    {
                        "verified": ver.is_formally_proven,
                        "sandbox_succeeded": True,
                        "failure_pattern": pattern,
                        "failure_hypothesis": diagnosis,
                        "constraint_rule": rule,
                        "pattern_tags": tags,
                        "sandbox_result": sandbox_res,
                        "verification": ver.model_dump(mode="json"),
                    },
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
            elif envelope.skill == "classify_failure_pattern":
                ver_raw = p.get("verification")
                if not isinstance(ver_raw, dict):
                    raise ValueError("classify_failure_pattern requires a 'verification' dict.")
                ver = VerificationResult.model_validate(ver_raw)
                pattern, rule, tags = _classify_failure_pattern(ver)
                await complete_with_json(
                    updater,
                    {
                        "failure_pattern": pattern,
                        "constraint_rule": rule,
                        "pattern_tags": tags,
                    },
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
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
                {"error_code": "CRITIC_ERROR", "message": str(exc)},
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


def create_critic_app(
    *,
    config: VeriEvolveConfig | None = None,
    mcp_pool: MCPClientPool | None = None,
    port: int | None = None,
    telemetry: TelemetryRuntime | None = None,
) -> FastAPI:
    cfg = config or VeriEvolveConfig.from_env()
    bind_port = port or cfg.critic_port
    tel = telemetry or TelemetryRuntime(
        service_name=AGENT_NAME,
        span_log_path=cfg.span_log_path,
        event_log_path=cfg.jsonl_log_path,
    )
    pool = mcp_pool or MCPClientPool(workspace_root=cfg.workspace_root, db_path=cfg.db_path)
    card = build_agent_card(
        name=AGENT_NAME,
        description="Formal verification & failure diagnosis agent calling MCP verifier/sandbox.",
        host=cfg.a2a_host,
        port=bind_port,
        skills=[
            a2a_pb2.AgentSkill(
                id="verify_and_diagnose",
                name="Verify and Diagnose",
                description=(
                    "Run candidate through MCP sandbox + Z3 verifier and diagnose failures."
                ),
                tags=["mcp", "z3", "hypothesis", "critic"],
            ),
            a2a_pb2.AgentSkill(
                id="classify_failure_pattern",
                name="Classify Failure Pattern",
                description="Map VerificationResult into concise failure class & constraint rule.",
                tags=["diagnosis", "postmortem"],
            ),
        ],
    )
    task_store = SQLiteTaskStore(cfg.db_path)
    return make_a2a_fastapi_app(
        agent_card=card,
        executor=CriticExecutor(config=cfg, mcp_pool=pool, telemetry=tel),
        task_store=task_store,
    )


def main() -> None:
    cfg = VeriEvolveConfig.from_env()
    port = get_env_port("VERIEVOLVE_CRITIC_PORT", cfg.critic_port)
    app = create_critic_app(config=cfg, port=port)
    uvicorn.run(app, host=cfg.a2a_host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
