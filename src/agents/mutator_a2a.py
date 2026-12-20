"""Mutator A2A service (port 8101): AST-diff proposals via Semaphore(1) OllamaGateway."""

from __future__ import annotations

import json
import re
import uuid

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import a2a_pb2
from fastapi import FastAPI
from pydantic import ValidationError

from src.agents.common import (
    begin_task_work,
    build_agent_card,
    complete_with_json,
    extract_request_envelope,
    fail_with_json,
    get_env_port,
    make_a2a_fastapi_app,
)
from src.agents.task_store import SQLiteTaskStore
from src.core.ast_patcher import ASTPatchError, apply_ast_diff, validate_ast
from src.core.config import VeriEvolveConfig
from src.core.ollama_gateway import OllamaGateway, OllamaGatewayError
from src.core.schemas import ASTPatchOp, TrackId
from src.core.telemetry import TelemetryRuntime
from src.problems.sorting_networks import format_network_source, validate_comparators

AGENT_NAME = "mutator_a2a"
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)

_SYSTEM_PROMPT = (
    "You are VeriEvolve's algorithmic mutation engine. Respond ONLY with a single JSON object. "
    'For bin_packing, return {"rationale": "...", "ops": [{"op": "replace_node", '
    '"target_symbol": "score_bin", "new_code": "def score_bin(...):\\n    return ..."}]}. '
    "Never use os, sys, subprocess, open, eval, exec, getattr, or underscore attributes. "
    'For sorting_networks, return {"rationale": "...", "comparators": [[i, j], ...]}.'
)


def _extract_json_dict(raw_text: str) -> dict[str, object]:
    text = raw_text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return dict(parsed)
    except json.JSONDecodeError:
        pass
    match = _JSON_OBJ_RE.search(text)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return dict(parsed)
    raise ValueError("LLM response did not contain a valid JSON object.")


def _build_prompt(
    *,
    skill: str,
    track: TrackId,
    parent_source: str,
    skills_context: str,
    critic_rule: str,
    counterexample_text: str,
) -> str:
    parts = [
        f"Task: {skill}",
        f"Track: {track}",
        "Parent source code:",
        parent_source.strip(),
    ]
    if skills_context.strip():
        parts.append("Voyager Memory Context:\n" + skills_context.strip())
    if critic_rule.strip():
        parts.append("Critic Constraint Rule:\n" + critic_rule.strip())
    if counterexample_text.strip():
        parts.append("Previous Counterexample to Fix:\n" + counterexample_text.strip())
    if track == "bin_packing":
        parts.append(
            "Propose a compact ASTPatchOp replacing `score_bin(item, remaining, capacity, step, "
            "total_bins) -> float`. Keep all denominators strictly non-zero across "
            "0 < item <= remaining <= capacity."
        )
    else:
        parts.append(
            "Propose a valid ascending comparator list `comparators` with 0 <= i < j < N "
            "aiming to reduce comparator count or depth while sorting all binary vectors."
        )
    return "\n\n".join(parts)


class MutatorExecutor(AgentExecutor):
    """Handles propose_ast_diff and repair_from_counterexample via OllamaGateway."""

    def __init__(
        self,
        *,
        config: VeriEvolveConfig,
        gateway: OllamaGateway,
        telemetry: TelemetryRuntime,
    ) -> None:
        self._config = config
        self._gateway = gateway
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
            if envelope.skill not in {"propose_ast_diff", "repair_from_counterexample"}:
                await fail_with_json(
                    updater,
                    {"error_code": "UNKNOWN_SKILL", "message": f"Unknown skill: {envelope.skill}"},
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
                return

            p = envelope.payload
            track: TrackId = (
                "sorting_networks" if p.get("track") == "sorting_networks" else "bin_packing"
            )
            parent_id = str(p.get("parent_candidate_id", "parent"))
            parent_source = str(p.get("parent_source", ""))
            if not parent_source.strip():
                raise ValueError("parent_source must be non-empty.")
            skills_context = str(p.get("skills_context", ""))
            critic_rule = str(p.get("critic_rule", ""))
            ce_text = str(p.get("counterexample", ""))
            seed_raw = p.get("seed", 42)
            seed = int(seed_raw) if isinstance(seed_raw, (int, float)) else 42
            n_wires_raw = p.get("n_wires", 6)
            n_wires = int(n_wires_raw) if isinstance(n_wires_raw, (int, float)) else 6

            prompt = _build_prompt(
                skill=envelope.skill,
                track=track,
                parent_source=parent_source,
                skills_context=skills_context,
                critic_rule=critic_rule,
                counterexample_text=ce_text,
            )

            last_err = ""
            for attempt in range(2):
                eff_prompt = (
                    prompt
                    if attempt == 0
                    else (
                        prompt + f"\n\nPrevious output was invalid ({last_err}). "
                        "Fix strictly and return ONLY valid JSON."
                    )
                )
                llm_res = await self._gateway.generate(
                    prompt=eff_prompt,
                    system=_SYSTEM_PROMPT,
                    json_mode=True,
                    temperature=0.2 if attempt == 0 else 0.0,
                    seed=seed + attempt,
                    run_id=run_id,
                    agent_name=AGENT_NAME,
                )
                try:
                    data = _extract_json_dict(llm_res.response_text)
                    rationale = str(data.get("rationale", ""))[:1000]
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
                        canonical = validate_comparators(n_wires, pairs)
                        new_src = format_network_source(n_wires, canonical)
                        # Extract just the get_comparators function cleanly.
                        comp_fn = new_src.split("\n\n\n", 1)[1]
                        ops = [
                            ASTPatchOp(
                                op="replace_node",
                                target_symbol="get_comparators",
                                new_code=comp_fn,
                            )
                        ]
                    else:
                        raise ValueError("JSON must include non-empty 'ops' (or 'comparators').")

                    patched_src, ast_diff = apply_ast_diff(
                        parent_source,
                        parent_candidate_id=parent_id,
                        track=track,
                        ops=ops,
                        rationale=rationale,
                        diff_id=f"diff_{uuid.uuid4().hex[:10]}",
                        raise_on_violation=False,
                    )
                    if not ast_diff.ast_gate_passed:
                        last_err = "; ".join(ast_diff.ast_violations)
                        if attempt == 0:
                            continue
                        await complete_with_json(
                            updater,
                            {
                                "accepted": False,
                                "ast_gate_passed": False,
                                "ast_violations": ast_diff.ast_violations,
                                "diff": ast_diff.model_dump(mode="json"),
                                "patched_source": "",
                                "tokens_in": llm_res.tokens_in,
                                "tokens_out": llm_res.tokens_out,
                                "duration_ms": llm_res.duration_ms,
                                "model": llm_res.model,
                            },
                            agent_name=AGENT_NAME,
                            telemetry=self._telemetry,
                            run_id=run_id,
                            skill=envelope.skill,
                        )
                        return

                    # Extra sanity re-validation of full patched module.
                    final_gate = validate_ast(patched_src)
                    if not final_gate.passed:
                        last_err = "; ".join(v.message for v in final_gate.violations)
                        continue

                    await complete_with_json(
                        updater,
                        {
                            "accepted": True,
                            "ast_gate_passed": True,
                            "ast_violations": [],
                            "diff": ast_diff.model_dump(mode="json"),
                            "patched_source": patched_src,
                            "rationale": rationale,
                            "operator": (
                                "llm_repair_diff"
                                if envelope.skill == "repair_from_counterexample"
                                else "llm_ast_diff"
                            ),
                            "tokens_in": llm_res.tokens_in,
                            "tokens_out": llm_res.tokens_out,
                            "duration_ms": llm_res.duration_ms,
                            "model": llm_res.model,
                        },
                        agent_name=AGENT_NAME,
                        telemetry=self._telemetry,
                        run_id=run_id,
                        skill=envelope.skill,
                    )
                    return
                except (ValueError, ValidationError, ASTPatchError, json.JSONDecodeError) as exc:
                    last_err = str(exc)

            await fail_with_json(
                updater,
                {
                    "error_code": "INVALID_LLM_PROPOSAL",
                    "message": f"Mutator failed to produce valid ASTDiff: {last_err}",
                },
                agent_name=AGENT_NAME,
                telemetry=self._telemetry,
                run_id=run_id,
                skill=envelope.skill,
            )
        except (OllamaGatewayError, ValueError) as exc:
            await fail_with_json(
                updater,
                {"error_code": "MUTATOR_ERROR", "message": str(exc)},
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


def create_mutator_app(
    *,
    config: VeriEvolveConfig | None = None,
    gateway: OllamaGateway | None = None,
    port: int | None = None,
    telemetry: TelemetryRuntime | None = None,
) -> FastAPI:
    cfg = config or VeriEvolveConfig.from_env()
    bind_port = port or cfg.mutator_port
    tel = telemetry or TelemetryRuntime(
        service_name=AGENT_NAME,
        span_log_path=cfg.span_log_path,
        event_log_path=cfg.jsonl_log_path,
    )
    gw = gateway or OllamaGateway(
        db_path=cfg.db_path,
        base_url=cfg.ollama_base_url,
        model=cfg.active_model,
        num_ctx=cfg.ollama_num_ctx,
        num_predict=cfg.ollama_num_predict,
        timeout_s=cfg.ollama_timeout_s,
        telemetry=tel,
    )
    card = build_agent_card(
        name=AGENT_NAME,
        description="Local Ollama AST-diff proposer & repair agent behind Semaphore(1) lease.",
        host=cfg.a2a_host,
        port=bind_port,
        skills=[
            a2a_pb2.AgentSkill(
                id="propose_ast_diff",
                name="Propose AST Diff",
                description="Generate compact allowlisted ASTPatchOp proposals via local Ollama.",
                tags=["ollama", "ast-diff", "mutation"],
            ),
            a2a_pb2.AgentSkill(
                id="repair_from_counterexample",
                name="Repair From Counterexample",
                description="Propose targeted AST repair given Z3 counterexample & Critic rule.",
                tags=["ollama", "repair", "z3"],
            ),
        ],
    )
    task_store = SQLiteTaskStore(cfg.db_path)
    return make_a2a_fastapi_app(
        agent_card=card,
        executor=MutatorExecutor(config=cfg, gateway=gw, telemetry=tel),
        task_store=task_store,
    )


def main() -> None:
    cfg = VeriEvolveConfig.from_env()
    port = get_env_port("VERIEVOLVE_MUTATOR_PORT", cfg.mutator_port)
    app = create_mutator_app(config=cfg, port=port)
    uvicorn.run(app, host=cfg.a2a_host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
