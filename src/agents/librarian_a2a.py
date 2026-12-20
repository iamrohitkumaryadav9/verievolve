"""Librarian A2A service (port 8103): Voyager SQLite FTS5 Skill Library steward."""

from __future__ import annotations

import uvicorn
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import a2a_pb2
from fastapi import FastAPI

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
from src.core.config import VeriEvolveConfig
from src.core.db import init_db
from src.core.schemas import Counterexample, SkillKind, TrackId
from src.core.telemetry import TelemetryRuntime
from src.evolution.skill_library import VoyagerSkillLibrary

AGENT_NAME = "librarian_a2a"


class LibrarianExecutor(AgentExecutor):
    """Handles retrieve_skills, distill_breakthrough, and record_postmortem."""

    def __init__(self, *, config: VeriEvolveConfig, telemetry: TelemetryRuntime) -> None:
        self._config = config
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
        conn = init_db(self._config.db_path)
        try:
            lib = VoyagerSkillLibrary(conn)
            p = envelope.payload
            if envelope.skill == "retrieve_skills":
                track: TrackId = (
                    "sorting_networks" if p.get("track") == "sorting_networks" else "bin_packing"
                )
                query = str(p.get("query", ""))
                raw_kind = p.get("kind")
                kind: SkillKind | None = (
                    "verified_primitive"
                    if raw_kind == "verified_primitive"
                    else ("failure_postmortem" if raw_kind == "failure_postmortem" else None)
                )
                raw_limit = p.get("limit", 6)
                limit = int(raw_limit) if isinstance(raw_limit, (int, float)) else 6
                skills = lib.retrieve(query=query, track=track, kind=kind, limit=limit)
                ctx_text = lib.format_prompt_context(query=query, track=track, limit=limit)
                self._telemetry.emit_event(
                    run_id=run_id,
                    event_type="skill_retrieved",
                    agent_name=AGENT_NAME,
                    payload={"count": len(skills), "track": track},
                )
                await complete_with_json(
                    updater,
                    {
                        "skills": [s.model_dump(mode="json") for s in skills],
                        "prompt_context": ctx_text,
                    },
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
            elif envelope.skill == "distill_breakthrough":
                track_d: TrackId = (
                    "sorting_networks" if p.get("track") == "sorting_networks" else "bin_packing"
                )
                z3_proven = bool(p.get("z3_proven", False))
                tags_raw = p.get("pattern_tags", [])
                tags = [str(t) for t in tags_raw] if isinstance(tags_raw, list) else []
                entry = lib.store_verified_primitive(
                    track=track_d,
                    title=str(p.get("title", "Verified breakthrough")),
                    summary=str(p.get("summary", "")),
                    code_or_ir=str(p.get("code_or_ir", "")),
                    pattern_tags=tags,
                    source_candidate_id=str(p.get("source_candidate_id", "unknown")),
                    z3_proven=z3_proven,
                    constraint_rule=str(p.get("constraint_rule", "")),
                    signature=str(p["signature"]) if p.get("signature") else None,
                )
                self._telemetry.emit_event(
                    run_id=run_id,
                    event_type="skill_stored",
                    agent_name=AGENT_NAME,
                    candidate_id=entry.source_candidate_id,
                    payload={"skill_id": entry.skill_id, "kind": entry.kind},
                )
                await complete_with_json(
                    updater,
                    {"stored": True, "skill": entry.model_dump(mode="json")},
                    agent_name=AGENT_NAME,
                    telemetry=self._telemetry,
                    run_id=run_id,
                    skill=envelope.skill,
                )
            elif envelope.skill == "record_postmortem":
                track_p: TrackId = (
                    "sorting_networks" if p.get("track") == "sorting_networks" else "bin_packing"
                )
                ce_raw = p.get("counterexample")
                if not isinstance(ce_raw, dict):
                    raise ValueError("record_postmortem requires a 'counterexample' dict.")
                ce = Counterexample.model_validate(ce_raw)
                tags_raw_p = p.get("pattern_tags", [])
                tags_p = [str(t) for t in tags_raw_p] if isinstance(tags_raw_p, list) else []
                entry, created_new = lib.store_failure_postmortem(
                    track=track_p,
                    counterexample=ce,
                    title=str(p.get("title", f"{track_p}: {ce.violated_invariant}")),
                    summary=str(p.get("summary", ce.failure_hypothesis)),
                    constraint_rule=str(
                        p.get("constraint_rule", f"Avoid violating {ce.violated_invariant}.")
                    ),
                    pattern_tags=tags_p,
                    source_candidate_id=str(p.get("source_candidate_id", "unknown")),
                )
                self._telemetry.emit_event(
                    run_id=run_id,
                    event_type="skill_stored",
                    agent_name=AGENT_NAME,
                    candidate_id=entry.source_candidate_id,
                    payload={
                        "skill_id": entry.skill_id,
                        "kind": entry.kind,
                        "created_new": created_new,
                    },
                )
                await complete_with_json(
                    updater,
                    {
                        "stored": True,
                        "created_new": created_new,
                        "skill": entry.model_dump(mode="json"),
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
                {"error_code": "LIBRARIAN_ERROR", "message": str(exc)},
                agent_name=AGENT_NAME,
                telemetry=self._telemetry,
                run_id=run_id,
                skill=envelope.skill,
            )
        finally:
            conn.close()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id or "unknown",
            context_id=context.context_id or "default",
        )
        await updater.cancel()


def create_librarian_app(
    *,
    config: VeriEvolveConfig | None = None,
    port: int | None = None,
    telemetry: TelemetryRuntime | None = None,
) -> FastAPI:
    cfg = config or VeriEvolveConfig.from_env()
    bind_port = port or cfg.librarian_port
    tel = telemetry or TelemetryRuntime(
        service_name=AGENT_NAME,
        span_log_path=cfg.span_log_path,
        event_log_path=cfg.jsonl_log_path,
    )
    card = build_agent_card(
        name=AGENT_NAME,
        description=(
            "Voyager SQLite FTS5 Skill Library agent for verified primitives & post-mortems."
        ),
        host=cfg.a2a_host,
        port=bind_port,
        skills=[
            a2a_pb2.AgentSkill(
                id="retrieve_skills",
                name="Retrieve Voyager Skills",
                description="Hybrid BM25 + success-rate retrieval over SQLite FTS5.",
                tags=["voyager", "fts5", "bm25"],
            ),
            a2a_pb2.AgentSkill(
                id="distill_breakthrough",
                name="Distill Verified Primitive",
                description="Store Z3-proven primitives (strictly rejects unproven entries).",
                tags=["voyager", "verified"],
            ),
            a2a_pb2.AgentSkill(
                id="record_postmortem",
                name="Record Failure Post-Mortem",
                description="Deduplicate and store Z3/Hypothesis failure constraints.",
                tags=["voyager", "postmortem"],
            ),
        ],
    )
    task_store = SQLiteTaskStore(cfg.db_path)
    return make_a2a_fastapi_app(
        agent_card=card,
        executor=LibrarianExecutor(config=cfg, telemetry=tel),
        task_store=task_store,
    )


def main() -> None:
    cfg = VeriEvolveConfig.from_env()
    port = get_env_port("VERIEVOLVE_LIBRARIAN_PORT", cfg.librarian_port)
    app = create_librarian_app(config=cfg, port=port)
    uvicorn.run(app, host=cfg.a2a_host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
