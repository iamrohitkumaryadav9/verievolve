"""Tests for Pydantic v2 schemas, config guardrails, SQLite WAL+FTS5, and OTel telemetry."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError
from src.core.config import VeriEvolveConfig
from src.core.db import (
    ensure_run,
    get_candidate,
    init_db,
    insert_candidate,
    list_events,
    search_skills_bm25,
    upsert_skill,
)
from src.core.schemas import (
    Candidate,
    Counterexample,
    SkillEntry,
    VerificationResult,
)
from src.core.telemetry import TelemetryRuntime


def test_verification_result_soundness_guards() -> None:
    with pytest.raises(ValidationError):
        VerificationResult(
            candidate_id="c1",
            track="sorting_networks",
            status="UNKNOWN",
            is_formally_proven=True,
            z3_version="5.5.0",
            z3_seed=0,
            timeout_ms=1000,
            solver_ms=1.0,
        )

    with pytest.raises(ValidationError):
        VerificationResult(
            candidate_id="c2",
            track="sorting_networks",
            status="PROVEN_UNSAT",
            is_formally_proven=False,
            z3_version="5.5.0",
            z3_seed=0,
            timeout_ms=1000,
            solver_ms=1.0,
        )

    with pytest.raises(ValidationError):
        VerificationResult(
            candidate_id="c3",
            track="sorting_networks",
            status="PROVEN_UNSAT",
            is_formally_proven=True,
            z3_version="5.5.0",
            z3_seed=0,
            timeout_ms=1000,
            solver_ms=1.0,
            counterexample=Counterexample(
                track="sorting_networks",
                source="z3_smt",
                witness_repr="10",
                minimized=True,
                violated_invariant="sorted",
            ),
        )


def test_skill_entry_rejects_unproven_verified_primitive() -> None:
    with pytest.raises(ValidationError):
        SkillEntry(
            skill_id="s1",
            kind="verified_primitive",
            track="sorting_networks",
            title="Invalid Primitive",
            summary="Should fail validation.",
            source_candidate_id="c1",
            z3_proven=False,
        )

    # Failure post-mortems are allowed with z3_proven=False.
    pm = SkillEntry(
        skill_id="s2",
        kind="failure_postmortem",
        track="bin_packing",
        title="Zero divisor on tight fit",
        summary="Division by remaining - item fails when item == remaining.",
        constraint_rule="Guard remaining - item > 0 before dividing.",
        source_candidate_id="c2",
        z3_proven=False,
    )
    assert pm.kind == "failure_postmortem"


def test_config_enforces_offline_loopback_only() -> None:
    with pytest.raises(ValidationError):
        VeriEvolveConfig(ollama_base_url="https://api.openai.com/v1")

    with pytest.raises(ValidationError):
        VeriEvolveConfig(a2a_host="0.0.0.0")  # noqa: S104 - negative test verifying rejection

    cfg = VeriEvolveConfig()
    assert cfg.active_model == "llama3.2:3b"
    assert cfg.benchmark_model == "qwen2.5-coder:7b-instruct-q4_K_M"
    assert cfg.ollama_num_parallel == 1
    assert cfg.ollama_max_loaded_models == 1


def test_sqlite_wal_fts5_and_constraints(tmp_path: Path) -> None:
    db_path = tmp_path / "verievolve_test.db"
    conn = init_db(db_path)
    try:
        mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
        fk = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
        assert mode == "wal"
        assert fk == 1

        ensure_run(
            conn,
            run_id="run_1",
            track="sorting_networks",
            problem_instance="sort_n6",
            config={"seed": 42},
            seed=42,
        )
        cand = Candidate(
            candidate_id="cand_001",
            run_id="run_1",
            track="sorting_networks",
            problem_instance="sort_n6",
            island_id=0,
            generation=0,
            parent_ids=[],
            operator="seed_baseline",
            source_code="def f() -> int:\n    return 6\n",
            ir_payload={"n_wires": 6, "comparators": [[0, 1]]},
            diff_sha256="a" * 64,
            seed=42,
            behavior_descriptor=(12.0, 5.0),
            fitness=-14.5,
            metrics={"size": 12.0, "depth": 5.0},
        )
        insert_candidate(conn, cand)
        loaded = get_candidate(conn, "cand_001")
        assert loaded is not None
        assert loaded.candidate_id == "cand_001"
        assert loaded.behavior_descriptor == (12.0, 5.0)

        # DB CHECK constraint must reject unproven verified_primitive even bypassing Pydantic.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO skills(
                    skill_id, kind, track, title, pattern_tags_json, summary,
                    code_or_ir, constraint_rule, source_candidate_id, z3_proven,
                    usage_count, hit_success_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    "bad_skill",
                    "verified_primitive",
                    "sorting_networks",
                    "Bad",
                    "[]",
                    "Unproven",
                    "",
                    "",
                    "cand_001",
                    0,
                    0,
                    0,
                    "2026-12-20T00:00:00+00:00",
                ),
            )

        upsert_skill(
            conn,
            SkillEntry(
                skill_id="sk_div",
                kind="failure_postmortem",
                track="bin_packing",
                title="Division by zero on exact fit slack",
                pattern_tags=["division", "slack", "exact-fit"],
                summary="When item equals remaining, remaining - item is zero.",
                constraint_rule="Check remaining > item before dividing by slack.",
                source_candidate_id="cand_001",
                z3_proven=False,
            ),
        )
        upsert_skill(
            conn,
            SkillEntry(
                skill_id="sk_other",
                kind="failure_postmortem",
                track="bin_packing",
                title="Bimodal burst overflow",
                pattern_tags=["bimodal", "burst"],
                summary="Large ML VMs stall small-bin packing heuristics.",
                constraint_rule="Penalize fragmenting large host gaps.",
                source_candidate_id="cand_001",
                z3_proven=False,
            ),
        )

        hits = search_skills_bm25(conn, query="division slack zero", track="bin_packing")
        assert hits
        assert hits[0].skill_id == "sk_div"

        # Special FTS5 syntax chars must not crash queries.
        sanitized = search_skills_bm25(conn, query='("division"* OR NOT : )', track="bin_packing")
        assert any(h.skill_id == "sk_div" for h in sanitized)
    finally:
        conn.close()


def test_telemetry_writes_jsonl_without_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db_path = tmp_path / "tel.db"
    conn = init_db(db_path)
    span_path = tmp_path / "spans.jsonl"
    event_path = tmp_path / "events.jsonl"
    telemetry = TelemetryRuntime(
        service_name="verievolve-test",
        span_log_path=span_path,
        event_log_path=event_path,
        mirror_stderr=False,
        db_conn=conn,
    )
    try:
        with telemetry.tracer.start_as_current_span("z3_verify") as span:
            span.set_attribute("track", "sorting_networks")
            telemetry.emit_event(
                run_id="run_tel",
                event_type="verification_completed",
                agent_name="critic_a2a",
                duration_ms=12.5,
                payload={"status": "PROVEN_UNSAT"},
            )
    finally:
        telemetry.shutdown()
        conn.close()

    captured = capsys.readouterr()
    assert captured.out == ""

    spans = [json.loads(line) for line in span_path.read_text(encoding="utf-8").splitlines()]
    assert len(spans) == 1
    assert spans[0]["name"] == "z3_verify"
    assert spans[0]["attributes"]["track"] == "sorting_networks"

    events_disk = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
    assert len(events_disk) == 1
    assert events_disk[0]["trace_id"] == spans[0]["trace_id"]

    conn2 = init_db(db_path)
    try:
        events_db = list_events(conn2, "run_tel")
        assert len(events_db) == 1
        assert events_db[0].event_type == "verification_completed"
    finally:
        conn2.close()
