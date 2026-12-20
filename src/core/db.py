"""SQLite WAL + FTS5 persistence layer for VeriEvolve."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import datetime
from pathlib import Path

from src.core.schemas import (
    Candidate,
    EventType,
    EvolutionEvent,
    OperatorKind,
    SkillEntry,
    SkillKind,
    TrackId,
    VerificationResult,
    utc_now,
)

SCHEMA_VERSION = 1

_MIGRATION_V1 = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    track TEXT NOT NULL CHECK (track IN ('sorting_networks', 'bin_packing')),
    problem_instance TEXT NOT NULL,
    config_json TEXT NOT NULL,
    seed INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    track TEXT NOT NULL CHECK (track IN ('sorting_networks', 'bin_packing')),
    problem_instance TEXT NOT NULL,
    island_id INTEGER NOT NULL CHECK (island_id BETWEEN 0 AND 2),
    generation INTEGER NOT NULL CHECK (generation >= 0),
    parent_ids_json TEXT NOT NULL,
    operator TEXT NOT NULL,
    source_code TEXT NOT NULL,
    ir_json TEXT NOT NULL,
    diff_sha256 TEXT NOT NULL,
    seed INTEGER NOT NULL,
    behavior_x REAL NOT NULL,
    behavior_y REAL NOT NULL,
    fitness REAL NOT NULL,
    metrics_json TEXT NOT NULL,
    verification_json TEXT,
    is_formally_proven INTEGER NOT NULL DEFAULT 0 CHECK (is_formally_proven IN (0, 1)),
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candidates_run_island
    ON candidates(run_id, island_id, generation);
CREATE INDEX IF NOT EXISTS idx_candidates_run_fitness
    ON candidates(run_id, fitness DESC);

CREATE TABLE IF NOT EXISTS map_elites_cells (
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    island_id INTEGER NOT NULL CHECK (island_id BETWEEN 0 AND 2),
    cell_x INTEGER NOT NULL,
    cell_y INTEGER NOT NULL,
    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
    fitness REAL NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, island_id, cell_x, cell_y)
);

CREATE TABLE IF NOT EXISTS skills (
    skill_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN ('verified_primitive', 'failure_postmortem')),
    track TEXT NOT NULL CHECK (track IN ('sorting_networks', 'bin_packing')),
    title TEXT NOT NULL,
    pattern_tags_json TEXT NOT NULL,
    summary TEXT NOT NULL,
    code_or_ir TEXT NOT NULL,
    constraint_rule TEXT NOT NULL,
    source_candidate_id TEXT NOT NULL,
    z3_proven INTEGER NOT NULL CHECK (z3_proven IN (0, 1)),
    usage_count INTEGER NOT NULL DEFAULT 0 CHECK (usage_count >= 0),
    hit_success_count INTEGER NOT NULL DEFAULT 0 CHECK (hit_success_count >= 0),
    created_at TEXT NOT NULL,
    CHECK (kind != 'verified_primitive' OR z3_proven = 1)
);

CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
    skill_id UNINDEXED,
    track UNINDEXED,
    kind UNINDEXED,
    title,
    pattern_tags,
    summary,
    constraint_rule,
    tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS trg_skills_ai AFTER INSERT ON skills BEGIN
    INSERT INTO skills_fts(skill_id, track, kind, title, pattern_tags, summary, constraint_rule)
    VALUES (
        new.skill_id,
        new.track,
        new.kind,
        new.title,
        new.pattern_tags_json,
        new.summary,
        new.constraint_rule
    );
END;

CREATE TRIGGER IF NOT EXISTS trg_skills_ad AFTER DELETE ON skills BEGIN
    DELETE FROM skills_fts WHERE skill_id = old.skill_id;
END;

CREATE TRIGGER IF NOT EXISTS trg_skills_au AFTER UPDATE ON skills BEGIN
    DELETE FROM skills_fts WHERE skill_id = old.skill_id;
    INSERT INTO skills_fts(skill_id, track, kind, title, pattern_tags, summary, constraint_rule)
    VALUES (
        new.skill_id,
        new.track,
        new.kind,
        new.title,
        new.pattern_tags_json,
        new.summary,
        new.constraint_rule
    );
END;

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    agent_name TEXT,
    island_id INTEGER,
    candidate_id TEXT,
    duration_ms REAL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    payload_json TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_run_seq ON events(run_id, seq);

CREATE TABLE IF NOT EXISTS a2a_tasks (
    task_id TEXT PRIMARY KEY,
    context_id TEXT NOT NULL,
    parent_task_id TEXT,
    state TEXT NOT NULL,
    idempotency_key TEXT UNIQUE,
    payload_blob BLOB NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_a2a_tasks_context ON a2a_tasks(context_id, updated_at);

CREATE TABLE IF NOT EXISTS checkpoints (
    run_id TEXT PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    generation INTEGER NOT NULL CHECK (generation >= 0),
    rng_state_json TEXT NOT NULL,
    plateau_counters_json TEXT NOT NULL,
    pending_task_ids_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ollama_lease (
    lease_id INTEGER PRIMARY KEY CHECK (lease_id = 1),
    holder_id TEXT,
    acquired_at_epoch REAL NOT NULL DEFAULT 0.0,
    expires_at_epoch REAL NOT NULL DEFAULT 0.0
);

INSERT OR IGNORE INTO ollama_lease(lease_id, holder_id, acquired_at_epoch, expires_at_epoch)
VALUES (1, NULL, 0.0, 0.0);
"""

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def open_connection(db_path: Path) -> sqlite3.Connection:
    """Open a WAL-mode SQLite connection with foreign keys and busy timeout enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def init_db(db_path: Path) -> sqlite3.Connection:
    """Open database and apply idempotent schema migrations."""
    conn = open_connection(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );
        """
    )
    row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations;").fetchone()
    current_version = int(row["v"]) if row is not None and row["v"] is not None else 0
    if current_version < SCHEMA_VERSION:
        conn.executescript(_MIGRATION_V1)
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?);",
            (SCHEMA_VERSION, utc_now().isoformat()),
        )
    return conn


def ensure_run(
    conn: sqlite3.Connection,
    *,
    run_id: str,
    track: TrackId,
    problem_instance: str,
    config: dict[str, object],
    seed: int,
    status: str = "running",
) -> None:
    """Insert a run record if missing."""
    now = utc_now().isoformat()
    conn.execute(
        """
        INSERT OR IGNORE INTO runs(
            run_id, track, problem_instance, config_json, seed, status, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (run_id, track, problem_instance, json.dumps(config), seed, status, now, now),
    )


def insert_candidate(conn: sqlite3.Connection, candidate: Candidate) -> None:
    """Persist an immutable Candidate record."""
    verification_json = (
        candidate.verification.model_dump_json() if candidate.verification is not None else None
    )
    is_proven = (
        1 if candidate.verification is not None and candidate.verification.is_formally_proven else 0
    )
    conn.execute(
        """
        INSERT INTO candidates(
            candidate_id, run_id, track, problem_instance, island_id, generation,
            parent_ids_json, operator, source_code, ir_json, diff_sha256, seed,
            behavior_x, behavior_y, fitness, metrics_json, verification_json,
            is_formally_proven, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            candidate.candidate_id,
            candidate.run_id,
            candidate.track,
            candidate.problem_instance,
            candidate.island_id,
            candidate.generation,
            json.dumps(candidate.parent_ids),
            candidate.operator,
            candidate.source_code,
            json.dumps(candidate.ir_payload),
            candidate.diff_sha256,
            candidate.seed,
            candidate.behavior_descriptor[0],
            candidate.behavior_descriptor[1],
            candidate.fitness,
            json.dumps(candidate.metrics),
            verification_json,
            is_proven,
            candidate.created_at.isoformat(),
        ),
    )


def _row_to_candidate(row: sqlite3.Row) -> Candidate:
    ver_raw: str | None = row["verification_json"]
    verification = VerificationResult.model_validate_json(ver_raw) if ver_raw else None
    track_val: TrackId = row["track"]
    operator_val: OperatorKind = row["operator"]
    parent_ids_raw = json.loads(str(row["parent_ids_json"]))
    ir_raw = json.loads(str(row["ir_json"]))
    metrics_raw = json.loads(str(row["metrics_json"]))
    return Candidate(
        candidate_id=str(row["candidate_id"]),
        run_id=str(row["run_id"]),
        track=track_val,
        problem_instance=str(row["problem_instance"]),
        island_id=int(row["island_id"]),
        generation=int(row["generation"]),
        parent_ids=[str(pid) for pid in parent_ids_raw],
        operator=operator_val,
        source_code=str(row["source_code"]),
        ir_payload=dict(ir_raw),
        diff_sha256=str(row["diff_sha256"]),
        seed=int(row["seed"]),
        behavior_descriptor=(float(row["behavior_x"]), float(row["behavior_y"])),
        fitness=float(row["fitness"]),
        metrics={str(k): float(v) for k, v in dict(metrics_raw).items()},
        verification=verification,
        created_at=datetime.fromisoformat(str(row["created_at"])),
    )


def get_candidate(conn: sqlite3.Connection, candidate_id: str) -> Candidate | None:
    """Fetch a Candidate by ID."""
    row = conn.execute(
        "SELECT * FROM candidates WHERE candidate_id = ?;", (candidate_id,)
    ).fetchone()
    if row is None:
        return None
    return _row_to_candidate(row)


def upsert_skill(conn: sqlite3.Connection, skill: SkillEntry) -> None:
    """Insert or update a SkillEntry and synchronize FTS5 via triggers."""
    conn.execute(
        """
        INSERT INTO skills(
            skill_id, kind, track, title, pattern_tags_json, summary,
            code_or_ir, constraint_rule, source_candidate_id, z3_proven,
            usage_count, hit_success_count, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(skill_id) DO UPDATE SET
            title = excluded.title,
            pattern_tags_json = excluded.pattern_tags_json,
            summary = excluded.summary,
            code_or_ir = excluded.code_or_ir,
            constraint_rule = excluded.constraint_rule,
            usage_count = excluded.usage_count,
            hit_success_count = excluded.hit_success_count;
        """,
        (
            skill.skill_id,
            skill.kind,
            skill.track,
            skill.title,
            json.dumps(skill.pattern_tags),
            skill.summary,
            skill.code_or_ir,
            skill.constraint_rule,
            skill.source_candidate_id,
            1 if skill.z3_proven else 0,
            skill.usage_count,
            skill.hit_success_count,
            skill.created_at.isoformat(),
        ),
    )


def _sanitize_fts_query(query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:16])


def _row_to_skill(row: sqlite3.Row) -> SkillEntry:
    kind_val: SkillKind = row["kind"]
    track_val: TrackId = row["track"]
    tags_raw = json.loads(str(row["pattern_tags_json"]))
    return SkillEntry(
        skill_id=str(row["skill_id"]),
        kind=kind_val,
        track=track_val,
        title=str(row["title"]),
        pattern_tags=[str(t) for t in tags_raw],
        summary=str(row["summary"]),
        code_or_ir=str(row["code_or_ir"]),
        constraint_rule=str(row["constraint_rule"]),
        source_candidate_id=str(row["source_candidate_id"]),
        z3_proven=bool(row["z3_proven"]),
        usage_count=int(row["usage_count"]),
        hit_success_count=int(row["hit_success_count"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
    )


def search_skills_bm25(
    conn: sqlite3.Connection,
    *,
    query: str,
    track: TrackId,
    kind: SkillKind | None = None,
    limit: int = 10,
) -> list[SkillEntry]:
    """Retrieve matching skills ordered by SQLite FTS5 BM25 relevance."""
    safe_query = _sanitize_fts_query(query)
    if not safe_query:
        return []
    bounded_limit = max(1, min(limit, 100))
    if kind is not None:
        rows = conn.execute(
            """
            SELECT s.*
            FROM skills_fts AS f
            JOIN skills AS s ON s.skill_id = f.skill_id
            WHERE skills_fts MATCH ? AND f.track = ? AND f.kind = ?
            ORDER BY bm25(skills_fts), s.created_at DESC
            LIMIT ?;
            """,
            (safe_query, track, kind, bounded_limit),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT s.*
            FROM skills_fts AS f
            JOIN skills AS s ON s.skill_id = f.skill_id
            WHERE skills_fts MATCH ? AND f.track = ?
            ORDER BY bm25(skills_fts), s.created_at DESC
            LIMIT ?;
            """,
            (safe_query, track, bounded_limit),
        ).fetchall()
    return [_row_to_skill(row) for row in rows]


def append_event(conn: sqlite3.Connection, event: EvolutionEvent) -> int:
    """Append an EvolutionEvent record and return the SQLite sequence number."""
    cur = conn.execute(
        """
        INSERT INTO events(
            event_id, run_id, trace_id, span_id, event_type, agent_name,
            island_id, candidate_id, duration_ms, tokens_in, tokens_out,
            payload_json, timestamp
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            event.event_id,
            event.run_id,
            event.trace_id,
            event.span_id,
            event.event_type,
            event.agent_name,
            event.island_id,
            event.candidate_id,
            event.duration_ms,
            event.tokens_in,
            event.tokens_out,
            json.dumps(event.payload),
            event.timestamp.isoformat(),
        ),
    )
    if cur.lastrowid is None:
        raise RuntimeError("SQLite failed to return lastrowid for event insert.")
    return int(cur.lastrowid)


def list_events(conn: sqlite3.Connection, run_id: str) -> list[EvolutionEvent]:
    """List events for a run in deterministic sequence order."""
    rows = conn.execute(
        "SELECT * FROM events WHERE run_id = ? ORDER BY seq ASC;", (run_id,)
    ).fetchall()
    results: list[EvolutionEvent] = []
    for row in rows:
        event_type: EventType = row["event_type"]
        island_raw = row["island_id"]
        duration_raw = row["duration_ms"]
        tokens_in_raw = row["tokens_in"]
        tokens_out_raw = row["tokens_out"]
        payload_raw = json.loads(str(row["payload_json"]))
        results.append(
            EvolutionEvent(
                event_id=str(row["event_id"]),
                run_id=str(row["run_id"]),
                seq=int(row["seq"]),
                trace_id=str(row["trace_id"]),
                span_id=str(row["span_id"]),
                event_type=event_type,
                agent_name=str(row["agent_name"]) if row["agent_name"] is not None else None,
                island_id=int(island_raw) if island_raw is not None else None,
                candidate_id=str(row["candidate_id"]) if row["candidate_id"] is not None else None,
                duration_ms=float(duration_raw) if duration_raw is not None else None,
                tokens_in=int(tokens_in_raw) if tokens_in_raw is not None else None,
                tokens_out=int(tokens_out_raw) if tokens_out_raw is not None else None,
                payload=dict(payload_raw),
                timestamp=datetime.fromisoformat(str(row["timestamp"])),
            )
        )
    return results
