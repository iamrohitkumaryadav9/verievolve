"""SQLite WAL TaskStore (native Protobuf `a2a_pb2.Task`) and evolution CheckpointStore."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from a2a.server.context import ServerCallContext
from a2a.server.tasks import TaskStore
from a2a.types import a2a_pb2
from google.protobuf.json_format import MessageToJson
from pydantic import BaseModel, ConfigDict, Field

from src.core.db import ensure_run, init_db
from src.core.schemas import TrackId, utc_now


def _encode_tuple_tree(value: Any) -> Any:
    """Recursively encode Python tuples/lists cleanly for JSON RNG state snapshots."""
    if isinstance(value, tuple):
        return {"__tuple__": [_encode_tuple_tree(v) for v in value]}
    if isinstance(value, list):
        return [_encode_tuple_tree(v) for v in value]
    return value


def _decode_tuple_tree(value: Any) -> Any:
    """Inverse of `_encode_tuple_tree` restoring exact Python `random.Random.getstate()` tuples."""
    if isinstance(value, dict) and "__tuple__" in value and len(value) == 1:
        return tuple(_decode_tuple_tree(v) for v in value["__tuple__"])
    if isinstance(value, list):
        return [_decode_tuple_tree(v) for v in value]
    return value


class SQLiteTaskStore(TaskStore):
    """Zero-ORM WAL-mode SQLite implementation of `a2a.server.tasks.TaskStore`.

    Persists native Protobuf wire bytes (`SerializeToString()`) in `payload_blob`
    alongside canonical JSON (`MessageToJson()`) in `payload_json` for inspection.
    """

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        init_db(db_path).close()

    def _connect(self) -> sqlite3.Connection:
        return init_db(self._db_path)

    async def save(self, task: a2a_pb2.Task, context: ServerCallContext) -> None:
        _ = context
        blob = task.SerializeToString()
        json_text = MessageToJson(task, preserving_proto_field_name=True)
        state_name = a2a_pb2.TaskState.Name(task.status.state)
        now = utc_now().isoformat()
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO a2a_tasks(
                    task_id, context_id, parent_task_id, state,
                    idempotency_key, payload_blob, payload_json, updated_at
                ) VALUES (?, ?, NULL, ?, NULL, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    context_id = excluded.context_id,
                    state = excluded.state,
                    payload_blob = excluded.payload_blob,
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at;
                """,
                (task.id, task.context_id, state_name, blob, json_text, now),
            )
        finally:
            conn.close()

    async def get(self, task_id: str, context: ServerCallContext) -> a2a_pb2.Task | None:
        _ = context
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_blob FROM a2a_tasks WHERE task_id = ?;",
                (task_id,),
            ).fetchone()
            if row is None:
                return None
            task = a2a_pb2.Task()
            task.ParseFromString(bytes(row["payload_blob"]))
            return task
        finally:
            conn.close()

    async def delete(self, task_id: str, context: ServerCallContext) -> None:
        _ = context
        conn = self._connect()
        try:
            conn.execute("DELETE FROM a2a_tasks WHERE task_id = ?;", (task_id,))
        finally:
            conn.close()

    async def list(
        self, params: a2a_pb2.ListTasksRequest, context: ServerCallContext
    ) -> a2a_pb2.ListTasksResponse:
        _ = context
        clauses: list[str] = []
        args: list[object] = []
        if params.context_id:
            clauses.append("context_id = ?")
            args.append(params.context_id)
        if params.status != a2a_pb2.TASK_STATE_UNSPECIFIED:
            clauses.append("state = ?")
            args.append(a2a_pb2.TaskState.Name(params.status))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        page_size = params.page_size if params.page_size > 0 else 50
        bounded_size = min(page_size, 200)
        offset = int(params.page_token) if params.page_token.isdigit() else 0
        conn = self._connect()
        try:
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM a2a_tasks {where};",  # noqa: S608 - literal predicates
                    args,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT payload_blob FROM a2a_tasks
                {where}
                ORDER BY updated_at DESC
                LIMIT ? OFFSET ?;
                """,  # noqa: S608 - literal predicates with '?' bindings
                [*args, bounded_size, offset],
            ).fetchall()
            tasks: list[a2a_pb2.Task] = []
            for row in rows:
                t = a2a_pb2.Task()
                t.ParseFromString(bytes(row["payload_blob"]))
                tasks.append(t)
            next_offset = offset + len(tasks)
            next_token = str(next_offset) if next_offset < total else ""
            return a2a_pb2.ListTasksResponse(
                tasks=tasks,
                next_page_token=next_token,
                page_size=bounded_size,
                total_size=total,
            )
        finally:
            conn.close()

    def count_tasks(self, *, context_id: str | None = None) -> int:
        conn = self._connect()
        try:
            if context_id is not None:
                row = conn.execute(
                    "SELECT COUNT(*) FROM a2a_tasks WHERE context_id = ?;",
                    (context_id,),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM a2a_tasks;").fetchone()
            return int(row[0]) if row is not None else 0
        finally:
            conn.close()


class EvolutionCheckpoint(BaseModel):
    """Serializable checkpoint enabling deterministic kill-and-resume evolution runs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    track: TrackId
    problem_instance: str
    seed: int
    generation: int = Field(ge=0)
    evaluations_count: int = Field(ge=0)
    migrations_count: int = Field(ge=0)
    repairs_attempted: int = Field(ge=0)
    repairs_proven: int = Field(ge=0)
    llm_hook_calls: int = Field(ge=0)
    seq_counter: int = Field(ge=0)
    n_wires: int = 8
    eval_seed_offsets: list[int] = Field(default_factory=lambda: [0])
    island_rng_states: dict[str, object]
    plateau_states: dict[str, dict[str, object]]
    pending_task_ids: list[str] = Field(default_factory=list)


class CheckpointStore:
    """SQLite WAL repository for deterministic evolution run checkpoints."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        init_db(db_path).close()

    def save(self, checkpoint: EvolutionCheckpoint) -> None:
        conn = init_db(self._db_path)
        try:
            ensure_run(
                conn,
                run_id=checkpoint.run_id,
                track=checkpoint.track,
                problem_instance=checkpoint.problem_instance,
                config={
                    "seed": checkpoint.seed,
                    "n_wires": checkpoint.n_wires,
                    "eval_seed_offsets": checkpoint.eval_seed_offsets,
                },
                seed=checkpoint.seed,
            )
            rng_envelope = {
                "track": checkpoint.track,
                "problem_instance": checkpoint.problem_instance,
                "seed": checkpoint.seed,
                "evaluations_count": checkpoint.evaluations_count,
                "migrations_count": checkpoint.migrations_count,
                "repairs_attempted": checkpoint.repairs_attempted,
                "repairs_proven": checkpoint.repairs_proven,
                "llm_hook_calls": checkpoint.llm_hook_calls,
                "seq_counter": checkpoint.seq_counter,
                "n_wires": checkpoint.n_wires,
                "eval_seed_offsets": checkpoint.eval_seed_offsets,
                "island_rng_states": {
                    k: _encode_tuple_tree(v) for k, v in checkpoint.island_rng_states.items()
                },
            }
            now = utc_now().isoformat()
            conn.execute(
                """
                INSERT INTO checkpoints(
                    run_id, generation, rng_state_json, plateau_counters_json,
                    pending_task_ids_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    generation = excluded.generation,
                    rng_state_json = excluded.rng_state_json,
                    plateau_counters_json = excluded.plateau_counters_json,
                    pending_task_ids_json = excluded.pending_task_ids_json,
                    updated_at = excluded.updated_at;
                """,
                (
                    checkpoint.run_id,
                    checkpoint.generation,
                    json.dumps(rng_envelope),
                    json.dumps(checkpoint.plateau_states),
                    json.dumps(checkpoint.pending_task_ids),
                    now,
                ),
            )
            conn.execute(
                "UPDATE runs SET updated_at = ? WHERE run_id = ?;",
                (now, checkpoint.run_id),
            )
        finally:
            conn.close()

    def load(self, run_id: str) -> EvolutionCheckpoint | None:
        conn = init_db(self._db_path)
        try:
            row = conn.execute(
                "SELECT * FROM checkpoints WHERE run_id = ?;",
                (run_id,),
            ).fetchone()
            if row is None:
                return None
            rng_env = json.loads(str(row["rng_state_json"]))
            plateau_states = json.loads(str(row["plateau_counters_json"]))
            pending_ids = json.loads(str(row["pending_task_ids_json"]))
            raw_rng_map = rng_env.get("island_rng_states", {})
            decoded_rng = {str(k): _decode_tuple_tree(v) for k, v in raw_rng_map.items()}
            track_val: TrackId = rng_env["track"]
            return EvolutionCheckpoint(
                run_id=str(row["run_id"]),
                track=track_val,
                problem_instance=str(rng_env["problem_instance"]),
                seed=int(rng_env["seed"]),
                generation=int(row["generation"]),
                evaluations_count=int(rng_env.get("evaluations_count", 0)),
                migrations_count=int(rng_env.get("migrations_count", 0)),
                repairs_attempted=int(rng_env.get("repairs_attempted", 0)),
                repairs_proven=int(rng_env.get("repairs_proven", 0)),
                llm_hook_calls=int(rng_env.get("llm_hook_calls", 0)),
                seq_counter=int(rng_env.get("seq_counter", 0)),
                n_wires=int(rng_env.get("n_wires", 8)),
                eval_seed_offsets=[int(x) for x in rng_env.get("eval_seed_offsets", [0])],
                island_rng_states=decoded_rng,
                plateau_states={str(k): dict(v) for k, v in plateau_states.items()},
                pending_task_ids=[str(t) for t in pending_ids],
            )
        finally:
            conn.close()
