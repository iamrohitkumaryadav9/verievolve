# ADR-0004: A2A v1.4 Protobuf Contracts, SQLite WAL Task/Lease Persistence, and In-Process Mesh

- **Status:** Accepted (Phase 4)
- **Date:** 2026-12-20
- **Decision Makers:** VeriEvolve Architecture Team (CSE594A: Agentic Reasoning)

## Context

`a2a-sdk==1.4.1` differs substantially from older v0.x tutorials:
- `a2a.server.apps` no longer exists; FastAPI integration uses `create_agent_card_routes`, `create_jsonrpc_routes`, and `add_a2a_routes_to_fastapi`.
- All wire models (`AgentCard`, `AgentInterface`, `AgentSkill`, `Task`, `TaskState`, `Message`, `Part`, `SendMessageRequest`, `StreamResponse`) are **Protobuf messages** (`google._upb._message`), not Pydantic models.
- `TransportProtocol.JSONRPC.value` is `"JSONRPC"` (calling `str(...)` yields `"TransportProtocol.JSONRPC"`).
- `DatabaseTaskStore` requires an external ORM/async stack not in our slim `.venv`.

Additionally, the Windows host has **~5.75 GB free RAM**, no POSIX `fcntl`, and runs Ollama CPU inference at ~3–6 tok/s on 7B models.

## Decisions

### 1. Zero-ORM `SQLiteTaskStore` with Native Protobuf Persistence
- Implement `SQLiteTaskStore(TaskStore)` directly on the existing `a2a_tasks` table (`WAL` mode, `synchronous=NORMAL`).
- Store wire bytes (`task.SerializeToString()`) in `payload_blob` and human-inspectable JSON (`MessageToJson(task, preserving_proto_field_name=True)`) in `payload_json`, indexed by `(task_id, context_id, state, updated_at)`.
- Every `AgentExecutor` explicitly drives `TaskUpdater` transitions: `TASK_STATE_SUBMITTED` → `TASK_STATE_WORKING` → `TASK_STATE_COMPLETED` | `TASK_STATE_FAILED`, emitting `a2a_task_transition` events to JSONL telemetry.

### 2. Dual-Layer Offline `OllamaGateway` Lock (Windows-Native, Zero `fcntl`)
- Loopback-only enforcement (`127.0.0.1`, `localhost`, `::1`); fails closed on any external URL.
- **Layer 1 (in-process):** `asyncio.Semaphore(1)`.
- **Layer 2 (cross-process):** Atomic SQLite WAL lease on `ollama_lease` via `BEGIN IMMEDIATE`, storing `holder_id`, `acquired_at_epoch`, and bounded `expires_at_epoch` (`ttl_s`). Stale expired leases are safely taken over to prevent crash deadlocks, and release checks `WHERE holder_id = ?` inside `finally:`.
- Conservative RAM caps: `num_ctx=4096`, bounded `num_predict` (default `640`), `format="json"`, deterministic `seed`, exponential backoff retries on transient loopback timeouts/5xx, and real token/latency logging (`prompt_eval_count`, `eval_count`, `duration_ms`).
- Injectable `httpx.AsyncBaseTransport` enables 100% deterministic CI tests without mocking solver logic.

### 3. True A2A → Pooled MCP `stdio` Wiring
- `critic_a2a` never imports Z3 or runs candidate code in-process. Instead, it uses `MCPClientPool` (`AsyncExitStack` over `mcp.client.stdio.stdio_client`, serialized per server with `asyncio.Lock`) to keep `sandbox_server` and `verifier_server` warm and avoid per-call process spawn overhead.
- `orchestrator_a2a` injects `A2ALLMProposalHook` directly into Phase 3's `HybridEngine` (zero refactoring of `map_elites.py` or `genetic_ops.py`), chaining `librarian_a2a.retrieve_skills` → `mutator_a2a.propose_ast_diff` → `critic_a2a.verify_and_diagnose` → (`librarian_a2a.record_postmortem` + bounded `mutator_a2a.repair_from_counterexample` loop) → `librarian_a2a.distill_breakthrough`.

### 4. Dual Deployment Mode (Standalone & Single-Process Multi-Port)
- Each agent provides a standalone `if __name__ == "__main__":` entrypoint for distributed multi-process operation (`127.0.0.1:8100–8103`).
- `create_in_process_mesh()` / `run_mesh_forever()` launches all 4 `uvicorn.Server` instances inside one Python process via `asyncio.gather` (with `install_signal_handlers` disabled), avoiding 4× Python/Z3 memory duplication on 16 GB RAM hosts.

### 5. Deterministic Checkpointing (`CheckpointStore`)
- After every generation, `orchestrator_a2a` saves `generation`, counters, `HybridEngine._seq`, serialized `random.Random.getstate()` tuples (via reversible `__tuple__` JSON encoding), and `PlateauDetector` states into `checkpoints`.
- `resume_checkpoint` restores exact island RNG and stagnation state and resumes seamlessly from `last_gen + 1` after complete mesh teardown/reboot.

## Consequences
- **Positive:** Full `a2a-sdk==1.4.1` compliance; guaranteed single-model concurrency across threads and processes; real end-to-end A2A → MCP → Z3 → Voyager verification; resilient overnight runs.
- **Negative / Trade-offs:** Single-process mesh shares one event loop; blocking Z3 calls remain routed through pooled MCP stdio child processes (keeping FastAPI responsive!).
