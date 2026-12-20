---
description: Standards for VeriEvolve Agent2Agent (A2A) services using a2a-sdk over local HTTP/FastAPI with explicit task lifecycle, retry/backoff, Semaphore(1) Ollama gating, and SQLite checkpointing.
trigger: glob
globs:
  - "src/agents/**/*.py"
---

# A2A Multi-Agent Mesh Standards

1. **Official SDK Compliance:**
   - Use only verified classes and routes from the installed `a2a-sdk` version in `.venv`.
   - Every agent service must run over loopback HTTP (`127.0.0.1` only — never bind `0.0.0.0`) via FastAPI/Starlette + Uvicorn and publish a compliant Agent Card at `/.well-known/agent-card.json` (plus any legacy alias only if required by SDK).
   - Declare explicit `name`, `description`, `url`, `version`, `capabilities`, `defaultInputModes`, `defaultOutputModes`, and typed `skills` on every Agent Card.

2. **Explicit Task State Machine:**
   - Model every task transition explicitly (`submitted` -> `working` -> `completed` | `failed` | `canceled`). Reject illegal transitions and persist state transitions to SQLite before emitting terminal responses.
   - Every task carries `task_id`, `context_id` (evolution run ID), `parent_task_id`, `correlation_id` (OTel trace ID), and `idempotency_key` so retries never duplicate archive insertions.

3. **Single-Model Inference Gatekeeper:**
   - Only `mutator_a2a` (and `librarian_a2a` when performing optional summarization) may call local Ollama.
   - Route ALL Ollama HTTP requests through a single shared `InferenceGatekeeper` enforcing `asyncio.Semaphore(1)` (or cross-process SQLite/file lease lock when running as separate OS processes!) so RAM never spikes past one loaded model on 16 GB RAM.
   - Enforce strict per-call timeouts, bounded `num_predict` / `num_ctx`, and exponential backoff with jitter on transient `httpx`/Ollama errors.

4. **Fault Tolerance & Overnight Checkpointing:**
   - Retry transient A2A HTTP/MCP transport errors with capped exponential backoff (e.g., max 3 attempts, 0.5s * 2^attempt + jitter). Do NOT blindly retry deterministic failures (`AST_REJECTED`, `Z3_SAT_INVALID`).
   - Checkpoint orchestrator loop state (generation counter, island archives, RNG seeds, pending task IDs, plateau counters) into SQLite (`WAL` mode) at the end of every generation so runs survive interruption and resume deterministically.

5. **Inter-Agent Boundaries:**
   - `orchestrator_a2a`: schedule, island migration, plateau detection, routing. Never calls Ollama or Z3 directly.
   - `mutator_a2a`: proposes compact structured `ASTDiff` candidates (never full-file rewrites). Never self-certifies validity.
   - `critic_a2a`: calls `verifier_server` via MCP, converts Z3 counterexamples / Hypothesis failures into structured mathematical failure hypotheses.
   - `librarian_a2a`: persists Z3-proven primitives and recurring failure post-mortems into the Voyager SQLite FTS5 Skill Library. Never inserts unproven code into the verified primitives table.
