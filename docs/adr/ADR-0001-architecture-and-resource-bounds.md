# ADR-0001: System Architecture, Dual-Brain Execution, and Host Resource Bounds

- **Status:** Accepted (Phase 0 Governance Baseline)
- **Date:** 2026-12-20
- **Decision Makers:** VeriEvolve Architecture Team (CSE594A: Agentic Reasoning)

## Context

VeriEvolve must deliver a production-grade, formally verified neuro-symbolic evolutionary algorithm discovery platform supporting:
- Model Context Protocol (**MCP**) servers including an interactive HTML/SVG **MCP App**,
- Agent2Agent (**A2A**) multi-agent orchestration with checkpointing,
- Hybrid Quality-Diversity evolution (**MAP-Elites** + **Voyager**-style episodic skill library),
- Formal SMT verification (**Z3**) + property-based fuzzing (**Hypothesis**), and
- Reproducible 5-configuration quantitative ablations across two discovery tracks (Sorting Networks and Online Bin Packing / VM Placement).

### Measured Host Environment (2026-12-20 Audit)
| Resource | Measured Value | Constraint Impact |
| :--- | :--- | :--- |
| OS | Windows (PowerShell 5.1, WSL2 present) | Spawn-only `multiprocessing`; no POSIX `fork`/`SIGALRM`/`resource.setrlimit` |
| CPU | Intel Core i5-10210U @ 1.60 GHz (4C / 8T) | No GPU; ~3–6 tok/s on 7B Q4_K_M; brute-force LLM prompting is infeasible |
| RAM | 15.79 GB total (5.75 GB free at audit time) | Strict single-model residency; 7B Q4_K_M requires closing background apps or falling back to 3B |
| Storage | `C:` 214.27 GB used, **23.10 GB free** | Tighter than the 30 GB design ceiling; `<10 GB` total project footprint is mandatory |
| Python / `uv` | System Python 3.15.0; `uv` 0.13.1 with CPython 3.12.15 | Pin `requires-python = ">=3.12,<3.13"` to avoid 3.15 wheel gaps |
| Ollama | v0.40.22 (`qwen3:1.7b`, `llama3.2:3b`, `nomic-embed-text:latest`) | `qwen2.5-coder:7b-instruct-q4_K_M` & `qwen2.5-coder:3b` not yet pulled; `OLLAMA_*` env vars unset |
| Docker | CLI v29.10.1 installed; **daemon not running** | Start Docker Desktop before `--sandbox=docker` verification; default inner loop to `subprocess` |
| Node / npm | Node v24.22.0 / npm 11.19.1 | Enables single-file bundling of `@modelcontextprotocol/ext-apps` with zero CDN dependency |

## Decisions

### 1. Dual-Brain Zero-Cost Execution Architecture ($0.00 API Budget)
- **Autonomous Runtime Mode (100% Offline):** All runtime LLM calls target local Ollama (`127.0.0.1:11434`). Benchmark runs use `qwen2.5-coder:7b-instruct-q4_K_M`; dev/CI and low-RAM hosts configure `qwen2.5-coder:3b` (or pre-installed local models via `VERIEVOLVE_MODEL`). Zero cloud LLM SDKs or API keys exist in runtime dependencies.
- **Interactive Oracle Mode (Antigravity + Gemini via MCP):** Three stdio MCP servers (`verievolve-sandbox`, `verievolve-verifier`, `verievolve-archive`) expose live verification, archive inspection, an interactive MCP App dashboard, and candidate AST submission directly to Antigravity at $0 API cost.

### 2. Single-Model Inference Gatekeeper
To prevent RAM thrashing and OOM on 16 GB RAM:
- Document and assert runtime env configuration `OLLAMA_NUM_PARALLEL=1` and `OLLAMA_MAX_LOADED_MODELS=1`.
- Implement a shared `InferenceGatekeeper` enforcing `asyncio.Semaphore(1)` in-process plus an optional SQLite advisory lease lock when A2A agents run as separate OS processes.
- Bound `num_ctx` (4096) and `num_predict` (512 for AST diffs) per request.

### 3. Hybrid CPU Micro-Evolution + Sparse LLM Structural Diffs
Because CPU inference yields only ~3–6 tok/s on 7B models, pure LLM-in-the-loop generation cannot achieve statistical sample efficiency overnight. We pair:
- High-throughput deterministic CPU genetic operators (50–100 fast evaluations/cycle across 3 MAP-Elites islands with periodic elitist migration), and
- Sparse, high-leverage LLM AST-level structured diffs (never full-file rewrites) triggered on island plateaus or scheduled exploration steps, cutting token usage by 5x–10x.

### 4. Lightweight SQLite (WAL + FTS5) Persistence
Reject heavy vector/graph/SQL daemons (Milvus, Chroma, Postgres, Redis) and PyTorch/CUDA stacks.
- Single SQLite database in `WAL` mode (`synchronous=NORMAL`, `foreign_keys=ON`) stores MAP-Elites archives, full lineage DAG, A2A task state & checkpoints, and the Voyager Skill Library.
- BM25 ranking via SQLite `FTS5` replaces embedding databases for zero extra RAM/disk overhead and deterministic retrieval.
- OpenTelemetry spans + JSONL event sourcing enable exact offline replay and debugging.

### 5. Dual-Backend Sandboxed Execution
Every candidate passes `src/core/ast_patcher.py` static AST validation first, then executes in one of two isolated backends:
1. **`--sandbox=subprocess` (default for CPU evolution):** Spawned isolated worker process with hard wall-clock timeouts and RSS monitoring/Job Object memory enforcement (zero WSL2 container startup overhead per evaluation).
2. **`--sandbox=docker` (untrusted audit / final certification / security tests):** Single minimal `python:3.12-slim` image with `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--memory=256m`, `--memory-swap=256m`, `--cpus=1.0`, `--pids-limit=32`, non-root user, and read-only tmpfs constraints. Fail closed (`DOCKER_UNAVAILABLE`) if daemon is down.

### 6. Explicit Separation of Formal Proofs vs. Property-Based Fuzzing
- **Track A (Sorting Networks, $N \in \{6, 8, 9, 10\}$):** Complete mathematical proof via Z3 SMT refutation under Knuth's Zero-One Principle ($\forall x \in \{0,1\}^N$). `unsat` guarantees correctness over all $N!$ permutations.
- **Track B (Online Bin Packing / VM Placement):** Z3 SMT proves decidable algebraic/state-transition invariants (capacity conservation, non-negative slack, determinism, supported scoring fragment) while Hypothesis property-based fuzzing tests synthetic Weibull, bursty, bimodal, and adversarial traces. Unbounded/unsupported Python AST fragments report `UNKNOWN` / `UNSUPPORTED_FRAGMENT`, never `PROVEN`.

### 7. Disk Footprint Budget (< 10 GB Target)
| Component | Estimated Disk |
| :--- | :--- |
| `.venv` (Python 3.12 + core deps) | ~0.45 GB |
| `verievolve-sandbox:slim` Docker image | ~0.18–0.35 GB |
| `qwen2.5-coder:7b-instruct-q4_K_M` (to pull) | ~4.70 GB |
| Optional `qwen2.5-coder:3b` (dev/CI; or reuse `llama3.2:3b`) | ~1.90 GB (0 GB if reusing installed 3B) |
| SQLite DBs, JSONL traces, plots, MCP App bundle | ~0.10–0.25 GB |
| **Total (with 7B + slim Docker + dev reuse)** | **~5.5–7.5 GB** (< 10 GB cap) |

> **Operational Warning:** With 23.10 GB free on `C:`, pulling *both* 7B and 3B simultaneously leaves ~15.6 GB free (safe). Avoid pulling additional models without pruning unused ones.

## Consequences

### Positive
- Zero recurring API cost and full offline reproducibility.
- Sub-second evaluation throughput for Track A/B micro-mutations while preserving container-level hardening on demand.
- Deterministic SQLite checkpointing survives Windows restarts/sleeps during overnight ablation runs.

### Negative / Trade-offs
- Windows lacks `SIGALRM` and `resource.setrlimit`; subprocess memory/timeout enforcement must use `Process.terminate()`/`kill()`, `psutil` or Win32 Job Objects, and wall-clock watchdogs (to be documented in `ADR-0002`).
- At 5.75 GB free RAM, running `qwen2.5-coder:7b-instruct-q4_K_M` alongside Docker Desktop/WSL2 and browsers risks paging; benchmark runs should close WSL2/Docker (`--sandbox=subprocess`) during LLM generation phases and run `--sandbox=docker` certification separately.
- `a2a-sdk` and `mcp` APIs evolve rapidly across minor versions; Phase 0 pins dependencies after live `.venv` inspection, and code must match installed signatures.

## Alternatives Rejected
- **Pure LLM evolution without CPU micro-operators:** Too slow on i5-10210U CPU (~3–6 tok/s) to run statistically valid 3-seed ablations.
- **Docker-per-evaluation inside MAP-Elites inner loop:** Too slow on Windows WSL2 and inflates RAM consumption alongside Ollama.
- **Vector DB (Chroma/Milvus) for Voyager memory:** Violates RAM/disk discipline and introduces unnecessary moving parts vs. SQLite FTS5 BM25.
- **Cloud LLM fallback in runtime:** Violates the non-negotiable $0.00 offline budget constraint.
