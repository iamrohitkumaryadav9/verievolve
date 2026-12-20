---
description: VeriEvolve always-on engineering constitution enforcing strict typing, formal verification, local zero-cost execution, and hardware guardrails.
---

# VeriEvolve Engineering Constitution (`AGENTS.md`)

**Project:** VeriEvolve — Neuro-Symbolic Evolutionary Algorithm Discovery System (CSE594A: Agentic Reasoning)  
**Host Envelope:** Windows 11, Intel i5-10210U (4C/8T, CPU-only), 15.79 GB RAM (often <6 GB free), ~23.1 GB free SSD on `C:`, Docker Desktop (WSL2).

## 1. Zero-Compromise Integrity Rules
- **Zero stubs / zero mocks / zero sugarcoating:** No `TODO`, `FIXME`, `pass` placeholders, mocked verification outcomes, synthetic benchmark outputs, or hardcoded performance metrics.
- **Verify SDKs before coding:** Never guess imports, signatures, or constructor fields for `mcp`, `a2a-sdk`, `z3-solver`, `hypothesis`, or `opentelemetry`. Always inspect the installed `.venv` package version and source/signatures first.
- **Every architectural decision requires an ADR:** Record significant design, dependency, protocol, security, or resource trade-offs in `docs/adr/ADR-XXXX-<slug>.md` before or alongside implementation. Keep ADRs updated when decisions change.
- **No unverified claims:** Never report a candidate as "valid" or "optimal" unless proven by Z3 SMT (`unsat` on negated specification) or labeled strictly as empirical/bounded with exact parameters stated.

## 2. $0.00 API Budget & Dual-Brain Discipline
- **Strictly zero paid cloud APIs in runtime code:** Never import or call OpenAI, Anthropic, Google Gemini REST SDKs, or any remote paid inference endpoint inside `src/` or `benchmarks/`. Zero API keys in code or `.env`.
- **Autonomous Runtime Mode (100% Offline):** Local Ollama only (`http://127.0.0.1:11434`).
  - Benchmark model: `qwen2.5-coder:7b-instruct-q4_K_M` (configurable via `VERIEVOLVE_MODEL`).
  - Low-RAM/dev/CI fallback: `qwen2.5-coder:3b` (or already-installed local Ollama models such as `llama3.2:3b` / `qwen3:1.7b` when specified explicitly in config).
  - Enforce `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=1`, and the internal `asyncio.Semaphore(1)` Inference Gatekeeper across all agents. Never issue concurrent Ollama requests.
- **Interactive Oracle Mode:** Exposed solely via local stdio MCP servers (`mcp_config.json`) so Gemini inside Antigravity acts as an external Strategist Oracle without runtime API calls.

## 3. Hardware, RAM & SSD Guardrails
- **Python 3.12 via `uv` only:** Always target CPython 3.12 (`uv sync --python 3.12`). Do not install into system Python 3.15/3.14.
- **Total project disk footprint < 10 GB** (including `.venv`, SQLite DBs, logs, optional Docker image, and any newly pulled Ollama model). Current free disk on `C:` is ~23.1 GB; never pull redundant multi-GB models or heavy Docker images.
- **Forbidden heavy dependencies:** No PyTorch, TensorFlow, JAX, CUDA, Milvus, Chroma, Qdrant, FAISS, Postgres, Redis, or Playwright.
- **Persistence:** SQLite in `WAL` mode (`PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA foreign_keys=ON;`) with FTS5 (BM25) for the Voyager Skill Library.
- **Docker restraint:** Do not spin up containers in fast inner evolutionary loops. Use `--sandbox=subprocess` for CPU evolution and `--sandbox=docker` for untrusted audit/final verification and security tests.

## 4. Code Quality & Verification Gates
Every phase and PR-equivalent change MUST pass all of the following using `.venv`:
1. `uv run mypy --strict src benchmarks` — zero errors, no bare `# type: ignore` without error code and justification.
2. `uv run ruff check src tests benchmarks` and `uv run ruff format --check src tests benchmarks` — zero violations.
3. `uv run pytest` — 100% pass for phase tests (security suite must pass 100% on subprocess, and on docker whenever Docker Desktop daemon is active; never skip silently without reporting).
4. **Windows compatibility:** Use `pathlib.Path`, UTF-8 encoding everywhere (`encoding="utf-8"`), `multiprocessing` `spawn`-safe entrypoints (`if __name__ == "__main__":`), and avoid POSIX-only calls (`resource.setrlimit`, `os.fork`, `SIGALRM`).

## 5. Security & Sandboxing Invariants
- Candidate code is untrusted input. Pass every candidate through the AST Static Gatekeeper (`src/core/ast_patcher.py`) before execution in *either* backend.
- Never execute candidate code in the host coordinator/verifier/MCP server process directly via `exec()` or `eval()`.
- MCP servers communicating over `stdio` must never write logs, banners, or progress bars to `stdout`; all diagnostics go to `stderr` or structured JSONL files.

## 6. Domain Rule References
- MCP tooling, stdio framing & MCP App UI: `.antigravity/rules/mcp-standards.md`
- A2A agent cards, task state machines & checkpointing: `.antigravity/rules/a2a-standards.md`
- Z3 SMT encodings, Zero-One Principle & Hypothesis fuzzing: `.antigravity/rules/z3-formal-standards.md`
