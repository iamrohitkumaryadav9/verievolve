# ADR-0002: Strict Allowlist AST Static Gatekeeper and Windows Sandbox Isolation Policy

- **Status:** Accepted (Phase 1)
- **Date:** 2026-12-20
- **Decision Makers:** VeriEvolve Architecture Team (CSE594A: Agentic Reasoning)

## Context

Candidate algorithms proposed by local LLMs (or external MCP callers) are untrusted code. Relying on a denylist of dangerous tokens (`os`, `eval`, `exec`, `__subclasses__`) fails against obfuscation (`getattr(__builtins__, "op"+"en")`, dynamic attribute lookups, f-strings, decorators, lambdas, comprehensions leaking globals, or exponentiation bombs like `9**9**9`).

Additionally, the host runs **Windows** with a workspace path containing spaces (`Agentic Reasoning Project\verievolve`), lacks POSIX primitives (`resource.setrlimit`, `os.fork`, `SIGALRM`, `fcntl`), and has Windows Application Control enforcing DLL policies (observed blocking `hypothesis>=6.156` `_native.cp312-win_amd64.pyd`).

## Decisions

### 1. Strict Allowlist AST Gatekeeper (`src/core/ast_patcher.py`)
- Reject every AST node type not explicitly listed in `SAFE_NODE_TYPES` (blocking `ClassDef`, `AsyncFunctionDef`, `Lambda`, `While`, `Try`, `With`, `Raise`, `Global`, `Nonlocal`, `NamedExpr`, `JoinedStr`, `FormattedValue`, `Starred`, `Await`, `Yield`, `Match`, and `Delete`).
- Permit imports **exclusively** for bare `import math` and unaliased `from math import <SAFE_MATH_ATTRS>` (zero relative imports, zero wildcard imports).
- Permit direct calls **exclusively** to the 13 pure builtins (`abs`, `min`, `max`, `sum`, `len`, `range`, `enumerate`, `zip`, `int`, `float`, `bool`, `sorted`, `round`) and unaliased imported `math` functions; explicitly double-guard `FORBIDDEN_CALLS` (`getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `dir`, `type`, `breakpoint`, `eval`, `exec`, `open`, `__import__`, `compile`, `input`, `object`, `super`, `classmethod`, `staticmethod`, `property`, `memoryview`).
- Reject **every** `ast.Attribute` whose `.attr.startswith("_")`, every dunder `ast.Name`, and every attribute read/call not targeting `math.<SAFE_MATH_ATTRS>`.
- Reject power operators (`**`, `**=`) whose exponent is not a numeric constant in `[-16, 16]` and reject chained power operators to block trivial CPU/RAM DoS.
- Enforce structural limits: `MAX_SOURCE_BYTES = 32_768`, `MAX_AST_NODES = 1_500`, `MAX_AST_DEPTH = 32`.
- After every structured `ASTPatchOp` batch (`replace_node`, `insert_after`, `delete_node`, `replace_snippet`), re-parse and re-run `validate_ast()` across the **entire patched module**.

### 2. Zero `exec()` / `eval()` in Host Processes
- Track A parses `(n_wires, comparators)` exclusively via `ast.literal_eval` after AST validation.
- Track B evaluates `score_bin` via a pure bounded AST tree-walking interpreter (`MAX_EVAL_STEPS = 256`) inside `src/problems/bin_packing.py` — zero `exec()` or `eval()` in the coordinator, verifier, or MCP server.
- Phase 2's `sandbox_server.py` adds two defense-in-depth Layer 2 isolation backends:
  1. **Subprocess (`--sandbox=subprocess`, default):** Spawns `[sys.executable, "-I", sandbox_runner.py]` with `shell=False` and minimal scrubbed env. On Windows, enforces limits directly via **stdlib `ctypes.windll.kernel32` Job Objects** (avoiding `pywin32` `.pyd` binaries under App Control): `CreateJobObjectW` + `SetInformationJobObject` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_ACTIVE_PROCESS`, `ActiveProcessLimit=1`), assigned via `OpenProcess`/`AssignProcessToJobObject` *before* writing JSON to `stdin` (zero race window), `QueryInformationJobObject` peak memory reporting, `TerminateJobObject` on wall-clock timeout, and RAII `CloseHandle`.
  2. **Hardened Docker (`--sandbox=docker`):** Uses `verievolve-sandbox:slim` (`python:3.12-slim`, non-root `65532:65532`, read-only `/app/runner.py` mode `0444`, zero host mounts) invoked with `list[str]` and `--rm -i --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges --memory=256m --memory-swap=256m --cpus=1.0 --pids-limit=32 --tmpfs /tmp:rw,noexec,nosuid,size=16m --user 65532:65532`. Kills timed-out containers by unique `--name` and fails closed with `DOCKER_UNAVAILABLE` if daemon or image is missing.

### 3. Windows-Native Process & Path Safety
- Never invoke `shell=True`; always pass `list[str]` arguments to subprocess/Docker APIs so paths containing spaces work reliably.
- Use `multiprocessing.get_context("spawn")`, UTF-8 encoding everywhere, and SQLite WAL atomic leases (`BEGIN IMMEDIATE`) rather than POSIX `fcntl` for cross-process locks in Phase 4.
- Pin `hypothesis>=6.100.0,<6.156.0` (resolves `6.155.7`, latest pure-Python `py3-none-any` wheel) and install `mypy-2.5.0-py3-none-any.whl` (`compiled: no`) instead of weakening or bypassing Windows Application Control. Invoke `.\.venv\Scripts\python.exe -m mypy` and `.\.venv\Scripts\python.exe -m pytest` because `.venv/Scripts/{mypy,pytest}.exe` wrapper executables trigger OS error 4551 under host Application Control.

## Consequences
- **Positive:** Eliminates denylist bypass classes by construction; deterministic zero-`exec` evaluation makes Hypothesis fuzzing fast and safe; Windows Application Control remains completely untouched.
- **Negative / Trade-offs:** Legitimate Python idioms such as `dict` literals, helper classes, f-strings, and `while` loops are rejected in candidate heuristics. This is acceptable because pure scoring heuristics and sorting-network IRs do not require them.
