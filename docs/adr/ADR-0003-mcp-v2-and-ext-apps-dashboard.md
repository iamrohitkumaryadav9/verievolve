# ADR-0003: MCP v2 (`MCPServer`) Tooling, Clean Stdio Framing, and `@modelcontextprotocol/ext-apps` Dashboard

- **Status:** Accepted (Phase 2)
- **Date:** 2026-12-20
- **Decision Makers:** VeriEvolve Architecture Team (CSE594A: Agentic Reasoning)

## Context

`mcp==2.4.0` introduced breaking API changes over v1.x:
- `mcp.server.fastmcp` was removed and replaced by `from mcp.server.mcpserver import MCPServer`.
- `CallToolResult` uses snake_case fields (`structured_content`, `is_error`), `TextResourceContents` uses `mime_type`, and `ClientSession.read_resource(uri: str)` accepts a plain string URI.

Additionally, Antigravity renders MCP Apps inside an isolated iframe with default CSP `default-src 'none'`, requiring a single self-contained HTML document under 10 MiB (we target `< 1 MiB`) communicating via `@modelcontextprotocol/ext-apps` over `postMessage` — never a hand-rolled bridge and never external CDNs.

## Decisions

### 1. Three Dedicated `stdio` `MCPServer` Processes
1. **`verievolve-sandbox` (`src/mcp_servers/sandbox_server.py`):**
   - Exposes `check_ast_safety`, `execute_candidate`, and `get_sandbox_health`.
   - `execute_candidate` unconditionally runs Layer 1 (`validate_ast`) with **zero bypass flags** before spawning any subprocess or Docker container.
   - Track B workloads are generated in the host and passed via JSON `stdin` so the isolated runner (`sandbox_runner.py`) remains 100% stdlib-only and `verievolve-sandbox:slim` stays minimal (~169 MB, pure `python:3.12-slim`).
2. **`verievolve-verifier` (`src/mcp_servers/verifier_server.py`):**
   - Exposes `verify_sorting_network`, `verify_bin_packing_heuristic`, and `explain_counterexample`.
   - Returns typed Pydantic v2 `VerificationResult` / `CounterexampleExplanation` JSON — zero raw Python tracebacks.
3. **`verievolve-archive` (`src/mcp_servers/archive_app_server.py`):**
   - Serves `ui://verievolve/archive.html` (`mime_type="text/html;profile=mcp-app"`, empty `csp` origin lists).
   - Entrypoint tool `open_archive_dashboard` declares optional parameters (`{}` launch compatible) and Antigravity `aux_pane` + `global` entrypoints.
   - App-only tools (`visibility: ["app"]`) paginate large archive data (`app_fetch_elites_grid`, `app_fetch_candidate_detail`) keeping trajectory payloads well below 1 MiB.
   - `submit_oracle_candidate` enforces `apply_ast_diff` + full-module AST gate + live Z3 (+ Hypothesis for Track B) verification, re-parses Track A `ir_payload` from the patched source, and promotes into `map_elites_cells` **only** when `is_formally_proven=True`.

### 2. Zero-Stdout Framing Hygiene
- All three servers launch directly via `.venv/Scripts/python.exe -m ...` (avoiding `uv` stdout banners and `.exe` wrapper Application Control blocks), set `PYTHONUNBUFFERED=1` and `PYTHONIOENCODING=utf-8`, pass `log_level="ERROR"` to `MCPServer`, and export OTel spans exclusively to JSONL files (`mirror_stderr=False`).

### 3. Single-File MCP App Build (`ui/archive_app/`)
- Bundle `@modelcontextprotocol/ext-apps` + TypeScript UI using **`esbuild`** into `ui/archive_app/dist/archive.html` with inlined CSS and JavaScript, zero external CDN links, host theme CSS variables (`applyDocumentTheme`, `applyHostStyleVariables`) with fallbacks, and eager handler registration before `app.connect()`.
- UI renders: (a) 2D MAP-Elites heatmap grid, (b) SVG fitness convergence chart, (c) parent-child lineage DAG inspector, and (d) candidate detail & Z3 counterexample panel backed by app-only MCP tools.

## Consequences
- **Positive:** Full compatibility with `mcp==2.4.0` and Antigravity MCP Apps; tiny Docker image (~169 MB) with zero third-party CVEs inside the container; zero stdout corruption over `stdio`.
- **Negative / Trade-offs:** Requires running `node build.mjs` inside `ui/archive_app/` after frontend edits; `dist/archive.html` is committed or built ahead of opening the dashboard (we keep `dist/archive.html` out of `.gitignore` exceptions carefully — or build explicitly during CI/setup).
