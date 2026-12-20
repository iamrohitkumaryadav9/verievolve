---
description: Standards for VeriEvolve MCP servers (stdio transport, structured JSON tool outputs, AST gatekeeper, dual-backend sandbox, and MCP App HTML/UI isolation).
trigger: glob
globs:
  - "src/mcp_servers/**/*.py"
  - "mcp_config.json"
  - "ui/**/*"
---

# MCP Server & MCP App Standards

1. **SDK Verification First:**
   - Use only APIs verified against the installed `mcp` package version in `.venv`.
   - Do not mix legacy low-level APIs with `FastMCP` (or `MCPServer`, whichever the installed SDK exports) unless explicitly documented.

2. **Clean `stdio` Transport:**
   - `stdout` is strictly reserved for MCP JSON-RPC frames.
   - Configure Python logging and OpenTelemetry exporters to write exclusively to `stderr` or JSONL files (never `ConsoleSpanExporter` targeting `stdout`).
   - Always launch with `PYTHONUNBUFFERED=1` and `PYTHONIOENCODING=utf-8`.

3. **Structured Typed Tool Contracts:**
   - Every tool must accept typed Pydantic/primitive arguments and return structured JSON matching Pydantic v2 schemas (`VerificationResult`, `Counterexample`, `SandboxExecutionResult`, `ArchiveSummary`).
   - Never leak raw Python tracebacks or unhandled exceptions across tool boundaries; return typed error envelopes with error codes (`AST_REJECTED`, `TIMEOUT`, `MEMORY_LIMIT`, `Z3_UNKNOWN`, `DOCKER_UNAVAILABLE`, `INTERNAL_ERROR`).
   - Include explicit input validation (bounds on `N`, timeout caps, payload byte caps) so an interactive or autonomous caller cannot exhaust host RAM/CPU.

4. **Dual-Backend Sandbox Security (`sandbox_server.py`):**
   - Run `src/core/ast_patcher.py` static AST validation *before* spawning any worker or container.
   - Default `--sandbox=subprocess` uses a spawned isolated worker with hard wall-clock timeout and cross-platform memory cap (Windows Job Object / psutil RSS monitor fallback, documented via ADR).
   - `--sandbox=docker` executes inside the single minimal `python:3.12-slim` image with: `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, `--memory=256m`, `--memory-swap=256m`, `--cpus=1.0`, `--pids-limit=32`, `--tmpfs /tmp:rw,noexec,nosuid,size=16m`, and non-root `--user`.
   - Never mount the host repository or SQLite archive writable inside the execution container.
   - If `--sandbox=docker` is requested and the daemon is unreachable, fail closed with `DOCKER_UNAVAILABLE` — never silently downgrade to subprocess!

5. **MCP App (`archive_app_server.py`):**
   - Serve the dashboard as a `ui://` resource with MIME type `text/html;profile=mcp-app`, strictly under 10 MiB.
   - Bundle `@modelcontextprotocol/ext-apps` into a single self-contained HTML document (zero external CDN scripts/styles, default CSP `default-src 'none'`).
   - Use `_meta: {"ui": {"resourceUri": "ui://verievolve/archive.html"}}` and Antigravity `com.google.antigravity/ui.entrypoints` (`aux_pane`, `global`).
   - Mark UI-callback mutation/query tools with `visibility: ["app"]` when not meant for direct model invocation, and make entrypoint tool parameters optional (called with `{}`).
   - Keep `CallToolResult.structuredContent` well under 1 MiB; paginate large archive payloads via app-only tools.
   - Register `ontoolinput`, `ontoolresult`, and `onhostcontextchanged` handlers before `app.connect()`, and apply host theme CSS variables with fallbacks.
