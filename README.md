# VeriEvolve

**Neuro-Symbolic Evolutionary Algorithm Discovery System** — unifying **A2A v1.0**, **MCP v2 + Interactive MCP App**, **Multi-Island MAP-Elites**, **Voyager FTS5 Memory**, and **Z3 SMT Formal Verification** inside a zero-API-cost (`$0.00`), defense-in-depth sandboxed architecture running on a CPU-only 16 GB Windows laptop.

> Built as a flagship **CSE594A: Agentic Reasoning** research system and production-grade distributed systems / AI engineering portfolio project.

---

## Verified Headline Results (Live 30-Run Ablation, `llama3.2:3b`, `$0.00` API Cost)

3 fixed seeds (`[42, 137, 2026]`) × 5 configurations (`B1–B5`) × 2 discovery tracks (`1,648.8s` total wall-clock, raw data in `benchmarks/raw_runs/ablations_results.jsonl`, aggregated in [results_summary.json](benchmarks/results_summary.json)):

### Track A — Sorting Networks (`sort_n6`, Insertion Seed `(15, 9)`, Literature Optimum `(12, 5)`)

| Config | Formal Validity (%) | Best Size | Best Depth | Wall-Clock (s) | Tokens (in+out) | A2A Tasks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** Single-Shot LLM | `8.3 ± 14.4%` | `15.00 ± 0.00` *(1/3 seeds)* | `9.00 ± 0.00` | `73.0 ± 24.5s` | `1880 ± 117` | `0` |
| **B2** Standard ReAct | `25.0 ± 25.0%` | `15.00 ± 0.00` | `9.00 ± 0.00` | `81.0 ± 13.5s` | `2008 ± 131` | `0` |
| **B3** Pure CPU MAP-Elites | `33.6 ± 2.9%` | `15.00 ± 0.00` | **`8.00 ± 0.00`** | **`4.5 ± 0.7s`** | **`0`** | `0` |
| **B4** No Z3 CE / No Voyager | `49.6 ± 3.1%` | `15.00 ± 0.00` | `9.00 ± 0.00` | `52.1 ± 26.6s` | `1301 ± 516` | `7.7 ± 2.3` |
| **B5** Full VeriEvolve | `33.5 ± 3.1%` | `15.00 ± 0.00` | **`8.00 ± 0.00`** | `100.8 ± 26.7s` | `2564 ± 1072` | `11.3 ± 3.8` |

### Track B — Online Bin Packing (`pack_cap100_n128`, 5-Seed Disjoint Held-Out `10042..10046`)

Live classical baselines on identical held-out suites: **First-Fit = `0.0646`**, **Best-Fit = `0.0611`**, **Offline FFD = `0.0404`**.

| Config | Formal Validity (%) | Held-Out Waste | Improvement vs FF (%) | Wall-Clock (s) | Tokens (in+out) | Voyager (Prim / PM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1** Single-Shot LLM | `75.0 ± 25.0%` | `0.0616 ± 0.0008` | `4.64 ± 1.31%` | `72.6 ± 18.2s` | `1515 ± 20` | `0 / 0` |
| **B2** Standard ReAct | `100.0 ± 0.0%` | `0.0611 ± 0.0000` | `5.40 ± 0.00%` | `93.2 ± 5.6s` | `2108 ± 52` | `0 / 0` |
| **B3** Pure CPU MAP-Elites | `98.8 ± 1.2%` | `0.0612 ± 0.0013` *(best `0.0599`)* | `5.36 ± 2.03%` | `23.1 ± 1.6s` | `0` | `3.7 / 0.7` |
| **B4** No Z3 CE / No Voyager | `98.8 ± 1.2%` | `0.0612 ± 0.0013` | `5.36 ± 2.03%` | `25.4 ± 1.9s` | `0` | `0 / 0` |
| **B5** Full VeriEvolve | `98.8 ± 1.2%` | `0.0612 ± 0.0013` *(best `0.0599`)* | `5.36 ± 2.03%` | `24.1 ± 1.5s` | `0` | `3.7 / 0.7` |

*(Honest note: on Track B over 6 generations, continuous MAP-Elites cells kept expanding every generation so `PlateauDetector` never fired in B4/B5, demonstrating exact determinism vs. B3. See [docs/paper_report.md](docs/paper_report.md) for full analysis and limitations.)*

---

## Architecture

```mermaid
flowchart TB
    subgraph Interactive["Interactive Oracle Brain ($0 API Cost)"]
        AG["Google Antigravity (Gemini Strategist Oracle)"]
        APP["MCP App Dashboard<br/>(ui://verievolve/archive.html)<br/>@modelcontextprotocol/ext-apps"]
        AG <-->|"mcp_config.json (stdio)"| APP
    end
    subgraph Mesh["Autonomous Offline A2A v1.0 Mesh (127.0.0.1:8100-8103)"]
        ORCH["orchestrator_a2a :8100"] --> LIB["librarian_a2a :8103"]
        ORCH --> MUT["mutator_a2a :8101"]
        ORCH --> CRIT["critic_a2a :8102"]
    end
    subgraph Gate["Single-Model Offline Gatekeeper"]
        GW["OllamaGateway<br/>Semaphore(1) + SQLite WAL Lease"] --> OLL["Local Ollama (127.0.0.1:11434)"]
    end
    subgraph MCP["Pooled MCP v2 Servers (stdio)"]
        SBX["sandbox_server<br/>AST Allowlist Gate"]
        VER["verifier_server<br/>Z3 5.5.0 + Hypothesis"]
        ARC["archive_app_server<br/>MAP-Elites + Oracle Submit"]
    end
    subgraph Isolation["Layer 2 Containment"]
        WIN["Win32 ctypes Job Object (256 MB, ActiveProcessLimit=1)"]
        DOC["Hardened Docker (python:3.12-slim, 169 MB, --network=none --read-only)"]
    end
    DB[("SQLite WAL + FTS5<br/>Archive, Voyager, Protobuf Tasks, Checkpoints")]
    MUT --> GW
    CRIT --> SBX & VER
    SBX --> WIN & DOC
    ORCH & LIB & ARC & GW --> DB
    AG <--> SBX & VER & ARC
```

Full diagram source: [docs/architecture.mmd](docs/architecture.mmd).

---

## Key Engineering Highlights

- **Protocol-Compliant A2A v1.0 (`a2a-sdk==1.4.1`):** 4 loopback services exposing `/.well-known/agent-card.json` over JSON-RPC with native Protobuf binary persistence (`SQLiteTaskStore`), generation-level deterministic RNG/plateau checkpointing (`CheckpointStore`), and dual deployment (4 independent processes or single-process multi-port `asyncio.gather`).
- **MCP v2 (`mcp==2.4.0`) + Self-Contained MCP App:** 3 clean `stdio` `MCPServer` processes plus a **525.6 KB zero-CDN** `@modelcontextprotocol/ext-apps` HTML/SVG dashboard featuring a 2D MAP-Elites heatmap, fitness convergence chart, parent-child lineage DAG, and live candidate/counterexample inspector.
- **Defense-in-Depth Execution Sandbox:** Zero `exec()`/`eval()` in host processes. Layer 1 enforces a strict AST node/import/builtin allowlist (no denylist reliance, blocks all `_` attributes and obfuscated `getattr`). Layer 2 isolates execution via stdlib **`ctypes.windll.kernel32` Job Objects** (`sys._base_executable -I`, 256 MB, `ActiveProcessLimit=1`) or hardened **`verievolve-sandbox:slim`** Docker (`--network=none --read-only --cap-drop=ALL --pids-limit=32 --user 65532:65532`).
- **Mathematical Honesty (Z3 SMT + Hypothesis):** Track A proves correctness across all $N!$ permutations via Knuth's Zero-One Principle with `z3.PbLe` minimal-Hamming-weight counterexamples. Track B translates candidate `score_bin` AST directly into Z3 `Real`/`Int` constraints (`no_div_by_zero`, `all_paths_return_finite`, `admission_slack_conservation`) paired with deterministic Hypothesis fuzzing.
- **Extreme Resource Discipline:** `0.446 GB` project + Docker image (`~2.45 GB` incl. `llama3.2:3b`), zero vector DBs (SQLite WAL + FTS5 BM25), zero paid cloud APIs, `asyncio.Semaphore(1)` + SQLite WAL `BEGIN IMMEDIATE` lease guaranteeing `max_ollama_concurrency == 1`.

---

## Quickstart & Reproducibility (Windows / Python 3.12 via `uv`)

```powershell
# 1. Verify types, lint, formatting, and full test suite (use python -m under Win App Control)
.\.venv\Scripts\python.exe -m mypy --strict src benchmarks
.\.venv\Scripts\python.exe -m ruff check src tests benchmarks
.\.venv\Scripts\python.exe -m ruff format --check src tests benchmarks
.\.venv\Scripts\python.exe -m pytest -v

# 2. Run autonomous evolution (local Ollama required)
.\.venv\Scripts\python.exe -m src.cli run `
  --track sorting_networks --instance sort_n6 --run-id demo_sort `
  --generations 6 --seed 42 --seed-mode insertion_only `
  --model llama3.2:3b --db-path runs/phase5_demo.db --certify-docker

# 3. Resume an interrupted run from SQLite checkpoint
.\.venv\Scripts\python.exe -m src.cli resume --run-id demo_sort --extra-generations 2

# 4. Certify top-K elites inside hardened Docker & inspect archive
.\.venv\Scripts\python.exe -m src.cli certify --run-id demo_sort --top-k 3
.\.venv\Scripts\python.exe -m src.cli inspect --run-id demo_sort

# 5. Re-run 30-run ablation suite & regenerate plots + technical report
.\.venv\Scripts\python.exe -m benchmarks.run_ablations --model llama3.2:3b --resume
.\.venv\Scripts\python.exe -m benchmarks.plot_results --write-report
```

### Connecting to Antigravity (Interactive Strategist Oracle Mode)
Copy or merge the `mcpServers` block from [mcp_config.json](mcp_config.json) into `~/.gemini/config/mcp_config.json`, replace `<WORKSPACE_ROOT>` with your absolute clone path (use forward slashes on Windows, e.g., `C:/path/to/verievolve`, and `.venv/bin/python` on macOS/Linux), then refresh MCP Servers in Antigravity to expose `verievolve-sandbox`, `verievolve-verifier`, and the `VeriEvolve Archive` MCP App dashboard.

---

## Documentation & Architecture Decision Records

- **Research Report:** [docs/paper_report.md](docs/paper_report.md)
- **Publication Figures:** [fig1_formal_validity.svg](docs/figures/fig1_formal_validity.svg) · [fig2_optimality_generalization.svg](docs/figures/fig2_optimality_generalization.svg) · [fig3_efficiency_tokens.svg](docs/figures/fig3_efficiency_tokens.svg)
- **ADRs:**
  - [ADR-0001: Architecture & Resource Bounds](docs/adr/ADR-0001-architecture-and-resource-bounds.md)
  - [ADR-0002: Strict AST Allowlist & Windows Job Object Sandbox](docs/adr/ADR-0002-windows-sandbox-isolation-and-ast-policy.md)
  - [ADR-0003: MCP v2 & `@modelcontextprotocol/ext-apps` Dashboard](docs/adr/ADR-0003-mcp-v2-and-ext-apps-dashboard.md)
  - [ADR-0004: A2A v1.4 Protobuf, SQLite WAL Lease & Checkpointing](docs/adr/ADR-0004-a2a-v1-protobuf-and-sqlite-checkpointing.md)
  - [ADR-0005: Z3 Formal Fragments, `PbLe` Minimization & Hypothesis Bounds](docs/adr/ADR-0005-track-b-z3-fragment-and-hypothesis-bounds.md)
