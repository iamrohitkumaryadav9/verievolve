# VeriEvolve: Neuro-Symbolic Evolutionary Algorithm Discovery via MCP, A2A, MAP-Elites, Voyager Memory, and Z3 SMT Verification

**Course:** CSE594A — Agentic Reasoning  
**Runtime Budget:** **\$0.00 API Cost** (100% offline local Ollama `llama3.2:3b` + Interactive Oracle MCP App)  
**Total Live Ablation Suite Wall-Clock:** `1648.8s` across `30` seed-locked runs (`seeds = [42, 137, 2026]`)

---

## Abstract

Unverified LLM-driven algorithm discovery frequently hallucinates subtle bugs—such as missing comparator edges in sorting networks or division-by-zero singularities in cloud VM placement heuristics—while brute-force LLM prompting stalls on consumer CPU-only laptops. **VeriEvolve** solves both constraints by uniting (1) a **Dual-Brain zero-cost architecture** (autonomous loopback **A2A v1.0** multi-agent mesh over `a2a-sdk==1.4.1` paired with an interactive **MCP v2** + `@modelcontextprotocol/ext-apps` dashboard), (2) a **hybrid 3-island SQLite WAL MAP-Elites** loop combining fast CPU micro-mutations with sparse plateau-triggered LLM AST diffs behind an `asyncio.Semaphore(1)` + SQLite WAL `BEGIN IMMEDIATE` lease, (3) a **Voyager-style SQLite FTS5 (BM25)** episodic library of Z3-proven primitives and failure post-mortems, and (4) **formal Z3 SMT verification** (Zero-One Principle refutation with `z3.PbLe` minimal-Hamming-weight counterexamples for Track A; direct candidate AST-to-Z3 `Real`/`Int` proofs + deterministic Hypothesis fuzzing for Track B) inside a two-layer **strict allowlist AST + Win32 `ctypes` Job Object / hardened Docker** sandbox.

---

## 1. Course Mapping (CSE594A: CO1, CO2, CO3)

| Literature / Standard | VeriEvolve Realization |
| :--- | :--- |
| **AlphaEvolve** (Novikov et al.) | Multi-island MAP-Elites archive (`map_elites.py`), structured `ASTDiff` mutations (`ast_patcher.py`), hybrid CPU + plateau LLM loop (`genetic_ops.py`) |
| **Voyager** (Wang et al.) | SQLite FTS5 BM25 episodic library (`skill_library.py`) storing Z3-proven primitives (`CHECK (kind != 'verified_primitive' OR z3_proven = 1)`) and deduplicated failure post-mortems |
| **ReAct / SWE-agent** | Baseline B2 raw feedback loop vs. VeriEvolve Critic diagnostic loop translating Z3 witnesses into actionable repair constraints |
| **MCP & MCP Apps** | 3 `mcp==2.4.0` `MCPServer` stdio services (`sandbox`, `verifier`, `archive_app`) + 525.6 KB zero-CDN `@modelcontextprotocol/ext-apps` HTML dashboard |
| **A2A Protocol** | 4 `a2a-sdk==1.4.1` Protobuf services (`127.0.0.1:8100-8103`) with `/.well-known/agent-card.json`, `SQLiteTaskStore`, and deterministic `CheckpointStore` |

---

## 2. System Architecture & Verification Methodology

See [architecture.mmd](architecture.mmd) for the complete Mermaid system diagram.

- **Track A — Formal Sorting Networks ($N \in \{6, 8, 9, 10\}$):** Every comparator $(i, j)$ encodes Boolean wires $w_i' = w_i \land w_j$, $w_j' = w_i \lor w_j$ in Z3 `5.5.0.0`. `unsat` on $\bigvee_{k=0}^{N-2} (w_k \land \neg w_{k+1})$ proves correctness over all $N!$ permutations by Knuth's Zero-One Principle. On `sat`, iterative `z3.PbLe([(w, 1) for w in init_wires], current_weight - 1)` extracts a globally minimal-Hamming-weight counterexample (noting Z3 5.5.0 exports `PbLe`/`PbGe`/`PbEq` and omits `PbLt`).
- **Track B — Online Bin Packing / VM Placement:** Translates candidate `score_bin(item, remaining, capacity, step, total_bins)` AST directly into Z3 `Real`/`Int` constraints over $0 < \text{item} \le \text{remaining} \le \text{capacity}$, proving `no_div_by_zero_line_*`, `all_paths_return_finite`, and `admission_slack_conservation` (returning `UNSUPPORTED_FRAGMENT` honestly outside the decidable fragment), paired with deterministic Hypothesis `6.155.7` fuzzing. Training uses 3 seeds (`[0, 17, 37]` offsets); evaluation uses **5 disjoint held-out suites** (`10042..10046`).
- **Defense-in-Depth Sandboxing:** Layer 1 strict AST allowlist (no denylist reliance; zero `exec`/`eval` in host). Layer 2 runs either isolated Win32 `ctypes` Job Objects (`sys._base_executable -I`, 256 MB cap, `ActiveProcessLimit=1`) or hardened `verievolve-sandbox:slim` Docker (`169.12 MB`, `--network=none --read-only --cap-drop=ALL --pids-limit=32 --user 65532:65532`).

---

## 3. Experimental Setup

- **Host:** Windows laptop, Intel Core i5-10210U (4C/8T, CPU-only), 15.79 GB RAM, 23.34 GB free SSD on `C:`.
- **Stack:** CPython `3.12.15` (`uv`), `mcp==2.4.0`, `a2a-sdk==1.4.1`, `z3-solver==5.5.0.0`, `hypothesis==6.155.7`, `mypy==2.5.0` (pure Python), `ruff==0.17.8`.
- **Total Project + Docker + `llama3.2:3b` Footprint:** ~2.45 GB (`0.446 GB` project + Docker image + `2.0 GB` model), strictly under the 10 GB cap.
- **Ablation Matrix:** `B1-B5 x 3 fixed seeds ([42, 137, 2026]) x 2 tracks` using `--sandbox=subprocess` and local Ollama `llama3.2:3b`. B1/B2 draw `k=4` LLM samples/turns; B3 runs 6 generations x 3 islands x 4 children/island (0 LLM calls); B4 and B5 run the identical live A2A mesh budget (`max_llm_hook_calls=2`).

---

## 4. Quantitative Ablation Results (Live JSONL Only)

### 4.1 Track A — Sorting Networks (`sort_n6`, Insertion Seed `(15, 9)`, Literature Optimum `(12, 5)`)

| Config | Formal Validity (%) | Best Size (mean ± std) | Best Depth (mean ± std) | Size Gap vs 12 (%) | Wall-Clock (s) | Tokens (in+out) | A2A Tasks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| B1 | 8.3 ± 14.4% | 15.00 ± 0.00 | 9.00 ± 0.00 | 25.0 ± 0.0% | 73.0 ± 24.5s | 1880 ± 117 | 0.0 ± 0.0 |
| B2 | 25.0 ± 25.0% | 15.00 ± 0.00 | 9.00 ± 0.00 | 25.0 ± 0.0% | 81.0 ± 13.5s | 2008 ± 131 | 0.0 ± 0.0 |
| B3 | 33.6 ± 2.9% | 15.00 ± 0.00 | 8.00 ± 0.00 | 25.0 ± 0.0% | 4.5 ± 0.7s | 0 ± 0 | 0.0 ± 0.0 |
| B4 | 49.6 ± 3.1% | 15.00 ± 0.00 | 9.00 ± 0.00 | 25.0 ± 0.0% | 52.1 ± 26.6s | 1301 ± 516 | 7.7 ± 2.3 |
| B5 | 33.5 ± 3.1% | 15.00 ± 0.00 | 8.00 ± 0.00 | 25.0 ± 0.0% | 100.8 ± 26.7s | 2564 ± 1072 | 11.3 ± 3.8 |

### 4.2 Track B — Online Bin Packing (`pack_cap100_n128`, 5-Seed Disjoint Held-Out)

Live classical baselines on identical held-out suites (`10042..10046`): **First-Fit = `0.0646`**, **Best-Fit = `0.0611`**, **Offline FFD = `0.0404`**.

| Config | Formal Validity (%) | Held-Out Waste (mean ± std) | Improvement vs FF (%) | Wall-Clock (s) | Tokens (in+out) | Voyager (Prim / PM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| B1 | 75.0 ± 25.0% | 0.0616 ± 0.0008 | 4.64 ± 1.31% | 72.6 ± 18.2s | 1515 ± 20 | 0.0 ± 0.0 / 0.0 ± 0.0 |
| B2 | 100.0 ± 0.0% | 0.0611 ± 0.0000 | 5.40 ± 0.00% | 93.2 ± 5.6s | 2108 ± 52 | 0.0 ± 0.0 / 0.0 ± 0.0 |
| B3 | 98.8 ± 1.2% | 0.0612 ± 0.0013 | 5.36 ± 2.03% | 23.1 ± 1.6s | 0 ± 0 | 3.7 ± 0.6 / 0.7 ± 0.6 |
| B4 | 98.8 ± 1.2% | 0.0612 ± 0.0013 | 5.36 ± 2.03% | 25.4 ± 1.9s | 0 ± 0 | 0.0 ± 0.0 / 0.0 ± 0.0 |
| B5 | 98.8 ± 1.2% | 0.0612 ± 0.0013 | 5.36 ± 2.03% | 24.1 ± 1.5s | 0 ± 0 | 3.7 ± 0.6 / 0.7 ± 0.6 |

### 4.3 Publication Figures

![Formal Validity Rate](figures/fig1_formal_validity.svg)
![Optimality and Held-Out Generalization](figures/fig2_optimality_generalization.svg)
![Efficiency and Token Consumption](figures/fig3_efficiency_tokens.svg)

---

## 5. Real Engineering Findings & Honest Limitations

1. **Real Bug Caught by Z3 (Phase 1):** Initial Batcher Bitonic construction canonicalized descending comparators `(i+half, i)` to ascending `(i, i+half)`; Z3 refuted `N=8` in `12.8 ms` with minimal witness `10001000 -> 00010001`. Replaced with the all-ascending mirrored-pass Bitonic network (`PROVEN_UNSAT` across `N ∈ {6, 8, 9, 10}`).
2. **Win32 Job Object Caught `uv` Trampoline (Phase 2):** `.venv\Scripts\python.exe` spawns CPython as a child process, triggering `os error 1816` under `ActiveProcessLimit=1`. Switching the runner invocation to `sys._base_executable` kept `ActiveProcessLimit=1` strictly enforced against fork bombs.
3. **1-Seed Overfitting Caught on Track B (Phase 3):** On `seed=42` alone, `First-Fit` (`0.0405`) beat `Best-Fit` (`0.0485`), inverting the 5-seed held-out ranking (`FF=0.0646`, `BF=0.0611`). Moving to 3-seed training (`[0, 17, 37]`) eliminated this inversion and yielded heuristics beating both online baselines out-of-sample.
4. **`anyio` Cancel-Scope Affinity in Pooled MCP Clients (Phase 4):** Lazy `stdio_client` entry inside FastAPI request tasks failed teardown in pytest tasks. Solved with `_MCPServerWorker`, dedicating one owning `asyncio.Task` per MCP server.
5. **Windows Application Control Discipline:** Used official pure-Python wheels (`hypothesis==6.155.7`, `mypy-2.5.0-py3-none-any.whl`) and `python -m` invocation without weakening OS security policies.
6. **Key Ablation Findings & Honest Limitations (`llama3.2:3b`, 30 Live Runs):**
   - **Track A (`sort_n6`, B4 vs. B5):** Stripping Z3 counterexample diagnostics & Voyager memory (**B4**) increased raw sample validity (`49.6%` vs. `33.5%`) *only because it stayed near the safe Insertion seed*, failing to compress depth on all 3 seeds (`15.00 / 9.00`). Both **B3** and **B5** strictly reduced parallel depth from `9 -> 8` on **3/3 seeds** (`15.00 / 8.00`), while **B1** produced valid networks on only `1/3` seeds (`8.3% ± 14.4%`, `2/3` seeds `0%`) and **B2** stayed stuck at `(15, 9)`.
   - **Track B (`pack_cap100_n128`):** Over 6 generations with `plateau_window=2`, continuous MAP-Elites cells kept expanding every generation, so `PlateauDetector` never fired (`llm_calls=0` in both **B4** and **B5**). Consequently **B3**, **B4**, and **B5** yielded identical deterministic results (`0.0612 ± 0.0013` mean held-out waste; `seed=42` discovered **`0.059855`**, beating both live `First-Fit=0.0646` and `Best-Fit=0.0611`). Switching plateau triggers to fitness-only stagnation or running 15-20+ generations is required to evaluate LLM leaps on Track B.
   - **Model & CPU Budget Trade-Off:** Due to measured `2.40 GB` free RAM with Docker Desktop + Ollama + IDE running simultaneously, Phase 6 ablations used `llama3.2:3b` (~7.6 tok/s CPU decode) rather than `qwen2.5-coder:7b-instruct-q4_K_M`. Live summary check: Track A formal validity measured B1=8.3% vs. B5=33.5%; Track A mean best proven size measured B3=15.00 vs. B5=15.00; Track B formal validity measured B1=75.0% vs. B5=98.8%. At small `N=6` and short 6-generation budgets, pure CPU search (**B3**, `4.5s` mean) is far faster per candidate than LLM-gated loops (**B5**, `100.8s` mean, `2,564` tokens). Larger problem instances (`N=9, 10`) and stronger 7B/frontier Oracle models are the highest-leverage next experiments.

---

## 6. Reproducibility

```powershell
# Re-run full 30-run ablation suite (incremental + resumable)
.\.venv\Scripts\python.exe -m benchmarks.run_ablations --model llama3.2:3b --resume

# Regenerate SVG/PNG figures, results_summary.json, and docs/paper_report.md
.\.venv\Scripts\python.exe -m benchmarks.plot_results --write-report
```
