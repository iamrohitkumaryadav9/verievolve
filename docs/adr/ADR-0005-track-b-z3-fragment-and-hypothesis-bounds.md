# ADR-0005: Z3 Formal Proof Fragments, `PbLe` Minimization, and Hypothesis Bounds

- **Status:** Accepted (Phase 1)
- **Date:** 2026-12-20
- **Decision Makers:** VeriEvolve Architecture Team (CSE594A: Agentic Reasoning)

## Context

VeriEvolve must maintain **mathematical honesty**: never label bounded testing or unsupported SMT fragments as "formally proven", and handle exact API behavior observed in `z3-solver==5.5.0.0` and `hypothesis==6.155.7`.

### Live Verification Findings (Phase 1)
1. **`z3-solver==5.5.0.0`:** Exports `PbLe`, `PbGe`, `PbEq`, `AtMost`, and `AtLeast` — it does **not** expose `z3.PbLt`.
2. **`hypothesis==6.155.7`:** Selected as the latest pure-Python `py3-none-any` wheel because `hypothesis>=6.156` ships `_native.cp312-win_amd64.pyd`, which is blocked by Windows Application Control.

## Decisions

### 1. Track A — Sorting Networks (`src/problems/sorting_networks.py`)
- Encode comparator networks over Boolean wires $w_0^{(0)}, \dots, w_{N-1}^{(0)}$ with compare-exchange semantics $w_i' = w_i \land w_j$ and $w_j' = w_i \lor w_j$, refuting $\bigvee_{k=0}^{N-2} (w_k \land \neg w_{k+1})$.
- By Knuth's Zero-One Principle, `unsat` formally proves correctness across all $N!$ permutations for $N \in \{6, 8, 9, 10\}$.
- **Counterexample minimization:** Use `z3.PbLe([(w, 1) for w in init_wires], current_weight - 1)` inside an iterative `push()`/`pop()` loop bounded by `max_min_iterations` (default `n_wires`). Over Boolean variables with unit integer weights, $\sum w_k \le c - 1 \iff \sum w_k < c$, yielding an exact minimal-Hamming-weight counterexample (flagged `minimized=False` if interrupted by `unknown`/timeout).
- **All-ascending classical baselines:** Batcher's Bitonic network uses the mirrored first merge pass (`(b+t, b+k-1-t)`) so every comparator satisfies $i < j$ strictly and remains mathematically valid when virtual padding wires $\ge N$ are dropped for $N \in \{6, 9, 10\}$; Batcher's Odd-Even Mergesort (filtered to $< N$) and Insertion networks are also constructed programmatically and verified live by Z3. External Knuth/Bundala–Závodný optimal `(size, depth)` tuples are tagged explicitly as literature reference bounds.

### 2. Track B — Online Bin Packing (`src/problems/bin_packing.py`)
We separate **candidate-level Z3 SMT proofs** from **empirical Hypothesis fuzzing**:
- **Z3 Symbolic Fragment (`Real`/`Int`):** Over the symbolic domain $0 < \text{item} \le \text{remaining} \le \text{capacity}$, $\text{step} \ge 0$, $\text{total\_bins} \ge 1$, translate the candidate `score_bin` AST directly into Z3 expressions (supporting `Assign`, `AnnAssign`, `AugAssign`, `If`/`elif`/`else` with path-condition tracking and fallthrough-aware env merging, `Return`, arithmetic `+ - * /`, constant integer powers in `[0, 4]`, comparisons, Boolean ops, ternary `IfExp`, `abs`, `min`, `max`, `float`).
  - Prove by refutation:
    1. `no_div_by_zero_line_*` — denominator `!= 0` on every reachable `/` branch (if `sat`, returns `DISPROVEN_SAT` with exact symbolic witness).
    2. `all_paths_return_finite` — every reachable path terminates in a finite `return` (no missing branch, no `nan`/`inf` literal).
    3. `admission_slack_conservation` — admitted item satisfies `remaining - item >= 0`, `used' <= capacity`, and `used' + remaining' == capacity`.
  - Any construct outside the decidable fragment (e.g., `For` loops, `//`/`%` value semantics, `math.log`/`exp`/`sqrt`, non-constant exponents) returns `UNSUPPORTED_FRAGMENT` (`is_formally_proven = False`, `error_code = "Z3_UNSUPPORTED_FRAGMENT"`), never a false `PROVEN_UNSAT`.
- **Hypothesis Property-Based Fuzzing:** Fixed-seed deterministic profiles (`@seed`, `derandomize=True`, `deadline=None`, `database=None`) generate adversarial float traces up to capacity and assert zero capacity overflow, exact multiset conservation (zero dropped/duplicated VMs), deterministic replay, and finite exception-free scoring. Reported strictly under `invariants_empirical_only`.

### 3. Live Classical Baselines
- `First-Fit`, `Best-Fit`, and offline `First-Fit Decreasing` are evaluated live on the exact same seeded Weibull, bursty, and bimodal workload traces (`np.random.default_rng(seed)`). No baseline metric or proof verdict is hardcoded.

## Consequences
- **Positive:** Every `PROVEN_UNSAT` label corresponds to a genuine full-domain Z3 refutation, including bug detection inside candidate scoring logic (`remaining == item` div-by-zero).
- **Negative / Trade-offs:** Candidates using transcendental math (`math.log`, `math.exp`) or loops will receive `UNSUPPORTED_FRAGMENT` from Z3 and rely on bounded Hypothesis fuzzing until nonlinear/loop invariants are added (out of Phase 1 scope).
