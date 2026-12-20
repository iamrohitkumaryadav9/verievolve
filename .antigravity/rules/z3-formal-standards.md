---
description: Mathematical soundness standards for Z3 SMT formal proofs, Zero-One Principle sorting-network encodings, and Z3 + Hypothesis bin-packing verification.
trigger: glob
globs:
  - "src/problems/**/*.py"
  - "src/mcp_servers/verifier_server.py"
  - "tests/test_verifier*.py"
  - "tests/test_sorting*.py"
  - "tests/test_bin_packing*.py"
---

# Z3 Formal Verification & Property-Testing Standards

1. **Refutation-Based Proof Semantics:**
   - Always assert the *negation* of the correctness specification:
     - `unsat` => **FORMALLY PROVEN** (`status = PROVEN_UNSAT`) for the stated mathematical domain.
     - `sat` => **DISPROVEN** (`status = DISPROVEN_SAT`); extract a concrete `model` and minimize the counterexample deterministically.
     - `unknown` (timeout, resource limit, undecidable fragment) => **UNVERIFIED** (`status = UNKNOWN`); never treat `unknown` as valid!

2. **Track A — Sorting Networks (`sorting_networks.py`):**
   - Encode every comparator `(i, j)` with `0 <= i < j < N` over Boolean wire variables using exact compare-exchange semantics: `w_i' = And(w_i, w_j)`, `w_j' = Or(w_i, w_j)`.
   - By Knuth's **Zero-One Principle**, prove `unsat` on `Or(out[k] > out[k+1] for k in range(N - 1))` (equivalently `Or(And(out[k], Not(out[k+1])) for k in range(N - 1))`).
   - Note: For `N in {6, 8, 9, 10}`, also compute parallel depth strictly via greedy dependency-layer scheduling (ASAP layering) and reject invalid wire indices, self-loops (`i == j`), or non-canonical duplicates only where appropriate (normalize `i < j`).
   - On `sat`: extract the failing binary vector `x in {0, 1}^N`, deterministically minimize it (fewest 1s, then lexicographically smallest; optionally check Hamming-adjacent reductions), and emit the full layer-by-layer wire trace identifying the exact first layer where the surviving inversion becomes unrecoverable or the final misrouted index pair.
   - Always set explicit Z3 solver timeout (`timeout` param in ms), `random_seed`, and fresh `Solver()` instances per check (or clean `push()`/`pop()` scoping) so assertions never leak between candidates.

3. **Track B — Bin Packing & VM Placement (`bin_packing.py`):**
   - Clearly separate **what Z3 proves symbolically** from **what Hypothesis tests empirically** — never conflate bounded fuzzing with full mathematical proof:
     - **Z3 SMT Symbolic Layer:** Encode algebraic/arithmetic invariants over the candidate scoring function AST (translated conservatively for supported arithmetic/conditional expressions, returning `UNSUPPORTED_FRAGMENT` / `UNKNOWN` if dynamic constructs exceed the decidable fragment) plus state-transition invariants: capacity conservation (`sum(assigned) + remaining == capacity`), non-negative slack (`remaining >= 0` whenever `item <= remaining`), determinism (pure function of `(item, bin_state, history_summary)` with zero RNG/global mutation), and strict monotonicity/bounded-score guards where applicable.
     - **Hypothesis Property-Based Fuzzing Layer:** Fixed-seed deterministic profiles (`@settings(derandomize=True, ...)` for CI/ablations) testing synthetic Weibull, bursty, bimodal, and adversarial workloads (zero-size/epsilon items, capacity-boundary items, monotone ascending/descending, alternating huge/tiny spikes) asserting: zero capacity overflow, zero dropped VMs, exact multiset conservation of items, deterministic replay across repeated runs, and bounded empirical runtime scaling.
   - Compare every valid heuristic against exact classical baselines (`First-Fit`, `Best-Fit`, `First-Fit Decreasing`) computed live on the exact same traces and seeds — never hardcode baseline numbers.

4. **Solver Hygiene & Telemetry:**
   - Record `solver_ms`, `z3_version`, `z3_seed`, `timeout_ms`, `status`, and `rlimit` / statistics for every verification call.
   - Never share mutable `z3.Solver` instances across concurrent async tasks or threads; create isolated solvers or run blocking Z3 solves in a bounded worker thread/executor with explicit timeouts.
