"""Track B tests: candidate-AST Z3 proofs, Hypothesis fuzzing, and live FF/BF/FFD baselines."""

from __future__ import annotations

import pytest
from src.problems.bin_packing import (
    BEST_FIT_SOURCE,
    FIRST_FIT_SOURCE,
    NORMALIZED_BEST_FIT_SOURCE,
    BinPackingProblem,
    fuzz_placement_policy,
    generate_workload_suite,
    verify_bin_packing_candidate,
)


def test_z3_catches_division_by_zero_when_remaining_equals_item() -> None:
    buggy_source = (
        "def score_bin(item: float, remaining: float, capacity: float, "
        "step: int, total_bins: int) -> float:\n"
        "    return 1.0 / (remaining - item)\n"
    )
    res = verify_bin_packing_candidate(
        candidate_id="buggy_div0",
        source_code=buggy_source,
        hypothesis_examples=40,
        z3_seed=42,
    )
    assert res.status == "DISPROVEN_SAT"
    assert res.is_formally_proven is False
    assert res.counterexample is not None
    assert res.counterexample.source == "z3_smt"
    assert "no_div_by_zero" in res.counterexample.violated_invariant
    assert "item=" in res.counterexample.witness_repr
    assert "remaining=" in res.counterexample.witness_repr


def test_z3_proves_clean_guarded_and_baseline_candidates_unsat() -> None:
    guarded_source = (
        "def score_bin(item: float, remaining: float, capacity: float, "
        "step: int, total_bins: int) -> float:\n"
        "    slack = remaining - item\n"
        "    if slack > 0.0:\n"
        "        return 1.0 / slack\n"
        "    return 1000.0\n"
    )
    for cid, src in (
        ("guarded", guarded_source),
        ("first_fit", FIRST_FIT_SOURCE),
        ("best_fit", BEST_FIT_SOURCE),
        ("norm_best_fit", NORMALIZED_BEST_FIT_SOURCE),
    ):
        res = verify_bin_packing_candidate(
            candidate_id=cid,
            source_code=src,
            hypothesis_examples=50,
            z3_seed=42,
        )
        assert res.status == "PROVEN_UNSAT", f"{cid} failed: {res}"
        assert res.is_formally_proven is True
        assert res.property_tests_run == 50
        assert res.property_tests_passed == 50
        assert "all_paths_return_finite" in res.invariants_proven
        assert "admission_slack_conservation" in res.invariants_proven
        assert "no_capacity_overflow_bounded_fuzz" in res.invariants_empirical_only


def test_z3_catches_missing_return_branch() -> None:
    incomplete = (
        "def score_bin(item: float, remaining: float, capacity: float, "
        "step: int, total_bins: int) -> float:\n"
        "    if remaining > item:\n"
        "        return remaining - item\n"
    )
    res = verify_bin_packing_candidate(
        candidate_id="missing_ret",
        source_code=incomplete,
        hypothesis_examples=20,
        z3_seed=7,
    )
    assert res.status == "DISPROVEN_SAT"
    assert res.is_formally_proven is False
    assert res.counterexample is not None
    assert res.counterexample.violated_invariant == "all_paths_return_finite"


@pytest.mark.parametrize(
    ("cid", "source"),
    [
        (
            "loop_candidate",
            "def score_bin(item: float, remaining: float, capacity: float, "
            "step: int, total_bins: int) -> float:\n"
            "    acc = 0.0\n"
            "    for k in range(3):\n"
            "        acc += float(k)\n"
            "    return -(remaining - item) + acc\n",
        ),
        (
            "math_log_candidate",
            "import math\n"
            "def score_bin(item: float, remaining: float, capacity: float, "
            "step: int, total_bins: int) -> float:\n"
            "    return -math.log((remaining - item) + 1.0)\n",
        ),
    ],
)
def test_z3_honestly_reports_unsupported_fragment(cid: str, source: str) -> None:
    res = verify_bin_packing_candidate(
        candidate_id=cid,
        source_code=source,
        hypothesis_examples=30,
        z3_seed=9,
    )
    assert res.status == "UNSUPPORTED_FRAGMENT"
    assert res.is_formally_proven is False
    assert res.error_code == "Z3_UNSUPPORTED_FRAGMENT"


def test_hypothesis_catches_overflowing_and_dropping_policies() -> None:
    def overflowing_packer(items: list[float], capacity: float) -> list[list[float]]:
        _ = capacity
        # Always cram everything into one bin — guaranteed overflow for total > capacity.
        return [list(items)]

    run_ov, passed_ov, ce_ov = fuzz_placement_policy(
        packer_fn=overflowing_packer, capacity=100.0, max_examples=50, seed=42
    )
    assert run_ov >= 1
    assert passed_ov < run_ov
    assert ce_ov is not None
    assert ce_ov.source == "hypothesis_fuzz"
    assert ce_ov.violated_invariant == "no_capacity_overflow"

    def dropping_packer(items: list[float], capacity: float) -> list[list[float]]:
        _ = capacity
        return [[x] for x in items[:-1]]

    run_dr, passed_dr, ce_dr = fuzz_placement_policy(
        packer_fn=dropping_packer, capacity=100.0, max_examples=50, seed=42
    )
    assert run_dr >= 1
    assert passed_dr < run_dr
    assert ce_dr is not None
    assert ce_dr.violated_invariant == "exact_item_conservation"


def test_live_baselines_and_deterministic_workloads() -> None:
    suite_a = generate_workload_suite(seed=123, capacity=100.0, num_items=64)
    suite_b = generate_workload_suite(seed=123, capacity=100.0, num_items=64)
    assert suite_a == suite_b
    assert set(suite_a.keys()) == {"weibull", "bursty", "bimodal"}

    problem = BinPackingProblem(capacity=100.0, num_items=64)
    baselines = problem.compute_baselines(seed=123)
    assert set(baselines.keys()) == {"first_fit", "best_fit", "first_fit_decreasing"}
    assert baselines["first_fit"].offline is False
    assert baselines["best_fit"].offline is False
    assert baselines["first_fit_decreasing"].offline is True
    for base in baselines.values():
        assert base.is_formally_proven is True
        assert 0.0 <= base.metrics["mean_waste_ratio"] < 1.0
        assert base.metrics["mean_bins_used"] >= 1.0
