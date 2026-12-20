"""Track A tests: Z3 Zero-One Principle proofs, PbLe minimization, and classical baselines."""

from __future__ import annotations

import itertools

import pytest
from src.problems.sorting_networks import (
    SUPPORTED_WIRE_COUNTS,
    SortingNetworkProblem,
    build_bitonic_network,
    build_insertion_network,
    build_odd_even_mergesort_network,
    compute_parallel_depth,
    find_first_inversion,
    format_network_source,
    parse_network_from_source,
    simulate_binary_with_trace,
    verify_sorting_network_z3,
)


@pytest.mark.parametrize("n_wires", SUPPORTED_WIRE_COUNTS)
def test_classical_baselines_formally_proven_unsat(n_wires: int) -> None:
    for name, comps in (
        ("insertion", build_insertion_network(n_wires)),
        ("odd_even", build_odd_even_mergesort_network(n_wires)),
        ("bitonic", build_bitonic_network(n_wires)),
    ):
        result = verify_sorting_network_z3(
            candidate_id=f"{name}_{n_wires}",
            n_wires=n_wires,
            comparators=comps,
            timeout_ms=10_000,
            z3_seed=7,
        )
        assert result.status == "PROVEN_UNSAT", f"{name} failed for N={n_wires}: {result}"
        assert result.is_formally_proven is True
        assert result.counterexample is None
        assert compute_parallel_depth(n_wires, comps) >= 1


@pytest.mark.parametrize("n_wires", SUPPORTED_WIRE_COUNTS)
def test_removed_comparator_mutant_disproven_with_minimized_witness(n_wires: int) -> None:
    # Remove the last comparator of an odd-even mergesort network (guaranteed critical edge
    # on adjacent output wires).
    valid = build_odd_even_mergesort_network(n_wires)
    mutant = valid[:-1]
    result = verify_sorting_network_z3(
        candidate_id=f"mutant_n{n_wires}",
        n_wires=n_wires,
        comparators=mutant,
        timeout_ms=10_000,
        z3_seed=11,
    )
    assert result.status == "DISPROVEN_SAT"
    assert result.is_formally_proven is False
    ce = result.counterexample
    assert ce is not None
    assert ce.minimized is True
    assert ce.binary_input is not None
    assert ce.binary_output is not None
    assert len(ce.binary_input) == n_wires
    assert ce.first_inversion_pair is not None
    assert ce.layer_trace

    # Independently confirm the witness genuinely fails the mutant network.
    simulated_out, trace = simulate_binary_with_trace(n_wires, mutant, ce.binary_input)
    assert simulated_out == ce.binary_output
    assert find_first_inversion(simulated_out) == ce.first_inversion_pair
    assert len(trace) == len(ce.layer_trace)

    # Independently prove minimality of Hamming weight for smaller networks (exact check).
    weight = sum(ce.binary_input)
    assert weight >= 1
    if n_wires <= 8:
        for smaller_w in range(weight):
            for ones in itertools.combinations(range(n_wires), smaller_w):
                vec = [1 if i in ones else 0 for i in range(n_wires)]
                out, _ = simulate_binary_with_trace(n_wires, mutant, vec)
                assert find_first_inversion(out) is None, (
                    f"Found strictly lighter counterexample {vec} (weight {smaller_w} < {weight})"
                )


def test_source_round_trip_and_invalid_structures() -> None:
    comps = build_odd_even_mergesort_network(6)
    src = format_network_source(6, comps)
    n_out, comps_out = parse_network_from_source(src)
    assert n_out == 6
    assert comps_out == comps

    self_loop = verify_sorting_network_z3(candidate_id="bad_loop", n_wires=6, comparators=[(2, 2)])
    assert self_loop.status == "DISPROVEN_SAT"
    assert self_loop.error_code == "RUNTIME_ERROR"

    oob = verify_sorting_network_z3(candidate_id="bad_oob", n_wires=6, comparators=[(0, 6)])
    assert oob.status == "DISPROVEN_SAT"
    assert oob.error_code == "RUNTIME_ERROR"


def test_problem_spec_seeds_and_baselines_live() -> None:
    problem = SortingNetworkProblem(n_wires=6)
    baselines = problem.compute_baselines(seed=42)
    assert set(baselines.keys()) == {"insertion", "odd_even_mergesort", "bitonic"}
    for base in baselines.values():
        assert base.is_formally_proven is True
        assert base.metrics["size"] >= 12.0
    seeds = problem.seed_candidates(run_id="r1", seed=42)
    assert len(seeds) == 3
    for cand in seeds:
        outcome = problem.evaluate(cand, seed=42)
        assert outcome.succeeded is True
        ver = problem.verify(cand)
        assert ver.status == "PROVEN_UNSAT"
