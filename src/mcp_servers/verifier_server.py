"""MCP v2 Verifier Server: Z3 SMT formal oracle and Hypothesis property-based verifier."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, ValidationError

from src.core.config import VeriEvolveConfig
from src.core.schemas import VerificationResult
from src.core.telemetry import TelemetryRuntime
from src.problems.bin_packing import verify_bin_packing_candidate
from src.problems.sorting_networks import verify_sorting_network_z3


class CounterexampleExplanation(BaseModel):
    """Structured mathematical failure diagnosis translated from a VerificationResult."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str
    status: str
    has_counterexample: bool
    violated_invariant: str
    witness_repr: str
    diagnosis: str
    suggested_constraint_rule: str


def _explain_result(result: VerificationResult) -> CounterexampleExplanation:
    if result.status == "PROVEN_UNSAT":
        return CounterexampleExplanation(
            candidate_id=result.candidate_id,
            status=result.status,
            has_counterexample=False,
            violated_invariant="none",
            witness_repr="",
            diagnosis="Formally proven by Z3 SMT refutation (unsat on negated spec).",
            suggested_constraint_rule="Preserve verified invariants during future mutations.",
        )
    if result.counterexample is None:
        return CounterexampleExplanation(
            candidate_id=result.candidate_id,
            status=result.status,
            has_counterexample=False,
            violated_invariant="unverified",
            witness_repr="",
            diagnosis=result.error_message or f"Verification ended with status {result.status}.",
            suggested_constraint_rule=(
                "Restrict candidate to decidable Z3 fragment or increase solver timeout."
            ),
        )
    ce = result.counterexample
    if "no_div_by_zero" in ce.violated_invariant:
        rule = (
            "Guard every denominator against zero across the full domain "
            "0 < item <= remaining <= capacity before dividing."
        )
    elif ce.violated_invariant == "all_paths_return_finite":
        rule = "Ensure every control-flow branch terminates in a finite numeric return."
    elif ce.violated_invariant == "zero_one_principle_non_decreasing_output":
        inv = ce.first_inversion_pair
        rule = (
            f"Restore comparator routing affecting inverted output pair {inv} "
            f"for minimal witness {ce.witness_repr}."
        )
    elif ce.violated_invariant == "no_capacity_overflow":
        rule = "Admit an item into a bin only when item <= remaining capacity."
    else:
        rule = f"Enforce invariant '{ce.violated_invariant}' before returning candidate output."
    return CounterexampleExplanation(
        candidate_id=result.candidate_id,
        status=result.status,
        has_counterexample=True,
        violated_invariant=ce.violated_invariant,
        witness_repr=ce.witness_repr,
        diagnosis=ce.failure_hypothesis or f"Counterexample violated '{ce.violated_invariant}'.",
        suggested_constraint_rule=rule,
    )


def create_verifier_server(
    *,
    config: VeriEvolveConfig | None = None,
) -> tuple[MCPServer, TelemetryRuntime]:
    """Construct the MCP v2 formal verifier server (zero stdout writes)."""
    cfg = config or VeriEvolveConfig.from_env()
    telemetry = TelemetryRuntime(
        service_name="verievolve-verifier",
        span_log_path=cfg.span_log_path,
        event_log_path=cfg.jsonl_log_path,
        mirror_stderr=False,
    )
    mcp = MCPServer(
        name="verievolve-verifier",
        title="VeriEvolve Formal Z3 + Hypothesis Verifier",
        instructions=(
            "Provides Z3 SMT Zero-One Principle proofs for sorting networks and candidate-AST "
            "Z3 invariant checks + Hypothesis fuzzing for bin-packing heuristics."
        ),
        version="0.1.0",
        log_level="ERROR",
    )

    @mcp.tool(
        name="verify_sorting_network",
        title="Verify Sorting Network (Z3 Zero-One)",
        description=(
            "Formally prove or refute an N-wire comparator network via Z3 SMT under "
            "Knuth's Zero-One Principle, returning a minimal-Hamming-weight witness on sat."
        ),
    )
    def verify_sorting_network(
        n_wires: int,
        comparators: list[list[int]],
        candidate_id: str = "mcp_sort",
        timeout_ms: int = 10_000,
        z3_seed: int = 0,
    ) -> VerificationResult:
        bounded_timeout = max(100, min(int(timeout_ms), 60_000))
        with telemetry.tracer.start_as_current_span("mcp.verify_sorting_network") as span:
            span.set_attribute("n_wires", n_wires)
            pairs: list[tuple[int, int]] = []
            for idx, pair in enumerate(comparators):
                if len(pair) != 2:
                    return VerificationResult(
                        candidate_id=candidate_id,
                        track="sorting_networks",
                        status="DISPROVEN_SAT",
                        is_formally_proven=False,
                        z3_version="5.5.0",
                        z3_seed=max(0, int(z3_seed)),
                        timeout_ms=bounded_timeout,
                        solver_ms=0.0,
                        error_code="RUNTIME_ERROR",
                        error_message=f"Comparator #{idx} must have exactly 2 wire indices.",
                    )
                pairs.append((int(pair[0]), int(pair[1])))
            return verify_sorting_network_z3(
                candidate_id=candidate_id,
                n_wires=int(n_wires),
                comparators=pairs,
                timeout_ms=bounded_timeout,
                z3_seed=max(0, int(z3_seed)),
            )

    @mcp.tool(
        name="verify_bin_packing_heuristic",
        title="Verify Bin-Packing Heuristic (Z3 + Hypothesis)",
        description=(
            "Run AST allowlist gating, candidate-level Z3 Real/Int symbolic verification, "
            "and deterministic Hypothesis property-based fuzzing on a score_bin heuristic."
        ),
    )
    def verify_bin_packing_heuristic(
        source_code: str,
        candidate_id: str = "mcp_pack",
        capacity: float = 100.0,
        timeout_ms: int = 10_000,
        hypothesis_examples: int = 100,
        seed: int = 42,
    ) -> VerificationResult:
        bounded_timeout = max(100, min(int(timeout_ms), 60_000))
        bounded_examples = max(10, min(int(hypothesis_examples), 500))
        bounded_cap = max(1.0, float(capacity))
        with telemetry.tracer.start_as_current_span("mcp.verify_bin_packing_heuristic") as span:
            span.set_attribute("hypothesis_examples", bounded_examples)
            return verify_bin_packing_candidate(
                candidate_id=candidate_id,
                source_code=source_code,
                capacity=bounded_cap,
                timeout_ms=bounded_timeout,
                z3_seed=max(0, int(seed)),
                hypothesis_examples=bounded_examples,
            )

    @mcp.tool(
        name="explain_counterexample",
        title="Explain Counterexample",
        description="Translate a typed VerificationResult JSON object into a repair constraint.",
    )
    def explain_counterexample(verification_result_json: str) -> CounterexampleExplanation:
        try:
            parsed = VerificationResult.model_validate_json(verification_result_json)
        except ValidationError as exc:
            return CounterexampleExplanation(
                candidate_id="invalid_input",
                status="INTERNAL_ERROR",
                has_counterexample=False,
                violated_invariant="schema_validation",
                witness_repr="",
                diagnosis=f"Invalid VerificationResult JSON: {exc.error_count()} error(s).",
                suggested_constraint_rule="Pass a valid serialized VerificationResult payload.",
            )
        return _explain_result(parsed)

    return mcp, telemetry


def main() -> None:
    server, telemetry = create_verifier_server()
    try:
        server.run(transport="stdio")
    finally:
        telemetry.shutdown()


if __name__ == "__main__":
    main()
