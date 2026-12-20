"""Strict Pydantic v2 domain and wire schemas for VeriEvolve."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

TrackId = Literal["sorting_networks", "bin_packing"]
OperatorKind = Literal[
    "seed_baseline",
    "cpu_swap",
    "cpu_insert",
    "cpu_delete",
    "cpu_retarget",
    "cpu_crossover",
    "cpu_const_perturb",
    "llm_ast_diff",
    "llm_repair_diff",
    "oracle_mcp_submit",
    "island_migration",
]
ProofStatus = Literal[
    "PROVEN_UNSAT",
    "DISPROVEN_SAT",
    "UNKNOWN",
    "UNSUPPORTED_FRAGMENT",
    "SKIPPED_AST_REJECTED",
]
SandboxBackend = Literal["subprocess", "docker"]
ErrorCode = Literal[
    "AST_REJECTED",
    "TIMEOUT",
    "MEMORY_LIMIT",
    "RUNTIME_ERROR",
    "Z3_UNKNOWN",
    "Z3_UNSUPPORTED_FRAGMENT",
    "DOCKER_UNAVAILABLE",
    "INTERNAL_ERROR",
]
SkillKind = Literal["verified_primitive", "failure_postmortem"]
EventType = Literal[
    "run_started",
    "generation_started",
    "candidate_proposed",
    "ast_gate_checked",
    "sandbox_executed",
    "verification_completed",
    "archive_updated",
    "island_migrated",
    "plateau_detected",
    "skill_stored",
    "skill_retrieved",
    "llm_call_completed",
    "a2a_task_transition",
    "checkpoint_saved",
    "run_completed",
    "error",
]


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class _StrictModel(BaseModel):
    """Base immutable Pydantic model rejecting unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ASTGateViolation(_StrictModel):
    """Single static AST allowlist violation with source location."""

    rule: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=512)
    line: int | None = Field(default=None, ge=1)
    col: int | None = Field(default=None, ge=0)
    node_type: str = Field(min_length=1, max_length=64)


class ASTGateResult(_StrictModel):
    """Outcome of running the strict allowlist AST Static Gatekeeper."""

    passed: bool
    violations: list[ASTGateViolation] = Field(default_factory=list)
    node_count: int = Field(ge=0)
    max_depth: int = Field(ge=0)
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def _validate_consistency(self) -> Self:
        if self.passed and self.violations:
            raise ValueError("ASTGateResult cannot pass when violations are present.")
        if not self.passed and not self.violations:
            raise ValueError("ASTGateResult must record at least one violation on failure.")
        return self


class ASTPatchOp(_StrictModel):
    """Single structured AST-level edit operation."""

    op: Literal["replace_node", "insert_after", "delete_node", "replace_snippet"]
    target_symbol: str = Field(min_length=1, max_length=128)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    new_code: str = Field(default="", max_length=8192)

    @model_validator(mode="after")
    def _validate_line_range(self) -> Self:
        if (
            self.line_start is not None
            and self.line_end is not None
            and self.line_end < self.line_start
        ):
            raise ValueError("line_end must be greater than or equal to line_start.")
        if self.op != "delete_node" and not self.new_code.strip():
            raise ValueError(f"Operation '{self.op}' requires non-empty new_code.")
        return self


class ASTDiff(_StrictModel):
    """Structured AST mutation proposal with content hash and gate status."""

    diff_id: str = Field(min_length=1, max_length=128)
    parent_candidate_id: str = Field(min_length=1, max_length=128)
    track: TrackId
    rationale: str = Field(max_length=1000)
    unified_diff: str = Field(max_length=16384)
    ops: list[ASTPatchOp] = Field(min_length=1, max_length=16)
    diff_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    ast_gate_passed: bool = False
    ast_violations: list[str] = Field(default_factory=list)


class Counterexample(_StrictModel):
    """Concrete failing witness extracted from Z3 SMT or Hypothesis fuzzing."""

    track: TrackId
    source: Literal["z3_smt", "hypothesis_fuzz"]
    witness_repr: str = Field(min_length=1, max_length=8192)
    minimized: bool
    binary_input: list[int] | None = None
    binary_output: list[int] | None = None
    first_inversion_pair: tuple[int, int] | None = None
    layer_trace: list[dict[str, object]] = Field(default_factory=list)
    violated_invariant: str = Field(min_length=1, max_length=128)
    failure_hypothesis: str = ""
    workload_seed: int | None = None


class VerificationResult(_StrictModel):
    """Typed formal/property verification verdict with explicit proof semantics."""

    candidate_id: str = Field(min_length=1, max_length=128)
    track: TrackId
    status: ProofStatus
    is_formally_proven: bool
    z3_version: str = Field(min_length=1, max_length=32)
    z3_seed: int = Field(ge=0)
    timeout_ms: int = Field(gt=0)
    solver_ms: float = Field(ge=0.0)
    rlimit_used: int | None = Field(default=None, ge=0)
    property_tests_run: int = Field(default=0, ge=0)
    property_tests_passed: int = Field(default=0, ge=0)
    invariants_proven: list[str] = Field(default_factory=list)
    invariants_empirical_only: list[str] = Field(default_factory=list)
    counterexample: Counterexample | None = None
    error_code: ErrorCode | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def _validate_proof_soundness(self) -> Self:
        if self.is_formally_proven and self.status != "PROVEN_UNSAT":
            raise ValueError("is_formally_proven may only be True when status is 'PROVEN_UNSAT'.")
        if self.status == "PROVEN_UNSAT" and not self.is_formally_proven:
            raise ValueError("status 'PROVEN_UNSAT' requires is_formally_proven=True.")
        if self.status == "PROVEN_UNSAT" and self.counterexample is not None:
            raise ValueError("A PROVEN_UNSAT result cannot include a counterexample.")
        if self.property_tests_passed > self.property_tests_run:
            raise ValueError("property_tests_passed cannot exceed property_tests_run.")
        return self


class SandboxExecutionResult(_StrictModel):
    """Typed execution outcome from subprocess or Docker sandbox backends."""

    candidate_id: str
    backend: SandboxBackend
    succeeded: bool
    exit_code: int | None = None
    wall_time_ms: float = Field(ge=0.0)
    peak_memory_mb: float | None = Field(default=None, ge=0.0)
    metrics: dict[str, float] = Field(default_factory=dict)
    stdout_tail: str = Field(default="", max_length=4096)
    stderr_tail: str = Field(default="", max_length=4096)
    error_code: ErrorCode | None = None
    error_message: str | None = None


class Candidate(_StrictModel):
    """Immutable evolutionary candidate with full lineage and verification record."""

    candidate_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128)
    track: TrackId
    problem_instance: str = Field(min_length=1, max_length=128)
    island_id: int = Field(ge=0, le=2)
    generation: int = Field(ge=0)
    parent_ids: list[str] = Field(default_factory=list)
    operator: OperatorKind
    source_code: str = Field(max_length=32768)
    ir_payload: dict[str, object] = Field(default_factory=dict)
    diff_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    seed: int
    behavior_descriptor: tuple[float, float]
    fitness: float
    metrics: dict[str, float] = Field(default_factory=dict)
    verification: VerificationResult | None = None
    created_at: datetime = Field(default_factory=utc_now)


class SkillEntry(_StrictModel):
    """Voyager episodic library entry stored in SQLite FTS5."""

    skill_id: str = Field(min_length=1, max_length=128)
    kind: SkillKind
    track: TrackId
    title: str = Field(min_length=1, max_length=160)
    pattern_tags: list[str] = Field(default_factory=list)
    summary: str = Field(min_length=1, max_length=2000)
    code_or_ir: str = Field(default="", max_length=16384)
    constraint_rule: str = Field(default="", max_length=1000)
    source_candidate_id: str = Field(min_length=1, max_length=128)
    z3_proven: bool
    usage_count: int = Field(default=0, ge=0)
    hit_success_count: int = Field(default=0, ge=0)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _enforce_verified_primitive_guard(self) -> Self:
        if self.kind == "verified_primitive" and not self.z3_proven:
            raise ValueError("verified_primitive entries strictly require z3_proven=True.")
        return self


class EvolutionEvent(_StrictModel):
    """Deterministic event-sourcing record emitted alongside OTel spans."""

    event_id: str = Field(min_length=1, max_length=128)
    run_id: str = Field(min_length=1, max_length=128)
    seq: int = Field(ge=0)
    trace_id: str = Field(min_length=1, max_length=64)
    span_id: str = Field(min_length=1, max_length=32)
    event_type: EventType
    agent_name: str | None = None
    island_id: int | None = Field(default=None, ge=0, le=2)
    candidate_id: str | None = None
    duration_ms: float | None = Field(default=None, ge=0.0)
    tokens_in: int | None = Field(default=None, ge=0)
    tokens_out: int | None = Field(default=None, ge=0)
    payload: dict[str, object] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)
