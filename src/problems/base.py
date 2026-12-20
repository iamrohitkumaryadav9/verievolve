"""Abstract ProblemSpec contract shared by all VeriEvolve discovery domains."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field

from src.core.schemas import Candidate, TrackId, VerificationResult


class EvaluationOutcome(BaseModel):
    """Typed evaluation output returned by a domain ProblemSpec."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    succeeded: bool
    fitness: float
    behavior_descriptor: tuple[float, float]
    metrics: dict[str, float] = Field(default_factory=dict)
    error_message: str | None = None


class BaselineResult(BaseModel):
    """Live-computed classical baseline result for honest gap measurement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    offline: bool = False
    is_formally_proven: bool = False
    metrics: dict[str, float]
    source_code: str = ""
    ir_payload: dict[str, object] = Field(default_factory=dict)


class ProblemSpec(ABC):
    """Strict domain interface for dual-track evolutionary algorithm discovery."""

    @property
    @abstractmethod
    def track_id(self) -> TrackId:
        """Canonical track identifier."""

    @property
    @abstractmethod
    def problem_instance(self) -> str:
        """Canonical problem instance identifier (e.g., 'sort_n8', 'pack_suite_v1')."""

    @abstractmethod
    def behavior_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Return ((min_x, max_x), (min_y, max_y)) bounds for MAP-Elites grid mapping."""

    @abstractmethod
    def seed_candidates(self, *, run_id: str, seed: int) -> list[Candidate]:
        """Generate valid initial seed candidates for evolutionary islands."""

    @abstractmethod
    def evaluate(self, candidate: Candidate, *, seed: int) -> EvaluationOutcome:
        """Evaluate candidate metrics, fitness, and behavior descriptor."""

    @abstractmethod
    def verify(
        self,
        candidate: Candidate,
        *,
        timeout_ms: int = 10_000,
        z3_seed: int = 0,
        hypothesis_examples: int = 100,
    ) -> VerificationResult:
        """Verify candidate using Z3 SMT formal proof and (where applicable) Hypothesis."""

    @abstractmethod
    def compute_baselines(self, *, seed: int) -> dict[str, BaselineResult]:
        """Compute exact classical baselines live (never hardcoded)."""
