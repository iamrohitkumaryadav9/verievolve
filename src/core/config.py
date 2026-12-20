"""Environment-driven runtime configuration enforcing offline and resource guardrails."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.core.schemas import SandboxBackend

DEFAULT_BENCHMARK_MODEL = "qwen2.5-coder:7b-instruct-q4_K_M"
DEFAULT_DEV_MODEL = "llama3.2:3b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_DOCKER_IMAGE = "verievolve-sandbox:slim"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def get_workspace_root() -> Path:
    """Return the absolute path to the repository root (handles spaces on Windows)."""
    return Path(__file__).resolve().parents[2]


class VeriEvolveConfig(BaseModel):
    """Validated runtime configuration for VeriEvolve."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workspace_root: Path = Field(default_factory=get_workspace_root)
    db_path: Path = Field(default_factory=lambda: get_workspace_root() / "data" / "verievolve.db")
    jsonl_log_path: Path = Field(
        default_factory=lambda: get_workspace_root() / "logs" / "events.jsonl"
    )
    span_log_path: Path = Field(
        default_factory=lambda: get_workspace_root() / "logs" / "spans.jsonl"
    )

    ollama_base_url: str = DEFAULT_OLLAMA_URL
    benchmark_model: str = DEFAULT_BENCHMARK_MODEL
    dev_model: str = DEFAULT_DEV_MODEL
    active_model: str = DEFAULT_DEV_MODEL
    ollama_num_parallel: Literal[1] = 1
    ollama_max_loaded_models: Literal[1] = 1
    ollama_num_ctx: int = Field(default=4096, ge=512, le=16384)
    ollama_num_predict: int = Field(default=512, ge=64, le=2048)
    ollama_timeout_s: float = Field(default=120.0, gt=0.0, le=600.0)

    sandbox_backend: SandboxBackend = "subprocess"
    docker_image: str = DEFAULT_DOCKER_IMAGE
    sandbox_timeout_s: float = Field(default=5.0, gt=0.0, le=120.0)
    sandbox_memory_mb: int = Field(default=256, ge=64, le=1024)

    z3_timeout_ms: int = Field(default=10_000, ge=100, le=120_000)
    hypothesis_max_examples: int = Field(default=100, ge=10, le=2000)

    a2a_host: str = "127.0.0.1"
    orchestrator_port: int = Field(default=8100, ge=1024, le=65535)
    mutator_port: int = Field(default=8101, ge=1024, le=65535)
    critic_port: int = Field(default=8102, ge=1024, le=65535)
    librarian_port: int = Field(default=8103, ge=1024, le=65535)

    max_disk_budget_gb: float = Field(default=10.0, gt=0.0, le=20.0)

    @field_validator("ollama_base_url")
    @classmethod
    def _enforce_local_ollama_only(cls, value: str) -> str:
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOOPBACK_HOSTS:
            raise ValueError(
                "ollama_base_url must target loopback only (zero paid/remote cloud APIs allowed)."
            )
        return value.rstrip("/")

    @field_validator("a2a_host")
    @classmethod
    def _enforce_loopback_a2a(cls, value: str) -> str:
        if value not in _LOOPBACK_HOSTS:
            raise ValueError("a2a_host must bind to loopback only (127.0.0.1 / localhost / ::1).")
        return value

    @classmethod
    def from_env(cls) -> VeriEvolveConfig:
        """Build configuration from environment variables with safe local defaults."""
        root = get_workspace_root()
        db_raw = os.environ.get("VERIEVOLVE_DB_PATH")
        jsonl_raw = os.environ.get("VERIEVOLVE_JSONL_LOG_PATH")
        span_raw = os.environ.get("VERIEVOLVE_SPAN_LOG_PATH")
        sandbox_raw = os.environ.get("VERIEVOLVE_SANDBOX", "subprocess")
        backend: SandboxBackend = "docker" if sandbox_raw == "docker" else "subprocess"
        if sandbox_raw not in {"subprocess", "docker"}:
            raise ValueError(f"Unsupported VERIEVOLVE_SANDBOX value: {sandbox_raw!r}")

        return cls(
            workspace_root=root,
            db_path=Path(db_raw) if db_raw else root / "data" / "verievolve.db",
            jsonl_log_path=Path(jsonl_raw) if jsonl_raw else root / "logs" / "events.jsonl",
            span_log_path=Path(span_raw) if span_raw else root / "logs" / "spans.jsonl",
            ollama_base_url=os.environ.get("VERIEVOLVE_OLLAMA_URL", DEFAULT_OLLAMA_URL),
            active_model=os.environ.get("VERIEVOLVE_MODEL", DEFAULT_DEV_MODEL),
            sandbox_backend=backend,
            docker_image=os.environ.get("VERIEVOLVE_DOCKER_IMAGE", DEFAULT_DOCKER_IMAGE),
            z3_timeout_ms=int(os.environ.get("VERIEVOLVE_Z3_TIMEOUT_MS", "10000")),
            hypothesis_max_examples=int(os.environ.get("VERIEVOLVE_HYPOTHESIS_EXAMPLES", "100")),
            a2a_host=os.environ.get("VERIEVOLVE_A2A_HOST", "127.0.0.1"),
        )
