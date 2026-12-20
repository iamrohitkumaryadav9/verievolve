"""MCP v2 Sandbox Server: Layer 1 AST Static Gate + Layer 2 subprocess/Docker containment."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, Field

from src.core.ast_patcher import validate_ast
from src.core.config import VeriEvolveConfig
from src.core.schemas import (
    ASTGateResult,
    ErrorCode,
    SandboxBackend,
    SandboxExecutionResult,
    TrackId,
)
from src.core.telemetry import TelemetryRuntime
from src.problems.bin_packing import generate_workload_suite

RUNNER_PATH = Path(__file__).resolve().with_name("sandbox_runner.py")
MAX_STDOUT_BYTES = 16_384
MAX_STDERR_BYTES = 4_096

# Win32 Job Object constants (used via stdlib ctypes — zero pywin32 .pyd dependency).
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
_JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
_JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001


class SandboxHealthStatus(BaseModel):
    """Structured health summary of available sandbox backends."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    default_backend: SandboxBackend
    win32_job_object_supported: bool
    docker_cli_available: bool
    docker_daemon_reachable: bool
    docker_image: str
    docker_image_present: bool
    runner_script_exists: bool
    detail: str = ""


if sys.platform == "win32":
    from ctypes import wintypes

    class _IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JobObjectBasicLimitInfo(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _JobObjectExtendedLimitInfo(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JobObjectBasicLimitInfo),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _Win32JobGuard:
        """RAII wrapper around a Win32 Job Object enforcing memory and process-tree limits."""

        def __init__(self, *, memory_mb: int) -> None:
            self._k32 = ctypes.windll.kernel32
            self._k32.CreateJobObjectW.restype = wintypes.HANDLE
            self._k32.OpenProcess.restype = wintypes.HANDLE
            self._handle: int | None = int(self._k32.CreateJobObjectW(None, None) or 0) or None
            if self._handle is None:
                raise OSError(f"CreateJobObjectW failed (err={ctypes.GetLastError()}).")
            limit_bytes = memory_mb * 1024 * 1024
            info = _JobObjectExtendedLimitInfo()
            info.BasicLimitInformation.LimitFlags = (
                _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                | _JOB_OBJECT_LIMIT_PROCESS_MEMORY
                | _JOB_OBJECT_LIMIT_JOB_MEMORY
                | _JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            )
            info.BasicLimitInformation.ActiveProcessLimit = 1
            info.ProcessMemoryLimit = limit_bytes
            info.JobMemoryLimit = limit_bytes
            ok = self._k32.SetInformationJobObject(
                wintypes.HANDLE(self._handle),
                _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if not ok:
                err = ctypes.GetLastError()
                self.close()
                raise OSError(f"SetInformationJobObject failed (err={err}).")

        def assign_pid(self, pid: int) -> None:
            if self._handle is None:
                raise RuntimeError("Job Object handle is closed.")
            proc_handle = self._k32.OpenProcess(_PROCESS_SET_QUOTA | _PROCESS_TERMINATE, False, pid)
            if not proc_handle:
                raise OSError(f"OpenProcess({pid}) failed (err={ctypes.GetLastError()}).")
            try:
                ok = self._k32.AssignProcessToJobObject(
                    wintypes.HANDLE(self._handle), wintypes.HANDLE(proc_handle)
                )
                if not ok:
                    raise OSError(
                        f"AssignProcessToJobObject({pid}) failed (err={ctypes.GetLastError()})."
                    )
            finally:
                self._k32.CloseHandle(wintypes.HANDLE(proc_handle))

        def peak_memory_mb(self) -> float | None:
            if self._handle is None:
                return None
            info = _JobObjectExtendedLimitInfo()
            ok = self._k32.QueryInformationJobObject(
                wintypes.HANDLE(self._handle),
                _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(info),
                ctypes.sizeof(info),
                None,
            )
            if not ok:
                return None
            peak_bytes = max(int(info.PeakProcessMemoryUsed), int(info.PeakJobMemoryUsed))
            return peak_bytes / (1024.0 * 1024.0)

        def terminate(self, exit_code: int = 124) -> None:
            if self._handle is not None:
                self._k32.TerminateJobObject(wintypes.HANDLE(self._handle), exit_code)

        def close(self) -> None:
            if self._handle is not None:
                self._k32.CloseHandle(wintypes.HANDLE(self._handle))
                self._handle = None


def _minimal_subprocess_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    for key in ("SYSTEMROOT", "WINDIR", "PATH"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def _parse_runner_output(
    *,
    candidate_id: str,
    backend: SandboxBackend,
    stdout_raw: bytes,
    stderr_raw: bytes,
    exit_code: int | None,
    wall_time_ms: float,
    peak_memory_mb: float | None,
) -> SandboxExecutionResult:
    stdout_tail = stdout_raw[-4096:].decode("utf-8", errors="replace").strip()
    stderr_tail = stderr_raw[-4096:].decode("utf-8", errors="replace").strip()

    if exit_code == 137 and not stdout_tail:
        return SandboxExecutionResult(
            candidate_id=candidate_id,
            backend=backend,
            succeeded=False,
            exit_code=exit_code,
            wall_time_ms=wall_time_ms,
            peak_memory_mb=peak_memory_mb,
            stdout_tail=stdout_tail,
            stderr_tail=stderr_tail,
            error_code="MEMORY_LIMIT",
            error_message="Worker terminated by memory limit (exit code 137).",
        )

    if stdout_tail:
        last_line = stdout_tail.splitlines()[-1]
        try:
            data = json.loads(last_line)
            if isinstance(data, dict):
                succeeded = bool(data.get("succeeded", False))
                metrics_raw = data.get("metrics", {})
                metrics = (
                    {str(k): float(v) for k, v in metrics_raw.items()}
                    if isinstance(metrics_raw, dict)
                    else {}
                )
                err_code_raw = data.get("error_code")
                err_code: ErrorCode | None = (
                    err_code_raw
                    if err_code_raw
                    in {
                        "AST_REJECTED",
                        "TIMEOUT",
                        "MEMORY_LIMIT",
                        "RUNTIME_ERROR",
                        "Z3_UNKNOWN",
                        "Z3_UNSUPPORTED_FRAGMENT",
                        "DOCKER_UNAVAILABLE",
                        "INTERNAL_ERROR",
                    }
                    else None
                )
                err_msg_raw = data.get("error_message")
                return SandboxExecutionResult(
                    candidate_id=candidate_id,
                    backend=backend,
                    succeeded=succeeded and exit_code == 0,
                    exit_code=exit_code,
                    wall_time_ms=wall_time_ms,
                    peak_memory_mb=peak_memory_mb,
                    metrics=metrics,
                    stdout_tail=stdout_tail,
                    stderr_tail=stderr_tail,
                    error_code=err_code,
                    error_message=str(err_msg_raw) if err_msg_raw is not None else None,
                )
        except json.JSONDecodeError:
            pass

    err_code_fallback: ErrorCode | None = (
        "MEMORY_LIMIT" if "MemoryError" in stderr_tail else "RUNTIME_ERROR"
    )
    if exit_code == 0:
        err_code_fallback = "INTERNAL_ERROR"
    return SandboxExecutionResult(
        candidate_id=candidate_id,
        backend=backend,
        succeeded=False,
        exit_code=exit_code,
        wall_time_ms=wall_time_ms,
        peak_memory_mb=peak_memory_mb,
        stdout_tail=stdout_tail,
        stderr_tail=stderr_tail,
        error_code=err_code_fallback,
        error_message=stderr_tail or f"Runner exited with code {exit_code} without valid JSON.",
    )


def run_in_subprocess(
    payload: dict[str, Any],
    *,
    candidate_id: str = "subproc_job",
    timeout_s: float = 5.0,
    memory_mb: int = 256,
) -> SandboxExecutionResult:
    """Execute a runner payload inside an isolated child process capped by Win32 Job Object."""
    t0 = time.perf_counter()
    job_guard: _Win32JobGuard | None = None
    peak_mb: float | None = None
    raw_in = json.dumps(payload).encode("utf-8")
    # Use sys._base_executable (real CPython binary, zero uv trampoline child process)
    # so ActiveProcessLimit=1 stays strictly enforced against fork bombs.
    base_exe: object = getattr(sys, "_base_executable", sys.executable)
    python_exe = base_exe if isinstance(base_exe, str) and base_exe else sys.executable
    argv = [python_exe, "-I", str(RUNNER_PATH)]

    proc = subprocess.Popen(  # noqa: S603 - explicit list[str], zero shell=True
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_minimal_subprocess_env(),
        shell=False,
    )
    try:
        if sys.platform == "win32":
            job_guard = _Win32JobGuard(memory_mb=memory_mb)
            job_guard.assign_pid(proc.pid)
        stdout_raw, stderr_raw = proc.communicate(input=raw_in, timeout=timeout_s)
        if job_guard is not None:
            peak_mb = job_guard.peak_memory_mb()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _parse_runner_output(
            candidate_id=candidate_id,
            backend="subprocess",
            stdout_raw=stdout_raw[:MAX_STDOUT_BYTES],
            stderr_raw=stderr_raw[:MAX_STDERR_BYTES],
            exit_code=proc.returncode,
            wall_time_ms=elapsed_ms,
            peak_memory_mb=peak_mb,
        )
    except subprocess.TimeoutExpired:
        if job_guard is not None:
            job_guard.terminate(124)
            peak_mb = job_guard.peak_memory_mb()
        else:
            proc.kill()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SandboxExecutionResult(
            candidate_id=candidate_id,
            backend="subprocess",
            succeeded=False,
            exit_code=124,
            wall_time_ms=elapsed_ms,
            peak_memory_mb=peak_mb,
            error_code="TIMEOUT",
            error_message=f"Subprocess exceeded wall-clock timeout ({timeout_s:.2f}s).",
        )
    except OSError as exc:
        if job_guard is not None:
            job_guard.terminate(1)
        else:
            proc.kill()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SandboxExecutionResult(
            candidate_id=candidate_id,
            backend="subprocess",
            succeeded=False,
            exit_code=proc.poll(),
            wall_time_ms=elapsed_ms,
            error_code="INTERNAL_ERROR",
            error_message=f"Subprocess containment setup failed: {exc}",
        )
    finally:
        if job_guard is not None:
            job_guard.close()


def check_docker_status(docker_image: str) -> tuple[bool, bool, bool, str]:
    """Return (cli_available, daemon_reachable, image_present, detail)."""
    docker_bin = shutil.which("docker")
    if docker_bin is None:
        return False, False, False, "Docker CLI not found on PATH."
    try:
        info = subprocess.run(  # noqa: S603 - resolved docker binary, fixed list[str]
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            timeout=4.0,
            shell=False,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return True, False, False, "Docker daemon info timed out."

    if info.returncode != 0:
        err = info.stderr.decode("utf-8", errors="replace").strip()
        return True, False, False, err or "Docker daemon unreachable."

    img = subprocess.run(  # noqa: S603 - resolved docker binary, fixed list[str]
        [docker_bin, "image", "inspect", docker_image, "--format", "{{.Id}}"],
        capture_output=True,
        timeout=4.0,
        shell=False,
        check=False,
    )
    if img.returncode != 0:
        return True, True, False, f"Docker image '{docker_image}' not built locally."
    return True, True, True, info.stdout.decode("utf-8", errors="replace").strip()


def run_in_docker(
    payload: dict[str, Any],
    *,
    docker_image: str,
    candidate_id: str = "docker_job",
    timeout_s: float = 5.0,
    memory_mb: int = 256,
) -> SandboxExecutionResult:
    """Execute a runner payload inside a hardened rootless read-only Docker container.

    Fails closed with `DOCKER_UNAVAILABLE` if the daemon or image is missing — never
    silently downgrades to subprocess.
    """
    t0 = time.perf_counter()
    docker_bin = shutil.which("docker")
    cli_ok, daemon_ok, img_ok, detail = check_docker_status(docker_image)
    if docker_bin is None or not (cli_ok and daemon_ok and img_ok):
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SandboxExecutionResult(
            candidate_id=candidate_id,
            backend="docker",
            succeeded=False,
            wall_time_ms=elapsed_ms,
            error_code="DOCKER_UNAVAILABLE",
            error_message=f"Docker backend unavailable (fail-closed): {detail}",
        )

    cname = f"verievolve-sbx-{uuid.uuid4().hex[:12]}"
    argv = [
        docker_bin,
        "run",
        "--rm",
        "-i",
        "--name",
        cname,
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--memory={memory_mb}m",
        f"--memory-swap={memory_mb}m",
        "--cpus=1.0",
        "--pids-limit=32",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=16m",  # noqa: S108 - hardened ephemeral container tmpfs mount
        "--user",
        "65532:65532",
        docker_image,
    ]
    raw_in = json.dumps(payload).encode("utf-8")
    proc = subprocess.Popen(  # noqa: S603 - explicit list[str], zero shell=True
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        shell=False,
    )
    try:
        stdout_raw, stderr_raw = proc.communicate(input=raw_in, timeout=timeout_s + 2.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return _parse_runner_output(
            candidate_id=candidate_id,
            backend="docker",
            stdout_raw=stdout_raw[:MAX_STDOUT_BYTES],
            stderr_raw=stderr_raw[:MAX_STDERR_BYTES],
            exit_code=proc.returncode,
            wall_time_ms=elapsed_ms,
            peak_memory_mb=None,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(  # noqa: S603 - resolved docker binary, fixed list[str]
            [docker_bin, "kill", cname],
            capture_output=True,
            timeout=5.0,
            shell=False,
            check=False,
        )
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return SandboxExecutionResult(
            candidate_id=candidate_id,
            backend="docker",
            succeeded=False,
            exit_code=124,
            wall_time_ms=elapsed_ms,
            error_code="TIMEOUT",
            error_message=f"Docker container exceeded timeout ({timeout_s:.2f}s).",
        )


class _SandboxServerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    default_backend: SandboxBackend = "subprocess"
    docker_image: str = "verievolve-sandbox:slim"
    timeout_s: float = Field(default=5.0, gt=0.0, le=60.0)
    memory_mb: int = Field(default=256, ge=64, le=512)


def create_sandbox_server(
    *,
    config: VeriEvolveConfig | None = None,
    default_backend: SandboxBackend | None = None,
) -> tuple[MCPServer, TelemetryRuntime]:
    """Construct the MCP v2 SandboxServer configured for zero-stdout diagnostics."""
    cfg = config or VeriEvolveConfig.from_env()
    opts = _SandboxServerOptions(
        default_backend=default_backend or cfg.sandbox_backend,
        docker_image=cfg.docker_image,
        timeout_s=min(cfg.sandbox_timeout_s, 60.0),
        memory_mb=min(cfg.sandbox_memory_mb, 512),
    )
    telemetry = TelemetryRuntime(
        service_name="verievolve-sandbox",
        span_log_path=cfg.span_log_path,
        event_log_path=cfg.jsonl_log_path,
        mirror_stderr=False,
    )
    mcp = MCPServer(
        name="verievolve-sandbox",
        title="VeriEvolve Dual-Backend Sandbox",
        instructions=(
            "Executes untrusted algorithm candidates behind mandatory AST allowlist validation "
            "and isolated subprocess or hardened Docker containment."
        ),
        version="0.1.0",
        log_level="ERROR",
    )

    @mcp.tool(
        name="check_ast_safety",
        title="Check AST Allowlist Safety",
        description="Validate Python candidate source against the strict AST allowlist gate.",
    )
    def check_ast_safety(source_code: str) -> ASTGateResult:
        with telemetry.tracer.start_as_current_span("mcp.check_ast_safety"):
            return validate_ast(source_code)

    @mcp.tool(
        name="execute_candidate",
        title="Execute Candidate in Sandbox",
        description=(
            "Run a candidate algorithm in subprocess or hardened Docker mode. "
            "Unconditionally enforces Layer 1 AST allowlist validation before spawning any worker."
        ),
    )
    def execute_candidate(
        source_code: str,
        track: TrackId,
        problem_instance: str = "default",
        candidate_id: str = "anon",
        backend: SandboxBackend | None = None,
        timeout_s: float = 5.0,
        memory_mb: int = 256,
        seed: int = 42,
    ) -> SandboxExecutionResult:
        _ = problem_instance
        bounded_timeout = max(0.5, min(float(timeout_s), 60.0))
        bounded_mem = max(64, min(int(memory_mb), 512))
        chosen_backend: SandboxBackend = backend or opts.default_backend

        with telemetry.tracer.start_as_current_span("mcp.execute_candidate") as span:
            span.set_attribute("track", track)
            span.set_attribute("backend", chosen_backend)

            # Layer 1 — Unconditional AST Static Gatekeeper (zero bypass parameters).
            gate = validate_ast(source_code)
            if not gate.passed:
                msg = "; ".join(f"[{v.rule}] L{v.line or 0}: {v.message}" for v in gate.violations)
                return SandboxExecutionResult(
                    candidate_id=candidate_id,
                    backend=chosen_backend,
                    succeeded=False,
                    wall_time_ms=0.0,
                    error_code="AST_REJECTED",
                    error_message=msg,
                )

            payload: dict[str, Any] = {
                "mode": "eval_candidate",
                "track": track,
                "source_code": source_code,
            }
            if track == "bin_packing":
                suite = generate_workload_suite(seed=seed, capacity=100.0, num_items=128)
                payload["capacity"] = 100.0
                payload["workloads"] = suite

            if chosen_backend == "docker":
                return run_in_docker(
                    payload,
                    docker_image=opts.docker_image,
                    candidate_id=candidate_id,
                    timeout_s=bounded_timeout,
                    memory_mb=bounded_mem,
                )
            return run_in_subprocess(
                payload,
                candidate_id=candidate_id,
                timeout_s=bounded_timeout,
                memory_mb=bounded_mem,
            )

    @mcp.tool(
        name="get_sandbox_health",
        title="Get Sandbox Health",
        description="Inspect active sandbox backend, Win32 Job Object support, and Docker status.",
    )
    def get_sandbox_health() -> SandboxHealthStatus:
        cli_ok, daemon_ok, img_ok, detail = check_docker_status(opts.docker_image)
        return SandboxHealthStatus(
            default_backend=opts.default_backend,
            win32_job_object_supported=(sys.platform == "win32"),
            docker_cli_available=cli_ok,
            docker_daemon_reachable=daemon_ok,
            docker_image=opts.docker_image,
            docker_image_present=img_ok,
            runner_script_exists=RUNNER_PATH.is_file(),
            detail=detail,
        )

    return mcp, telemetry


def _parse_cli_backend(argv: list[str]) -> SandboxBackend | None:
    for arg in argv:
        if arg.startswith("--sandbox="):
            val = arg.split("=", 1)[1].strip()
            if val in {"subprocess", "docker"}:
                return val  # type: ignore[return-value]
            raise ValueError(f"Unsupported --sandbox value: {val!r}")
    return None


def main() -> None:
    backend = _parse_cli_backend(sys.argv[1:])
    server, telemetry = create_sandbox_server(default_backend=backend)
    try:
        server.run(transport="stdio")
    finally:
        telemetry.shutdown()


if __name__ == "__main__":
    main()
