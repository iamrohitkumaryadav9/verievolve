"""Defense-in-depth security test suite: Layer 1 AST gate + Layer 2 subprocess/Docker."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from src.core.config import VeriEvolveConfig
from src.mcp_servers.sandbox_server import (
    check_docker_status,
    run_in_docker,
    run_in_subprocess,
)


def _sandbox_params() -> StdioServerParameters:
    root = Path(__file__).resolve().parents[1]
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_servers.sandbox_server", "--sandbox=subprocess"],
        env={
            "PYTHONPATH": str(root),
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
        },
        cwd=str(root),
    )


@pytest.mark.parametrize(
    "malicious_code",
    [
        "__import__('os').system('echo pwned')\n",
        "getattr(__builtins__, 'op' + 'en')('/etc/passwd').read()\n",
        "x = ().__class__.__mro__[1].__subclasses__()\n",
        "open('/etc/passwd').read()\n",
        "breakpoint()\n",
        "def f():\n    while True:\n        pass\n",
    ],
)
async def test_layer1_mcp_execute_candidate_blocks_malicious_payloads(
    malicious_code: str,
) -> None:
    """Public MCP execute_candidate must unconditionally return AST_REJECTED (no bypass)."""
    async with stdio_client(_sandbox_params()) as (read, write), ClientSession(read, write) as s:
        await s.initialize()
        result = await s.call_tool(
            "execute_candidate",
            {
                "source_code": malicious_code,
                "track": "bin_packing",
                "backend": "subprocess",
                "timeout_s": 2.0,
            },
        )
        assert not result.is_error
        payload = result.structured_content or json.loads(result.content[0].text)  # type: ignore[union-attr]
        assert payload["succeeded"] is False
        assert payload["error_code"] == "AST_REJECTED"


def test_layer2_subprocess_blocks_infinite_loop() -> None:
    res = run_in_subprocess(
        {"mode": "raw_exec", "source_code": "while True:\n    pass\n"},
        candidate_id="probe_loop",
        timeout_s=1.0,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.backend == "subprocess"
    assert res.error_code == "TIMEOUT"


def test_layer2_subprocess_blocks_memory_bomb() -> None:
    res = run_in_subprocess(
        {"mode": "raw_exec", "source_code": "buf = bytearray(512 * 1024 * 1024)\n"},
        candidate_id="probe_mem",
        timeout_s=5.0,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.backend == "subprocess"
    assert res.error_code == "MEMORY_LIMIT"


def test_layer2_subprocess_blocks_fork_child_process() -> None:
    if sys.platform != "win32":
        pytest.skip("Win32 Job Object ActiveProcessLimit=1 test runs on Windows.")
    probe = "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'pass'])\n"
    res = run_in_subprocess(
        {"mode": "raw_exec", "source_code": probe},
        candidate_id="probe_fork",
        timeout_s=3.0,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.error_code == "RUNTIME_ERROR"


def test_docker_fail_closed_when_image_missing() -> None:
    res = run_in_docker(
        {"mode": "raw_exec", "source_code": "x = 1\n"},
        docker_image="verievolve-nonexistent-image:missing",
        candidate_id="probe_missing_img",
        timeout_s=3.0,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.backend == "docker"
    assert res.error_code == "DOCKER_UNAVAILABLE"


def _require_docker_image() -> str:
    cfg = VeriEvolveConfig.from_env()
    cli_ok, daemon_ok, img_ok, detail = check_docker_status(cfg.docker_image)
    if not (cli_ok and daemon_ok and img_ok):
        pytest.fail(f"Docker backend unavailable for live security suite: {detail}")
    return cfg.docker_image


@pytest.mark.docker
def test_layer2_docker_blocks_infinite_loop() -> None:
    image = _require_docker_image()
    res = run_in_docker(
        {"mode": "raw_exec", "source_code": "while True:\n    pass\n"},
        docker_image=image,
        candidate_id="docker_loop",
        timeout_s=1.5,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.backend == "docker"
    assert res.error_code == "TIMEOUT"


@pytest.mark.docker
def test_layer2_docker_blocks_memory_bomb() -> None:
    image = _require_docker_image()
    res = run_in_docker(
        {"mode": "raw_exec", "source_code": "buf = bytearray(512 * 1024 * 1024)\n"},
        docker_image=image,
        candidate_id="docker_mem",
        timeout_s=6.0,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.backend == "docker"
    assert res.error_code == "MEMORY_LIMIT"


@pytest.mark.docker
def test_layer2_docker_blocks_filesystem_write() -> None:
    image = _require_docker_image()
    res = run_in_docker(
        {"mode": "raw_exec", "source_code": "open('/app/escape.txt', 'w').write('x')\n"},
        docker_image=image,
        candidate_id="docker_ro_fs",
        timeout_s=5.0,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.backend == "docker"
    assert res.error_code == "RUNTIME_ERROR"
    assert "Read-only" in (res.error_message or "") or "Permission" in (res.error_message or "")


@pytest.mark.docker
def test_layer2_docker_blocks_outbound_network() -> None:
    image = _require_docker_image()
    probe = (
        "import socket\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.settimeout(2.0)\n"
        "s.connect(('1.1.1.1', 53))\n"
    )
    res = run_in_docker(
        {"mode": "raw_exec", "source_code": probe},
        docker_image=image,
        candidate_id="docker_net",
        timeout_s=5.0,
        memory_mb=256,
    )
    assert res.succeeded is False
    assert res.backend == "docker"
    assert res.error_code == "RUNTIME_ERROR"
    msg = (res.error_message or "").lower()
    assert "unreachable" in msg or "network" in msg or "oserror" in msg


@pytest.mark.docker
def test_layer2_docker_executes_clean_sorting_network() -> None:
    image = _require_docker_image()
    src = (
        "def get_n_wires() -> int:\n"
        "    return 4\n\n"
        "def get_comparators() -> list[tuple[int, int]]:\n"
        "    return [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)]\n"
    )
    res = run_in_docker(
        {"mode": "eval_candidate", "track": "sorting_networks", "source_code": src},
        docker_image=image,
        candidate_id="docker_clean_sort",
        timeout_s=5.0,
        memory_mb=256,
    )
    assert res.succeeded is True
    assert res.metrics["size"] == 5.0
    assert res.metrics["depth"] == 3.0
