"""Shared A2A v1.4 helpers, resilient client, pooled MCP stdio client, and mesh launcher."""

from __future__ import annotations

import asyncio
import json
import os
import random
import socket
import sys
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")

import httpx
import uvicorn
from a2a.client import ClientConfig, create_client
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import TaskUpdater
from a2a.types import a2a_pb2
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from fastapi import FastAPI
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from pydantic import BaseModel, ConfigDict

from src.agents.task_store import SQLiteTaskStore
from src.core.telemetry import TelemetryRuntime

A2A_RPC_PATH = "/rpc"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class A2ARequestEnvelope(BaseModel):
    """Typed envelope carried inside A2A Message text parts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    skill: str
    payload: dict[str, object]
    context_id: str = "default"
    parent_task_id: str | None = None
    idempotency_key: str | None = None


class A2AClientResponse(BaseModel):
    """Normalized result extracted from a completed/failed A2A Task."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    context_id: str
    state: str
    succeeded: bool
    payload: dict[str, object]


class A2ATransportError(RuntimeError):
    """Raised when an A2A JSON-RPC call fails after exhausting retries."""


def find_free_loopback_port() -> int:
    """Bind an ephemeral loopback TCP socket to reserve a free local port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def assert_loopback_host(host: str) -> str:
    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"A2A agents must bind to loopback only; got '{host}'.")
    return host


def build_agent_card(
    *,
    name: str,
    description: str,
    host: str,
    port: int,
    skills: list[a2a_pb2.AgentSkill],
    version: str = "0.1.0",
) -> a2a_pb2.AgentCard:
    """Build an `a2a-sdk==1.4.1` Protobuf AgentCard exposing JSONRPC v1.0."""
    safe_host = assert_loopback_host(host)
    rpc_url = f"http://{safe_host}:{port}{A2A_RPC_PATH}"
    return a2a_pb2.AgentCard(
        name=name,
        description=description,
        version=version,
        supported_interfaces=[
            a2a_pb2.AgentInterface(
                url=rpc_url,
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],
        capabilities=a2a_pb2.AgentCapabilities(
            streaming=False,
            push_notifications=False,
            extended_agent_card=False,
        ),
        default_input_modes=["application/json", "text/plain"],
        default_output_modes=["application/json", "text/plain"],
        skills=skills,
    )


def make_a2a_fastapi_app(
    *,
    agent_card: a2a_pb2.AgentCard,
    executor: AgentExecutor,
    task_store: SQLiteTaskStore,
) -> FastAPI:
    """Mount A2A well-known Agent Card + JSON-RPC routes on a FastAPI app."""
    app = FastAPI(title=agent_card.name, version=agent_card.version)
    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=task_store,
        agent_card=agent_card,
    )
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(
            agent_card=agent_card,
            card_url=AGENT_CARD_WELL_KNOWN_PATH,
        ),
        jsonrpc_routes=create_jsonrpc_routes(
            request_handler=handler,
            rpc_url=A2A_RPC_PATH,
        ),
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "agent": agent_card.name}

    return app


def extract_request_envelope(context: RequestContext) -> A2ARequestEnvelope:
    """Parse JSON `A2ARequestEnvelope` from an incoming A2A `RequestContext`."""
    raw = context.get_user_input().strip()
    if not raw:
        raise ValueError("Empty A2A message payload.")
    return A2ARequestEnvelope.model_validate_json(raw)


def _emit_transition(
    telemetry: TelemetryRuntime | None,
    *,
    agent_name: str,
    run_id: str,
    task_id: str,
    state_name: str,
    skill: str | None = None,
) -> None:
    if telemetry is None:
        return
    telemetry.emit_event(
        run_id=run_id,
        event_type="a2a_task_transition",
        agent_name=agent_name,
        payload={"task_id": task_id, "state": state_name, "skill": skill or ""},
    )


async def begin_task_work(
    context: RequestContext,
    event_queue: EventQueue,
    *,
    agent_name: str,
    telemetry: TelemetryRuntime | None = None,
    run_id: str = "a2a",
    skill: str | None = None,
) -> TaskUpdater:
    """Transition task explicitly: TASK_STATE_SUBMITTED -> TASK_STATE_WORKING."""
    task_id = context.task_id or f"task_{uuid.uuid4().hex[:12]}"
    context_id = context.context_id or run_id
    updater = TaskUpdater(
        event_queue=event_queue,
        task_id=task_id,
        context_id=context_id,
    )
    if context.current_task is None:
        # a2a-sdk 1.4.1 requires enqueueing a Task object before TaskStatusUpdateEvent.
        initial_task = a2a_pb2.Task(
            id=task_id,
            context_id=context_id,
            status=a2a_pb2.TaskStatus(state=a2a_pb2.TASK_STATE_SUBMITTED),
            history=[context.message] if context.message is not None else [],
        )
        await event_queue.enqueue_event(initial_task)
        _emit_transition(
            telemetry,
            agent_name=agent_name,
            run_id=run_id,
            task_id=updater.task_id,
            state_name="TASK_STATE_SUBMITTED",
            skill=skill,
        )
    await updater.start_work()
    _emit_transition(
        telemetry,
        agent_name=agent_name,
        run_id=run_id,
        task_id=updater.task_id,
        state_name="TASK_STATE_WORKING",
        skill=skill,
    )
    return updater


async def complete_with_json(
    updater: TaskUpdater,
    payload: dict[str, object],
    *,
    agent_name: str,
    artifact_name: str = "result",
    telemetry: TelemetryRuntime | None = None,
    run_id: str = "a2a",
    skill: str | None = None,
) -> None:
    """Attach JSON artifact and transition task to TASK_STATE_COMPLETED."""
    text = json.dumps(payload)
    await updater.add_artifact(
        parts=[a2a_pb2.Part(text=text, media_type="application/json")],
        name=artifact_name,
    )
    await updater.complete(message=updater.new_agent_message([a2a_pb2.Part(text=text)]))
    _emit_transition(
        telemetry,
        agent_name=agent_name,
        run_id=run_id,
        task_id=updater.task_id,
        state_name="TASK_STATE_COMPLETED",
        skill=skill,
    )


async def fail_with_json(
    updater: TaskUpdater,
    error_payload: dict[str, object],
    *,
    agent_name: str,
    telemetry: TelemetryRuntime | None = None,
    run_id: str = "a2a",
    skill: str | None = None,
) -> None:
    """Attach structured JSON error and transition task to TASK_STATE_FAILED."""
    text = json.dumps(error_payload)
    await updater.failed(message=updater.new_agent_message([a2a_pb2.Part(text=text)]))
    _emit_transition(
        telemetry,
        agent_name=agent_name,
        run_id=run_id,
        task_id=updater.task_id,
        state_name="TASK_STATE_FAILED",
        skill=skill,
    )


def _extract_payload_from_task(task: a2a_pb2.Task) -> dict[str, object]:
    for artifact in reversed(task.artifacts):
        for part in artifact.parts:
            if part.text:
                try:
                    parsed = json.loads(part.text)
                    if isinstance(parsed, dict):
                        return dict(parsed)
                except json.JSONDecodeError:
                    return {"text": part.text}
    if task.status.message.parts:
        for part in task.status.message.parts:
            if part.text:
                try:
                    parsed = json.loads(part.text)
                    if isinstance(parsed, dict):
                        return dict(parsed)
                except json.JSONDecodeError:
                    return {"text": part.text}
    return {}


async def send_a2a_skill(
    *,
    base_url: str,
    skill: str,
    payload: dict[str, object],
    context_id: str,
    idempotency_key: str | None = None,
    parent_task_id: str | None = None,
    timeout_s: float = 120.0,
    max_retries: int = 3,
    backoff_base_s: float = 0.25,
) -> A2AClientResponse:
    """Send an A2A JSON-RPC skill invocation with capped exponential backoff + jitter."""
    envelope = A2ARequestEnvelope(
        skill=skill,
        payload=payload,
        context_id=context_id,
        parent_task_id=parent_task_id,
        idempotency_key=idempotency_key or f"idem_{uuid.uuid4().hex[:12]}",
    )
    msg = a2a_pb2.Message(
        message_id=f"msg_{uuid.uuid4().hex[:12]}",
        context_id=context_id,
        role=a2a_pb2.ROLE_USER,
        parts=[a2a_pb2.Part(text=envelope.model_dump_json(), media_type="application/json")],
    )
    req = a2a_pb2.SendMessageRequest(message=msg)
    jitter_rng = random.Random(hash((base_url, skill, context_id)) & 0xFFFFFFFF)  # noqa: S311

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s)) as http_client:
                cfg = ClientConfig(
                    streaming=False,
                    httpx_client=http_client,
                    supported_protocol_bindings=["JSONRPC"],
                )
                client = await create_client(base_url.rstrip("/"), client_config=cfg)
                try:
                    final_task: a2a_pb2.Task | None = None
                    final_msg: a2a_pb2.Message | None = None
                    async for event in client.send_message(req):
                        if event.HasField("task"):
                            final_task = event.task
                        elif event.HasField("message"):
                            final_msg = event.message
                    if final_task is not None:
                        state_name = a2a_pb2.TaskState.Name(final_task.status.state)
                        return A2AClientResponse(
                            task_id=final_task.id,
                            context_id=final_task.context_id,
                            state=state_name,
                            succeeded=(final_task.status.state == a2a_pb2.TASK_STATE_COMPLETED),
                            payload=_extract_payload_from_task(final_task),
                        )
                    if final_msg is not None:
                        text = final_msg.parts[0].text if final_msg.parts else "{}"
                        data = json.loads(text)
                        return A2AClientResponse(
                            task_id=final_msg.task_id or "",
                            context_id=final_msg.context_id or context_id,
                            state="TASK_STATE_COMPLETED",
                            succeeded=True,
                            payload=dict(data) if isinstance(data, dict) else {"value": data},
                        )
                    raise A2ATransportError(f"Empty response stream from {base_url}/{skill}.")
                finally:
                    await client.close()
        except (httpx.HTTPError, OSError, TimeoutError, A2ATransportError) as exc:
            last_exc = exc
            if attempt >= max_retries - 1:
                break
            delay = min(4.0, backoff_base_s * (2**attempt)) + jitter_rng.uniform(0.0, 0.1)
            await asyncio.sleep(delay)
    raise A2ATransportError(
        f"A2A call '{skill}' to {base_url} failed after {max_retries} attempts: {last_exc}"
    )


@contextmanager
def _disabled_signals() -> Generator[None, None, None]:
    yield


class _MCPServerWorker:
    """Owns one stdio MCP session inside a single task so anyio cancel scopes match cleanly."""

    def __init__(self, params: StdioServerParameters) -> None:
        self._params = params
        self._queue: asyncio.Queue[
            tuple[str, dict[str, Any], asyncio.Future[dict[str, object]]] | None
        ] = asyncio.Queue()
        self._ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._task: asyncio.Task[None] = asyncio.create_task(self._run())

    async def _run(self) -> None:
        try:
            async with (
                stdio_client(self._params) as (read, write),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                if not self._ready.done():
                    self._ready.set_result(None)
                while True:
                    item = await self._queue.get()
                    if item is None:
                        break
                    tool_name, arguments, fut = item
                    try:
                        result = await session.call_tool(tool_name, arguments)
                        sc = getattr(result, "structured_content", None)
                        if isinstance(sc, dict):
                            fut.set_result(dict(sc))
                        else:
                            content = getattr(result, "content", [])
                            if content and getattr(content[0], "text", None):
                                parsed = json.loads(content[0].text)
                                fut.set_result(
                                    dict(parsed) if isinstance(parsed, dict) else {"items": parsed}
                                )
                            else:
                                fut.set_result({})
                    except Exception as exc:
                        if not fut.done():
                            fut.set_exception(exc)
        except Exception as exc:
            if not self._ready.done():
                self._ready.set_exception(exc)
            raise

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, object]:
        await self._ready
        fut: asyncio.Future[dict[str, object]] = asyncio.get_running_loop().create_future()
        await self._queue.put((tool_name, arguments, fut))
        return await fut

    async def close(self) -> None:
        if not self._task.done():
            await self._queue.put(None)
            await asyncio.gather(self._task, return_exceptions=True)


class MCPClientPool:
    """Persistent pooled `mcp.client.stdio` sessions avoiding per-call process respawns."""

    def __init__(self, *, workspace_root: Path, db_path: Path | None = None) -> None:
        self._workspace_root = workspace_root
        self._db_path = db_path
        self._workers: dict[str, _MCPServerWorker] = {}
        self._init_lock = asyncio.Lock()

    def _module_for_server(self, server_name: str) -> tuple[str, list[str]]:
        if server_name == "verifier":
            return ("src.mcp_servers.verifier_server", [])
        if server_name == "sandbox":
            return ("src.mcp_servers.sandbox_server", ["--sandbox=subprocess"])
        if server_name == "archive":
            return ("src.mcp_servers.archive_app_server", [])
        raise ValueError(f"Unknown pooled MCP server: '{server_name}'.")

    async def _ensure_worker(self, server_name: str) -> _MCPServerWorker:
        async with self._init_lock:
            existing = self._workers.get(server_name)
            if existing is not None:
                return existing
            module_name, extra_args = self._module_for_server(server_name)
            env = {
                "PYTHONPATH": str(self._workspace_root),
                "PYTHONUNBUFFERED": "1",
                "PYTHONIOENCODING": "utf-8",
            }
            if self._db_path is not None:
                env["VERIEVOLVE_DB_PATH"] = str(self._db_path)
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", module_name, *extra_args],
                env=env,
                cwd=str(self._workspace_root),
            )
            worker = _MCPServerWorker(params)
            self._workers[server_name] = worker
            return worker

    async def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, object]:
        """Invoke an MCP tool over the pooled stdio session with serialized access."""
        worker = await self._ensure_worker(server_name)
        return await worker.call_tool(tool_name, arguments)

    async def close(self) -> None:
        async with self._init_lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            await worker.close()


class InProcessMeshHandle:
    """Lifecycle handle running multiple uvicorn A2A servers via asyncio.gather."""

    def __init__(self, servers: dict[str, tuple[uvicorn.Server, int]]) -> None:
        self._servers = servers
        self._tasks: list[asyncio.Task[None]] = []
        self.urls: dict[str, str] = {
            name: f"http://127.0.0.1:{port}" for name, (_srv, port) in servers.items()
        }

    async def start(self, *, ready_timeout_s: float = 15.0) -> None:
        for srv, _port in self._servers.values():
            # Disable per-server signal handlers so 4 servers coexist on Windows.
            srv.capture_signals = _disabled_signals  # type: ignore[method-assign]
            self._tasks.append(asyncio.create_task(srv.serve()))

        async with httpx.AsyncClient(timeout=httpx.Timeout(1.0)) as client:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + ready_timeout_s
            while True:
                all_ready = True
                for url in self.urls.values():
                    try:
                        r = await client.get(f"{url}/healthz")
                        if r.status_code != 200:
                            all_ready = False
                    except httpx.HTTPError:
                        all_ready = False
                if all_ready:
                    return
                if loop.time() >= deadline:
                    raise TimeoutError("Timed out waiting for in-process A2A mesh readiness.")
                await asyncio.sleep(0.05)

    async def stop(self) -> None:
        for srv, _port in self._servers.values():
            srv.should_exit = True
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks.clear()


def build_uvicorn_server(app: FastAPI, *, host: str = "127.0.0.1", port: int) -> uvicorn.Server:
    safe_host = assert_loopback_host(host)
    config = uvicorn.Config(
        app=app,
        host=safe_host,
        port=port,
        log_level="error",
        access_log=False,
    )
    return uvicorn.Server(config)


def get_env_port(env_name: str, default_port: int) -> int:
    raw = os.environ.get(env_name)
    if not raw:
        return default_port
    return max(1024, min(int(raw), 65535))
