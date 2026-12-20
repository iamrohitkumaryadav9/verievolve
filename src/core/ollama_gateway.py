"""Offline loopback-only Ollama gateway with Semaphore(1) + SQLite WAL lease lock."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.core.config import DEFAULT_DEV_MODEL, DEFAULT_OLLAMA_URL
from src.core.db import init_db
from src.core.telemetry import TelemetryRuntime

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class OllamaGatewayError(RuntimeError):
    """Raised on Ollama gateway policy violations, lease timeouts, or transport errors."""


class OllamaResponse(BaseModel):
    """Typed local Ollama generation result with token & latency telemetry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str
    response_text: str
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    duration_ms: float = Field(ge=0.0)
    done: bool = True
    seed: int = 0
    owner_id: str = ""


@dataclass
class ConcurrencyMetrics:
    """Live concurrency counters used for telemetry and verification assertions."""

    active_calls: int = 0
    max_observed_concurrency: int = 0
    total_calls: int = 0
    total_retries: int = 0
    lease_takeovers: int = 0
    total_tokens_in: int = 0
    total_tokens_out: int = 0


def _validate_loopback_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or parsed.hostname not in _LOOPBACK_HOSTS:
        raise OllamaGatewayError(
            f"Refusing non-loopback Ollama endpoint '{url}'. Paid/remote APIs are forbidden."
        )
    return url.rstrip("/")


class SQLiteLeaseLock:
    """Cross-process Windows-safe atomic lease lock backed by SQLite WAL `BEGIN IMMEDIATE`."""

    def __init__(
        self,
        db_path: Path,
        *,
        owner_id: str | None = None,
        ttl_s: float = 120.0,
        poll_interval_s: float = 0.05,
    ) -> None:
        self._db_path = db_path
        self.owner_id = owner_id or f"lease_{uuid.uuid4().hex[:10]}"
        self.ttl_s = max(0.5, ttl_s)
        self.poll_interval_s = max(0.01, poll_interval_s)
        init_db(db_path).close()

    def try_acquire(self, *, now_epoch: float | None = None) -> tuple[bool, bool]:
        """Attempt one atomic lease acquisition; returns `(acquired, took_over_stale)`."""
        now = now_epoch if now_epoch is not None else time.time()
        expires = now + self.ttl_s
        conn = init_db(self._db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            row = conn.execute(
                "SELECT holder_id, expires_at_epoch FROM ollama_lease WHERE lease_id = 1;"
            ).fetchone()
            holder: str | None = str(row["holder_id"]) if row and row["holder_id"] else None
            exp_existing = float(row["expires_at_epoch"]) if row else 0.0
            if holder is None or exp_existing <= now:
                stale_takeover = holder is not None and exp_existing <= now
                conn.execute(
                    """
                    UPDATE ollama_lease
                    SET holder_id = ?, acquired_at_epoch = ?, expires_at_epoch = ?
                    WHERE lease_id = 1;
                    """,
                    (self.owner_id, now, expires),
                )
                conn.execute("COMMIT;")
                return True, stale_takeover
            conn.execute("ROLLBACK;")
            return False, False
        except sqlite3.Error:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            return False, False
        finally:
            conn.close()

    def release(self) -> None:
        """Release the lease exclusively if still owned by this holder."""
        conn = init_db(self._db_path)
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                UPDATE ollama_lease
                SET holder_id = NULL, acquired_at_epoch = 0.0, expires_at_epoch = 0.0
                WHERE lease_id = 1 AND holder_id = ?;
                """,
                (self.owner_id,),
            )
            conn.execute("COMMIT;")
        except sqlite3.Error:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
        finally:
            conn.close()

    async def acquire(self, *, wait_timeout_s: float = 180.0) -> bool:
        """Wait until atomic lease is acquired; returns True if stale lease was taken over."""
        deadline = time.monotonic() + wait_timeout_s
        while True:
            acquired, took_over = self.try_acquire()
            if acquired:
                return took_over
            if time.monotonic() >= deadline:
                raise OllamaGatewayError(
                    f"Timed out waiting {wait_timeout_s:.1f}s for SQLite Ollama lease."
                )
            await asyncio.sleep(self.poll_interval_s)


class OllamaGateway:
    """Single-model offline inference gatekeeper enforcing strict concurrency == 1."""

    def __init__(
        self,
        *,
        db_path: Path,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_DEV_MODEL,
        num_ctx: int = 4096,
        num_predict: int = 640,
        timeout_s: float = 120.0,
        lease_ttl_s: float = 150.0,
        max_retries: int = 2,
        backoff_base_s: float = 0.35,
        transport: httpx.AsyncBaseTransport | None = None,
        telemetry: TelemetryRuntime | None = None,
        owner_id: str | None = None,
    ) -> None:
        self.base_url = _validate_loopback_url(base_url)
        self.model = model
        self.num_ctx = max(512, min(num_ctx, 8192))
        self.num_predict = max(64, min(num_predict, 1024))
        self.timeout_s = max(1.0, timeout_s)
        self.max_retries = max(0, max_retries)
        self.backoff_base_s = max(0.05, backoff_base_s)
        self._transport = transport
        self._telemetry = telemetry
        self._semaphore = asyncio.Semaphore(1)
        self._lease = SQLiteLeaseLock(db_path, owner_id=owner_id, ttl_s=lease_ttl_s)
        self.metrics = ConcurrencyMetrics()

    @property
    def owner_id(self) -> str:
        return self._lease.owner_id

    async def generate(
        self,
        *,
        prompt: str,
        system: str = "",
        json_mode: bool = True,
        temperature: float = 0.2,
        seed: int = 42,
        num_predict: int | None = None,
        run_id: str = "ollama",
        agent_name: str = "mutator_a2a",
    ) -> OllamaResponse:
        """Issue one strictly serialized request to local Ollama with bounded retries."""
        bounded_predict = (
            max(64, min(int(num_predict), 1024)) if num_predict is not None else self.num_predict
        )
        body: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "num_ctx": self.num_ctx,
                "num_predict": bounded_predict,
                "temperature": temperature,
                "seed": seed,
            },
        }
        if json_mode:
            body["format"] = "json"

        async with self._semaphore:
            took_over = await self._lease.acquire(wait_timeout_s=self.timeout_s + 30.0)
            if took_over:
                self.metrics.lease_takeovers += 1
            self.metrics.active_calls += 1
            self.metrics.max_observed_concurrency = max(
                self.metrics.max_observed_concurrency, self.metrics.active_calls
            )
            self.metrics.total_calls += 1
            t0 = time.perf_counter()
            try:
                raw_json = await self._post_with_retry(body)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                resp_text = str(raw_json.get("response", ""))
                raw_in = raw_json.get("prompt_eval_count")
                raw_out = raw_json.get("eval_count")
                tokens_in = int(raw_in) if isinstance(raw_in, (int, float)) else 0
                tokens_out = int(raw_out) if isinstance(raw_out, (int, float)) else 0
                self.metrics.total_tokens_in += max(0, tokens_in)
                self.metrics.total_tokens_out += max(0, tokens_out)
                done = bool(raw_json.get("done", True))
                out = OllamaResponse(
                    model=str(raw_json.get("model", self.model)),
                    response_text=resp_text,
                    tokens_in=max(0, tokens_in),
                    tokens_out=max(0, tokens_out),
                    duration_ms=elapsed_ms,
                    done=done,
                    seed=seed,
                    owner_id=self._lease.owner_id,
                )
                if self._telemetry is not None:
                    with self._telemetry.tracer.start_as_current_span("ollama.generate") as span:
                        span.set_attribute("ollama.model", out.model)
                        span.set_attribute("ollama.tokens_in", out.tokens_in)
                        span.set_attribute("ollama.tokens_out", out.tokens_out)
                        span.set_attribute("ollama.duration_ms", out.duration_ms)
                        self._telemetry.emit_event(
                            run_id=run_id,
                            event_type="llm_call_completed",
                            agent_name=agent_name,
                            duration_ms=out.duration_ms,
                            tokens_in=out.tokens_in,
                            tokens_out=out.tokens_out,
                            payload={"model": out.model, "seed": seed, "json_mode": json_mode},
                        )
                return out
            finally:
                self.metrics.active_calls -= 1
                self._lease.release()

    async def _post_with_retry(self, body: dict[str, object]) -> dict[str, object]:
        last_err: Exception | None = None
        url = f"{self.base_url}/api/generate"
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=httpx.Timeout(self.timeout_s),
        ) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = await client.post(url, json=body)
                    if resp.status_code >= 500:
                        raise httpx.HTTPStatusError(
                            f"Ollama server returned {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    if resp.status_code >= 400:
                        raise OllamaGatewayError(
                            f"Ollama rejected request ({resp.status_code}): {resp.text[:300]}"
                        )
                    data = json.loads(resp.text)
                    if not isinstance(data, dict):
                        raise OllamaGatewayError("Ollama response payload was not a JSON object.")
                    return data
                except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                    last_err = exc
                    if attempt >= self.max_retries:
                        break
                    self.metrics.total_retries += 1
                    await asyncio.sleep(self.backoff_base_s * (2**attempt))
        raise OllamaGatewayError(
            f"Ollama request to {url} failed after {self.max_retries + 1} attempts: {last_err}"
        )


async def probe_ollama_model(
    *,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_DEV_MODEL,
    timeout_s: float = 2.0,
) -> bool:
    """Return True if local loopback Ollama is reachable and lists `model`."""
    try:
        safe_url = _validate_loopback_url(base_url)
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout_s)) as client:
            resp = await client.get(f"{safe_url}/api/tags")
            if resp.status_code != 200:
                return False
            data = resp.json()
            models = data.get("models", []) if isinstance(data, dict) else []
            names = {str(m.get("name", "")) for m in models if isinstance(m, dict)}
            return model in names
    except (OllamaGatewayError, httpx.HTTPError, ValueError):
        return False
