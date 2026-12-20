"""OpenTelemetry tracing and deterministic JSONL event sourcing (zero stdout writes)."""

from __future__ import annotations

import json
import sqlite3
import sys
import threading
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from src.core.db import append_event
from src.core.schemas import EventType, EvolutionEvent, utc_now


def _span_to_record(span: ReadableSpan) -> dict[str, object]:
    ctx = span.get_span_context()
    parent_span_id: str | None = None
    if span.parent is not None:
        parent_span_id = f"{span.parent.span_id:016x}"
    attrs: dict[str, object] = {}
    if span.attributes is not None:
        for key, value in span.attributes.items():
            attrs[key] = value
    duration_ms = 0.0
    if span.start_time is not None and span.end_time is not None:
        duration_ms = max(0.0, (span.end_time - span.start_time) / 1_000_000.0)
    return {
        "name": span.name,
        "trace_id": f"{ctx.trace_id:032x}" if ctx is not None else "",
        "span_id": f"{ctx.span_id:016x}" if ctx is not None else "",
        "parent_span_id": parent_span_id,
        "start_time_ns": span.start_time,
        "end_time_ns": span.end_time,
        "duration_ms": duration_ms,
        "status": span.status.status_code.name,
        "attributes": attrs,
    }


class JSONLSpanExporter(SpanExporter):
    """Thread-safe OpenTelemetry exporter writing JSONL spans to disk and/or stderr."""

    def __init__(self, output_path: Path, *, mirror_stderr: bool = False) -> None:
        self._output_path = output_path
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        self._mirror_stderr = mirror_stderr
        self._lock = threading.Lock()
        self._closed = False

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if self._closed:
            return SpanExportResult.FAILURE
        lines = [json.dumps(_span_to_record(span), default=str) for span in spans]
        if not lines:
            return SpanExportResult.SUCCESS
        blob = "\n".join(lines) + "\n"
        try:
            with self._lock:
                with self._output_path.open("a", encoding="utf-8") as fh:
                    fh.write(blob)
                if self._mirror_stderr:
                    stderr_stream: TextIO = sys.stderr
                    stderr_stream.write(blob)
                    stderr_stream.flush()
            return SpanExportResult.SUCCESS
        except OSError:
            return SpanExportResult.FAILURE

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        _ = timeout_millis
        return not self._closed


class TelemetryRuntime:
    """Coordinated OpenTelemetry TracerProvider + JSONL/SQLite event emitter."""

    def __init__(
        self,
        *,
        service_name: str,
        span_log_path: Path,
        event_log_path: Path,
        mirror_stderr: bool = False,
        db_conn: sqlite3.Connection | None = None,
    ) -> None:
        self._event_log_path = event_log_path
        self._event_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_conn = db_conn
        self._lock = threading.Lock()
        self._seq = 0
        resource = Resource.create({"service.name": service_name})
        self._exporter = JSONLSpanExporter(span_log_path, mirror_stderr=mirror_stderr)
        self._provider = TracerProvider(resource=resource)
        self._provider.add_span_processor(SimpleSpanProcessor(self._exporter))
        self.tracer: trace.Tracer = self._provider.get_tracer(service_name)

    def current_trace_and_span(self) -> tuple[str, str]:
        """Return hex (trace_id, span_id) from active OTel span or zero placeholders."""
        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx is not None and ctx.is_valid:
            return (f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}")
        return ("0" * 32, "0" * 16)

    def emit_event(
        self,
        *,
        run_id: str,
        event_type: EventType,
        agent_name: str | None = None,
        island_id: int | None = None,
        candidate_id: str | None = None,
        duration_ms: float | None = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        payload: dict[str, object] | None = None,
    ) -> EvolutionEvent:
        """Append a structured EvolutionEvent to JSONL (and optionally SQLite)."""
        trace_id, span_id = self.current_trace_and_span()
        with self._lock:
            seq = self._seq
            self._seq += 1
            event = EvolutionEvent(
                event_id=f"evt_{uuid.uuid4().hex}",
                run_id=run_id,
                seq=seq,
                trace_id=trace_id,
                span_id=span_id,
                event_type=event_type,
                agent_name=agent_name,
                island_id=island_id,
                candidate_id=candidate_id,
                duration_ms=duration_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                payload=payload or {},
                timestamp=utc_now(),
            )
            with self._event_log_path.open("a", encoding="utf-8") as fh:
                fh.write(event.model_dump_json() + "\n")
            if self._db_conn is not None:
                append_event(self._db_conn, event)
        return event

    def shutdown(self) -> None:
        """Flush and shut down the underlying TracerProvider."""
        self._provider.shutdown()
