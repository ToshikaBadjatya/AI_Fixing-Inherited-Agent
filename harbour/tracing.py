"""Span emission for Harbour.

Every span is written, one per line as JSON, to ``$HARBOUR_TRACE_FILE`` (default
``traces/otlp.jsonl``) in a flattened OpenTelemetry GenAI shape:

    {"trace_id", "span_id", "parent_span_id", "name", "start_ms", "end_ms",
     "attributes": {...}}

That file is the durable record and never needs a network. On top of it, spans
are optionally exported over OTLP/HTTP when the OpenTelemetry SDK is installed:

    OTEL_EXPORTER_OTLP_ENDPOINT   base URL of the contract collector (``/v1/traces`` is added)
    PHOENIX_COLLECTOR_ENDPOINT    base URL of a Phoenix server, e.g. http://localhost:6006
    HARBOUR_PHOENIX_PROJECT       Phoenix project name (default ``harbour``)
    HARBOUR_TRACE_CONTENT         records prompt and reply text and tool arguments on
                                  spans. On by default; set ``0`` to turn off (it holds customer data)
    HARBOUR_NOMINAL_PRICE         ``input,output`` USD per 1M tokens applied to models that have
                                  no verified price (local models); marked nominal on the span

Export is best effort: a missing SDK, an unreachable collector or a full disk
never fails a request.
"""

from __future__ import annotations

import atexit
import contextvars
import json
import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

DEFAULT_TRACE_FILE = "traces/otlp.jsonl"

_write_lock = threading.Lock()

_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "harbour_trace_id", default=None
)
_span_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "harbour_span_id", default=None
)
_case_id: contextvars.ContextVar[str] = contextvars.ContextVar(
    "harbour_case_id", default=""
)
_totals: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "harbour_case_totals", default=None
)

# USD per million tokens, keyed by the exact model id the provider returns.
# Mirrors contract_check/prices.yaml. A model that is not listed is unpriced.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini-2025-04-14": (0.40, 1.60),
    "gpt-5-mini-2025-08-07": (0.25, 2.00),
    # Local Ollama model, priced at a public hosted rate for Qwen3 8B (EXPERIMENT_LOG.md).
    "Qwen3:latest": (0.20, 0.20),
}


def trace_file() -> Path:
    """Absolute path of the JSONL trace sink for this process."""
    return Path(os.environ.get("HARBOUR_TRACE_FILE", DEFAULT_TRACE_FILE)).resolve()


def content_enabled() -> bool:
    """True when prompt, reply and tool-argument text may be put on spans."""
    return os.environ.get("HARBOUR_TRACE_CONTENT", "1") != "0"


def _new_id(width: int) -> str:
    return uuid.uuid4().hex[:width]


# --------------------------------------------------------------------------- #
# cost
# --------------------------------------------------------------------------- #


def price_call(model: str, input_tokens: int, output_tokens: int) -> tuple[float | None, bool]:
    """USD cost of one model call and whether the price is nominal.

    Returns ``(None, False)`` for a model with no verified price and no nominal
    price configured: unpriced, never free.
    """
    rates = MODEL_PRICES.get(model)
    nominal = False
    if rates is None:
        raw = os.environ.get("HARBOUR_NOMINAL_PRICE", "").strip()
        try:
            per_in, per_out = (float(x) for x in raw.split(","))
        except ValueError:
            return None, False
        rates, nominal = (per_in, per_out), True
    cost = (input_tokens * rates[0] + output_tokens * rates[1]) / 1_000_000.0
    return round(cost, 8), nominal


def _price(model: str, input_tokens: int, output_tokens: int) -> float:
    """Kept for callers of the old helper; unpriced models report 0.0."""
    cost, _ = price_call(model, input_tokens, output_tokens)
    return cost or 0.0


def add_usage(
    input_tokens: int, output_tokens: int, cost: float | None, cached_tokens: int = 0
) -> None:
    """Add one model call to the running totals of the current case."""
    totals = _totals.get()
    if totals is None:
        return
    totals["model_calls"] += 1
    totals["input_tokens"] += input_tokens
    totals["output_tokens"] += output_tokens
    totals["cached_input_tokens"] = totals.get("cached_input_tokens", 0) + cached_tokens
    if cost is not None:
        totals["cost_usd"] = round(totals["cost_usd"] + cost, 8)
        totals["priced_calls"] += 1


def note_total(key: str, value: Any) -> None:
    """Record an extra per-case figure (for example the attempt count) next to the usage totals."""
    totals = _totals.get()
    if totals is not None:
        totals[key] = value


def usage_totals() -> dict[str, Any]:
    """Totals for the current case: calls, tokens and cost."""
    totals = _totals.get() or {}
    return dict(totals)


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #


def current_trace_id() -> str:
    """Trace id for the calling context, minting one if the context is fresh."""
    tid = _trace_id.get()
    if tid is None:
        tid = _new_id(32)
        _trace_id.set(tid)
    return tid


def set_case_id(case_id: str) -> None:
    """Tag every span emitted from this context with a case id."""
    _case_id.set(case_id)
    _totals.set(
        {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "priced_calls": 0}
    )


def current_case_id() -> str:
    return _case_id.get()


def new_trace(trace_id: str | None = None) -> str:
    """Begin a new trace and return its id. Called once per case."""
    tid = trace_id or _new_id(32)
    _trace_id.set(tid)
    _span_id.set(None)
    return tid


# --------------------------------------------------------------------------- #
# sinks
# --------------------------------------------------------------------------- #


def _emit(record: dict[str, Any]) -> None:
    """Write the file record, then hand the span to the exporters. Never raises."""
    try:
        path = trace_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, default=str, separators=(",", ":"))
        with _write_lock:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:  # noqa: BLE001 - tracing must not fail a request
        pass
    try:
        _export(record)
    except Exception:  # noqa: BLE001
        pass


class _Exporters:
    """Lazily built OTLP exporters. ``processors`` is empty when none are configured."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ready = False
        self.processors: list[Any] = []
        self.resource: Any = None

    def build(self) -> None:
        with self.lock:
            if self.ready:
                return
            self.ready = True
            targets: list[tuple[str, dict[str, str]]] = []
            harness = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
            if harness:
                targets.append((harness, {}))
            phoenix = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT", "").strip()
            if phoenix:
                targets.append((phoenix, {}))
            if not targets:
                return
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )
                from opentelemetry.sdk.resources import Resource
                from opentelemetry.sdk.trace.export import BatchSpanProcessor
            except ImportError:  # SDK not installed: the file sink still works
                return
            self.resource = Resource.create(
                {
                    "service.name": "harbour",
                    "openinference.project.name": os.environ.get(
                        "HARBOUR_PHOENIX_PROJECT", "harbour"
                    ),
                }
            )
            for base, headers in targets:
                url = base.rstrip("/")
                if not url.endswith("/v1/traces"):
                    url += "/v1/traces"
                exporter = OTLPSpanExporter(endpoint=url, headers=headers, timeout=5)
                self.processors.append(
                    BatchSpanProcessor(exporter, schedule_delay_millis=500, export_timeout_millis=5000)
                )
            atexit.register(self.shutdown)

    def shutdown(self) -> None:
        for processor in self.processors:
            try:
                processor.shutdown()
            except Exception:  # noqa: BLE001
                pass


_exporters = _Exporters()


def flush(timeout_ms: int = 3000) -> None:
    """Push queued spans to the exporters now (best effort)."""
    for processor in _exporters.processors:
        try:
            processor.force_flush(timeout_ms)
        except Exception:  # noqa: BLE001
            pass


def _otel_value(value: Any) -> Any:
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, (str, bool, int, float)) for v in value):
        return list(value)
    return json.dumps(value, default=str)


def _export(record: dict[str, Any]) -> None:
    _exporters.build()
    if not _exporters.processors:
        return
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.trace import SpanContext, SpanKind, TraceFlags
    from opentelemetry.trace.status import Status, StatusCode

    trace_id = int(record["trace_id"], 16)
    context = SpanContext(
        trace_id, int(record["span_id"], 16), is_remote=False, trace_flags=TraceFlags(TraceFlags.SAMPLED)
    )
    parent = None
    if record["parent_span_id"]:
        parent = SpanContext(
            trace_id, int(record["parent_span_id"], 16), is_remote=False,
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )
    attributes = {k: _otel_value(v) for k, v in record["attributes"].items() if v is not None}
    failed = "error.type" in attributes
    span = ReadableSpan(
        name=record["name"],
        context=context,
        parent=parent,
        resource=_exporters.resource,
        attributes=attributes,
        kind=SpanKind.CLIENT if record.get("kind") == "client" else SpanKind.INTERNAL,
        status=Status(StatusCode.ERROR) if failed else Status(StatusCode.UNSET),
        start_time=int(record["start_ms"]) * 1_000_000,
        end_time=int(record["end_ms"]) * 1_000_000,
    )
    for processor in _exporters.processors:
        processor.on_end(span)


# --------------------------------------------------------------------------- #
# spans
# --------------------------------------------------------------------------- #


class Span:
    """A span in flight. Attributes may be added until the block exits."""

    def __init__(self, name: str, attributes: dict[str, Any], kind: str = "internal") -> None:
        self.name = name
        self.kind = kind
        self.attributes = dict(attributes)
        self.trace_id = current_trace_id()
        self.span_id = _new_id(16)
        self.parent_span_id = _span_id.get()
        self.start_ms = int(time.time() * 1000)
        self.end_ms: int | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def update(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def to_record(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms if self.end_ms is not None else self.start_ms,
            "attributes": self.attributes,
        }


@contextmanager
def start_span(name: str, kind: str = "internal", **attrs: Any) -> Iterator[Span]:
    """Open a span, yield it so callers can attach attributes, then emit it."""
    span = Span(name, attrs, kind)
    token = _span_id.set(span.span_id)
    try:
        yield span
    except Exception as exc:  # noqa: BLE001 - recorded then re-raised
        span.set_attribute("error.type", type(exc).__name__)
        raise
    finally:
        _span_id.reset(token)
        span.end_ms = int(time.time() * 1000)
        _emit(span.to_record())


def record_tool_call(
    tool: str,
    case_id: str,
    *,
    ok: bool,
    duration_ms: int,
    error: str | None = None,
) -> None:
    """Emit a span describing one backend tool invocation."""
    record = {
        "trace_id": current_trace_id(),
        "span_id": _new_id(16),
        "parent_span_id": _span_id.get(),
        "name": f"tool {tool}",
        "start_ms": int(time.time() * 1000) - duration_ms,
        "end_ms": int(time.time() * 1000),
        "attributes": {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool,
            "harbour.case_id": case_id,
            "harbour.ok": ok,
            "error.type": error,
        },
    }
    _emit(record)
