"""Telemetry for LLM calls: token usage + latency.

Two complementary outputs, both OpenTelemetry-compatible:

1. **Structured JSON logs** (always on, zero extra dependencies).
   Every record follows the OpenTelemetry *Logs Data Model*
   (https://opentelemetry.io/docs/specs/otel/logs/data-model/) — ``timestamp``,
   ``severity_text``/``severity_number``, ``body``, ``attributes``, ``resource``,
   ``trace_id``/``span_id`` — so it can be shipped as-is by a collector
   (e.g. the OTel Collector ``filelog`` receiver with a ``json_parser``) or by
   Fluent Bit / Vector / Loki.

   Attribute names follow the OpenTelemetry *GenAI semantic conventions*
   (https://opentelemetry.io/docs/specs/semconv/gen-ai/):
   ``gen_ai.operation.name``, ``gen_ai.request.model``,
   ``gen_ai.usage.input_tokens``, ``gen_ai.usage.output_tokens``, ... .
   Latency fields that the spec does not (yet) define live under ``llm.*``.

2. **Native OpenTelemetry export** (optional, ``uv sync --extra otel``).
   When the OTel SDK is installed and :func:`setup_otel` is called, each LLM call
   also produces a span plus the semconv metrics
   ``gen_ai.client.token.usage`` and ``gen_ai.client.operation.duration``, and
   the JSON logs carry the real ``trace_id``/``span_id`` for correlation.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import socket
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

try:  # Optional dependency: opentelemetry-api
    from opentelemetry import metrics as otel_metrics
    from opentelemetry import trace as otel_trace
    from opentelemetry.trace import Status, StatusCode

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised when the extra is absent
    _OTEL_AVAILABLE = False

SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "data-retrieval-components")
INSTRUMENTATION_SCOPE = "model_wrapper"
TELEMETRY_LOGGER_NAME = "llm.telemetry"

# OTel severity numbers (Logs Data Model, "SeverityNumber").
_SEVERITY_NUMBER = {
    logging.DEBUG: 5,
    logging.INFO: 9,
    logging.WARNING: 13,
    logging.ERROR: 17,
    logging.CRITICAL: 21,
}

# Standard LogRecord attributes that must not be copied into ``attributes``.
_RESERVED_LOGRECORD_KEYS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


# --------------------------------------------------------------------------- #
# Structured (OTel log data model) JSON formatter
# --------------------------------------------------------------------------- #
class OTelJsonFormatter(logging.Formatter):
    """Render ``logging`` records as single-line JSON in the OTel log data model shape."""

    def __init__(self, resource: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.resource = {
            "service.name": SERVICE_NAME,
            "host.name": socket.gethostname(),
            "process.pid": os.getpid(),
            **(resource or {}),
        }

    def format(self, record: logging.LogRecord) -> str:
        attributes: dict[str, Any] = {
            k: v for k, v in record.__dict__.items() if k not in _RESERVED_LOGRECORD_KEYS
        }
        trace_id = attributes.pop("trace_id", None)
        span_id = attributes.pop("span_id", None)
        if record.exc_info:
            exc_type, exc, _ = record.exc_info
            attributes["exception.type"] = exc_type.__name__ if exc_type else None
            attributes["exception.message"] = str(exc)
            attributes["exception.stacktrace"] = self.formatException(record.exc_info)

        ts = datetime.fromtimestamp(record.created, tz=timezone.utc)
        payload = {
            "timestamp": ts.isoformat(timespec="microseconds"),
            "time_unix_nano": int(record.created * 1e9),
            "severity_text": record.levelname,
            "severity_number": _SEVERITY_NUMBER.get(record.levelno, 9),
            "body": record.getMessage(),
            "trace_id": trace_id,
            "span_id": span_id,
            "attributes": attributes,
            "resource": self.resource,
            "instrumentation_scope": {"name": record.name},
        }
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(
    level: int | str = os.getenv("LOG_LEVEL", "INFO"),
    log_file: str | None = os.getenv("LLM_TELEMETRY_LOG_FILE"),
    resource: dict[str, Any] | None = None,
) -> logging.Logger:
    """Attach the JSON formatter to the telemetry logger (stderr + optional JSONL file).

    Idempotent: calling it twice does not duplicate handlers.
    """
    logger = logging.getLogger(TELEMETRY_LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    if getattr(logger, "_otel_json_configured", False):
        return logger

    formatter = OTelJsonFormatter(resource)
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_file:
        os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    logger._otel_json_configured = True  # type: ignore[attr-defined]
    return logger


# --------------------------------------------------------------------------- #
# Optional native OpenTelemetry SDK setup
# --------------------------------------------------------------------------- #
def setup_otel(service_name: str = SERVICE_NAME, endpoint: str | None = None) -> bool:
    """Configure the OTel SDK with OTLP exporters (traces, metrics, logs).

    ``endpoint`` defaults to ``OTEL_EXPORTER_OTLP_ENDPOINT`` (e.g. ``http://localhost:4317``).
    Returns ``False`` (and changes nothing) if the SDK/exporter is not installed or
    no endpoint is configured — JSON logs keep working either way.
    """
    endpoint = endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return False
    try:
        from opentelemetry._logs import set_logger_provider
        from opentelemetry.exporter.otlp.proto.grpc._log_exporter import OTLPLogExporter
        from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk._logs import LoggerProvider, LoggingHandler
        from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
        from opentelemetry.sdk.metrics import MeterProvider
        from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logging.getLogger(TELEMETRY_LOGGER_NAME).warning(
            "OTel SDK not installed; run `uv sync --extra otel`. Falling back to JSON logs only."
        )
        return False

    resource = Resource.create({"service.name": service_name})

    tracer_provider = TracerProvider(resource=resource)
    tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    otel_trace.set_tracer_provider(tracer_provider)

    reader = PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=endpoint))
    otel_metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[reader]))

    logger_provider = LoggerProvider(resource=resource)
    logger_provider.add_log_record_processor(BatchLogRecordProcessor(OTLPLogExporter(endpoint=endpoint)))
    set_logger_provider(logger_provider)
    logging.getLogger(TELEMETRY_LOGGER_NAME).addHandler(LoggingHandler(logger_provider=logger_provider))
    return True


# --------------------------------------------------------------------------- #
# Per-call tracking
# --------------------------------------------------------------------------- #
@dataclass
class LLMCallRecord:
    """Mutable record filled in by the caller while an LLM call is in flight."""

    operation: str
    model: str
    system: str = "llama.cpp"
    request_params: dict[str, Any] = field(default_factory=dict)
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reasons: list[str] = field(default_factory=list)
    response_id: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    start_ns: int = field(default_factory=time.perf_counter_ns)
    first_token_ns: int | None = None
    end_ns: int | None = None

    def mark_first_token(self) -> None:
        if self.first_token_ns is None:
            self.first_token_ns = time.perf_counter_ns()

    @property
    def latency_ms(self) -> float | None:
        return None if self.end_ns is None else (self.end_ns - self.start_ns) / 1e6

    @property
    def time_to_first_token_ms(self) -> float | None:
        return None if self.first_token_ns is None else (self.first_token_ns - self.start_ns) / 1e6

    @property
    def output_tokens_per_second(self) -> float | None:
        if not self.output_tokens or self.end_ns is None:
            return None
        start = self.first_token_ns or self.start_ns
        seconds = (self.end_ns - start) / 1e9
        return round(self.output_tokens / seconds, 2) if seconds > 0 else None

    def attributes(self) -> dict[str, Any]:
        """GenAI-semconv attributes (``None`` values dropped)."""
        attrs: dict[str, Any] = {
            "gen_ai.system": self.system,
            "gen_ai.operation.name": self.operation,
            "gen_ai.request.model": self.model,
            "gen_ai.response.model": self.model,
            "gen_ai.response.id": self.response_id,
            "gen_ai.response.finish_reasons": self.finish_reasons or None,
            "gen_ai.usage.input_tokens": self.input_tokens,
            "gen_ai.usage.output_tokens": self.output_tokens,
            "llm.usage.total_tokens": (
                (self.input_tokens or 0) + (self.output_tokens or 0)
                if self.input_tokens is not None or self.output_tokens is not None
                else None
            ),
            "llm.latency_ms": round(self.latency_ms, 2) if self.latency_ms is not None else None,
            "llm.time_to_first_token_ms": (
                round(self.time_to_first_token_ms, 2) if self.time_to_first_token_ms is not None else None
            ),
            "llm.output_tokens_per_second": self.output_tokens_per_second,
        }
        for key, value in self.request_params.items():
            attrs[f"gen_ai.request.{key}"] = value
        attrs.update(self.extra)
        return {k: v for k, v in attrs.items() if v is not None}


class _Instruments:
    """Lazily-created OTel metric instruments (no-op when the API is missing)."""

    def __init__(self) -> None:
        self._ready = False

    def _init(self) -> None:
        meter = otel_metrics.get_meter(INSTRUMENTATION_SCOPE)
        self.token_usage = meter.create_histogram(
            "gen_ai.client.token.usage", unit="{token}", description="Number of input and output tokens used"
        )
        self.duration = meter.create_histogram(
            "gen_ai.client.operation.duration", unit="s", description="GenAI operation duration"
        )
        self._ready = True

    def record(self, rec: LLMCallRecord, error_type: str | None) -> None:
        if not _OTEL_AVAILABLE:
            return
        if not self._ready:
            self._init()
        base = {
            "gen_ai.system": rec.system,
            "gen_ai.operation.name": rec.operation,
            "gen_ai.request.model": rec.model,
        }
        if error_type:
            base["error.type"] = error_type
        if rec.latency_ms is not None:
            self.duration.record(rec.latency_ms / 1000, base)
        if rec.input_tokens is not None:
            self.token_usage.record(rec.input_tokens, {**base, "gen_ai.token.type": "input"})
        if rec.output_tokens is not None:
            self.token_usage.record(rec.output_tokens, {**base, "gen_ai.token.type": "output"})


_instruments = _Instruments()


@contextmanager
def track_llm_call(
    operation: str,
    model: str,
    request_params: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> Iterator[LLMCallRecord]:
    """Measure one LLM call and emit a structured log (+ span/metrics if OTel is set up).

    Usage::

        with track_llm_call("chat", model="gemma-4-12b", request_params={"max_tokens": 256}) as rec:
            out = llm.create_chat_completion(...)
            rec.input_tokens = out["usage"]["prompt_tokens"]
            rec.output_tokens = out["usage"]["completion_tokens"]
    """
    logger = logger or configure_logging()
    rec = LLMCallRecord(operation=operation, model=model, request_params=dict(request_params or {}))

    span_cm = (
        otel_trace.get_tracer(INSTRUMENTATION_SCOPE).start_as_current_span(f"{operation} {model}")
        if _OTEL_AVAILABLE
        else None
    )
    span = span_cm.__enter__() if span_cm else None

    error: BaseException | None = None
    try:
        yield rec
    except GeneratorExit:  # consumer stopped iterating a stream early: not an error
        rec.extra["llm.response.cancelled"] = True
        raise
    except BaseException as exc:
        error = exc
        raise
    finally:
        rec.end_ns = time.perf_counter_ns()
        attrs = rec.attributes()
        error_type = type(error).__name__ if error else None
        if error_type:
            attrs["error.type"] = error_type

        trace_id, span_id = _trace_ids(span)
        if span is not None:
            span.set_attributes({k: _otel_value(v) for k, v in attrs.items()})
            if error is not None:
                span.record_exception(error)
                span.set_status(Status(StatusCode.ERROR, str(error)))
        _instruments.record(rec, error_type)

        logger.log(
            logging.ERROR if error else logging.INFO,
            f"gen_ai.{operation} {'failed' if error else 'completed'}",
            extra={**attrs, "event.name": f"gen_ai.client.{operation}", "trace_id": trace_id, "span_id": span_id},
            exc_info=error if error else None,
        )
        if span_cm is not None:
            span_cm.__exit__(None, None, None)


def _trace_ids(span: Any) -> tuple[str, str]:
    """Hex trace/span ids from the active OTel span, or random W3C-format ids as fallback."""
    if span is not None:
        ctx = span.get_span_context()
        if ctx.is_valid:
            return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
    return secrets.token_hex(16), secrets.token_hex(8)


def _otel_value(value: Any) -> Any:
    """OTel attributes accept only primitives or homogeneous sequences of them."""
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value]
    return str(value)
