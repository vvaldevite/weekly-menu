"""Standalone local OpenTelemetry tracing and metrics with zero external services."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

from opentelemetry import metrics, trace
from opentelemetry.sdk.metrics import (
    Counter,
    Histogram,
    MeterProvider,
    ObservableCounter,
    ObservableUpDownCounter,
    UpDownCounter,
)
from opentelemetry.sdk.metrics.export import (
    AggregationTemporality,
    Gauge,
    MetricExporter,
    MetricExportResult,
    MetricReader,
    MetricsData,
    Sum,
)
from opentelemetry.sdk.metrics.export import Histogram as HistogramData
from opentelemetry.sdk.resources import OTELResourceDetector, Resource
from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from opentelemetry.util.types import AttributeValue

from weekly_menu import __version__
from weekly_menu.logging_utils import get_command, get_run_id

OtelExporter = Literal["none", "file", "console", "both"]

TRACER_NAME = "weekly_menu"
METER_NAME = "weekly_menu"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes", "on"})

_internal_logger = logging.getLogger(__name__)

_DELTA_TEMPORALITY: dict[type[Any], AggregationTemporality] = {
    Counter: AggregationTemporality.DELTA,
    Histogram: AggregationTemporality.DELTA,
    UpDownCounter: AggregationTemporality.DELTA,
    ObservableCounter: AggregationTemporality.DELTA,
    ObservableUpDownCounter: AggregationTemporality.DELTA,
}


def _ns_to_iso(ns: int | None) -> str | None:
    if ns is None:
        return None
    return datetime.fromtimestamp(ns / 1_000_000_000, tz=UTC).isoformat()


def _coerce_attr_value(value: Any) -> AttributeValue | None:
    """Coerce an arbitrary value into an OpenTelemetry-safe attribute value."""
    if value is None:
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        coerced = [
            item if isinstance(item, (bool, int, float, str)) else str(item)
            for item in value
            if item is not None
        ]
        if not coerced:
            return []
        # OpenTelemetry requires homogeneous primitive sequences; stringify mixed lists.
        first_type = type(coerced[0])
        if all(type(item) is first_type for item in coerced):
            return coerced
        return [str(item) for item in coerced]
    return str(value)


def _filter_attributes(attributes: Mapping[str, Any] | None) -> dict[str, AttributeValue]:
    if not attributes:
        return {}
    filtered: dict[str, AttributeValue] = {}
    for key, raw_value in attributes.items():
        coerced = _coerce_attr_value(raw_value)
        if coerced is not None:
            filtered[key] = coerced
    return filtered


def _json_safe_mapping(mapping: Mapping[str, Any] | None) -> dict[str, Any]:
    if not mapping:
        return {}
    result: dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(value, tuple):
            result[str(key)] = list(value)
        else:
            result[str(key)] = value
    return result


def serialize_span(span: ReadableSpan) -> dict[str, Any]:
    """Serialize a finished OpenTelemetry ReadableSpan into a W3C-aligned JSON dict."""
    ctx = span.context
    trace_id = format(ctx.trace_id, "032x") if ctx is not None else ""
    span_id = format(ctx.span_id, "016x") if ctx is not None else ""
    parent_span_id = format(span.parent.span_id, "016x") if span.parent is not None else None

    start_ns = span.start_time
    end_ns = span.end_time
    duration_ms: float | None = None
    if start_ns is not None and end_ns is not None:
        duration_ms = round((end_ns - start_ns) / 1_000_000, 3)

    scope = span.instrumentation_scope
    scope_dict = {
        "name": scope.name if scope is not None else "",
        "version": scope.version if scope is not None else None,
    }

    events = [
        {
            "name": event.name,
            "timestamp_unix_nano": event.timestamp,
            "timestamp": _ns_to_iso(event.timestamp),
            "attributes": _json_safe_mapping(event.attributes),
        }
        for event in span.events
    ]

    return {
        "signal": "span",
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_span_id,
        "name": span.name,
        "kind": span.kind.name,
        "start_time": _ns_to_iso(start_ns),
        "end_time": _ns_to_iso(end_ns),
        "start_time_unix_nano": start_ns,
        "end_time_unix_nano": end_ns,
        "duration_ms": duration_ms,
        "status": {
            "code": span.status.status_code.name,
            "description": span.status.description,
        },
        "attributes": _json_safe_mapping(span.attributes),
        "events": events,
        "scope": scope_dict,
        "resource": _json_safe_mapping(span.resource.attributes if span.resource else None),
    }


def serialize_metrics_data(metrics_data: MetricsData) -> dict[str, Any] | None:
    """Serialize OpenTelemetry MetricsData into a concise local JSON snapshot."""
    scopes: list[dict[str, Any]] = []
    resource_attrs: dict[str, Any] = {}

    for rm in metrics_data.resource_metrics:
        if not resource_attrs and rm.resource is not None:
            resource_attrs = _json_safe_mapping(rm.resource.attributes)
        for sm in rm.scope_metrics:
            serialized_metrics: list[dict[str, Any]] = []
            for metric in sm.metrics:
                data = metric.data
                data_points: list[dict[str, Any]] = []
                metric_type = type(data).__name__.lower()

                if isinstance(data, (Sum, Gauge)):
                    metric_type = "sum" if isinstance(data, Sum) else "gauge"
                    for pt in data.data_points:
                        data_points.append(
                            {
                                "attributes": _json_safe_mapping(pt.attributes),
                                "value": pt.value,
                                "start_time_unix_nano": pt.start_time_unix_nano,
                                "time_unix_nano": pt.time_unix_nano,
                            }
                        )
                elif isinstance(data, HistogramData):
                    metric_type = "histogram"
                    for pt in data.data_points:
                        data_points.append(
                            {
                                "attributes": _json_safe_mapping(pt.attributes),
                                "count": pt.count,
                                "sum": pt.sum,
                                "min": pt.min,
                                "max": pt.max,
                                "explicit_bounds": list(pt.explicit_bounds),
                                "bucket_counts": list(pt.bucket_counts),
                                "start_time_unix_nano": pt.start_time_unix_nano,
                                "time_unix_nano": pt.time_unix_nano,
                            }
                        )
                else:
                    for pt in getattr(data, "data_points", ()):
                        data_points.append(
                            {
                                "attributes": _json_safe_mapping(getattr(pt, "attributes", None)),
                                "value": getattr(pt, "value", None),
                            }
                        )

                if data_points:
                    serialized_metrics.append(
                        {
                            "name": metric.name,
                            "description": metric.description or "",
                            "unit": metric.unit or "",
                            "type": metric_type,
                            "data_points": data_points,
                        }
                    )

            if serialized_metrics:
                scopes.append(
                    {
                        "name": sm.scope.name if sm.scope is not None else "",
                        "version": sm.scope.version if sm.scope is not None else None,
                        "metrics": serialized_metrics,
                    }
                )

    if not scopes:
        return None

    payload: dict[str, Any] = {
        "signal": "metrics",
        "exported_at": datetime.now(UTC).isoformat(),
        "resource": resource_attrs,
        "scopes": scopes,
    }
    run_id = get_run_id()
    if run_id is not None:
        payload["run_id"] = run_id
    command = get_command()
    if command is not None:
        payload["command"] = command
    return payload


class JsonlSpanExporter(SpanExporter):
    """Exports OpenTelemetry spans as JSON Lines to a local file or stream."""

    def __init__(
        self,
        *,
        file_path: Path | None = None,
        stream: TextIO | None = None,
    ) -> None:
        if file_path is None and stream is None:
            raise ValueError("JsonlSpanExporter requires either file_path or stream.")
        self._file_path = file_path
        self._stream = stream
        self._owns_stream = file_path is not None
        self._lock = threading.Lock()
        self._closed = False

    def _ensure_stream(self) -> TextIO:
        if self._stream is None:
            assert self._file_path is not None
            self._file_path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self._file_path.open("a", encoding="utf-8")
        return self._stream

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        if not spans:
            return SpanExportResult.SUCCESS
        try:
            lines = [
                json.dumps(serialize_span(span), ensure_ascii=False, default=str) + "\n"
                for span in spans
            ]
            with self._lock:
                if self._closed:
                    return SpanExportResult.FAILURE
                target = self._ensure_stream()
                target.writelines(lines)
                target.flush()
            return SpanExportResult.SUCCESS
        except Exception as exc:  # pragma: no cover - defensive fallback
            _internal_logger.debug("JsonlSpanExporter failed to export spans: %r", exc)
            return SpanExportResult.FAILURE

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        with self._lock:
            if self._stream is not None and not self._closed:
                try:
                    self._stream.flush()
                except Exception:
                    return False
        return True

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._stream is not None:
                try:
                    self._stream.flush()
                except Exception:
                    pass
                if self._owns_stream:
                    try:
                        self._stream.close()
                    except Exception:
                        pass
                self._stream = None


class JsonlMetricExporter(MetricExporter):
    """Exports OpenTelemetry metric snapshots as JSON Lines to a local file or stream."""

    def __init__(
        self,
        *,
        file_path: Path | None = None,
        stream: TextIO | None = None,
    ) -> None:
        super().__init__(preferred_temporality=_DELTA_TEMPORALITY)
        if file_path is None and stream is None:
            raise ValueError("JsonlMetricExporter requires either file_path or stream.")
        self._file_path = file_path
        self._stream = stream
        self._owns_stream = file_path is not None
        self._lock = threading.Lock()
        self._closed = False

    def _ensure_stream(self) -> TextIO:
        if self._stream is None:
            assert self._file_path is not None
            self._file_path.parent.mkdir(parents=True, exist_ok=True)
            self._stream = self._file_path.open("a", encoding="utf-8")
        return self._stream

    def export(
        self,
        metrics_data: MetricsData,
        timeout_millis: float = 10_000,
        **kwargs: Any,
    ) -> MetricExportResult:
        snapshot = serialize_metrics_data(metrics_data)
        if snapshot is None:
            return MetricExportResult.SUCCESS
        try:
            line = json.dumps(snapshot, ensure_ascii=False, default=str) + "\n"
            with self._lock:
                if self._closed:
                    return MetricExportResult.FAILURE
                target = self._ensure_stream()
                target.write(line)
                target.flush()
            return MetricExportResult.SUCCESS
        except Exception as exc:  # pragma: no cover - defensive fallback
            _internal_logger.debug("JsonlMetricExporter failed to export metrics: %r", exc)
            return MetricExportResult.FAILURE

    def force_flush(self, timeout_millis: float = 10_000) -> bool:
        with self._lock:
            if self._stream is not None and not self._closed:
                try:
                    self._stream.flush()
                except Exception:
                    return False
        return True

    def shutdown(self, timeout_millis: float = 30_000, **kwargs: Any) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._stream is not None:
                try:
                    self._stream.flush()
                except Exception:
                    pass
                if self._owns_stream:
                    try:
                        self._stream.close()
                    except Exception:
                        pass
                self._stream = None


class _ManagedSpanProcessor(SpanProcessor):
    """Thread-safe delegating SpanProcessor whose exporters can be swapped per run."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._exporters: list[SpanExporter] = []

    def set_exporters(self, exporters: Sequence[SpanExporter]) -> None:
        old = self._swap_exporters(list(exporters))
        self._close_exporters(old)

    def _swap_exporters(self, new_exporters: list[SpanExporter]) -> list[SpanExporter]:
        with self._lock:
            previous = self._exporters
            self._exporters = new_exporters
            return previous

    @staticmethod
    def _close_exporters(exporters: Sequence[SpanExporter]) -> None:
        for exporter in exporters:
            try:
                exporter.force_flush()
            except Exception:
                pass
            try:
                exporter.shutdown()
            except Exception:
                pass

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        with self._lock:
            exporters = list(self._exporters)
        for exporter in exporters:
            try:
                exporter.export((span,))
            except Exception as exc:  # pragma: no cover
                _internal_logger.debug("Span exporter error: %r", exc)

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        with self._lock:
            exporters = list(self._exporters)
        ok = True
        for exporter in exporters:
            try:
                ok = exporter.force_flush(timeout_millis) and ok
            except Exception:
                ok = False
        return ok

    def flush_and_clear(self) -> None:
        old = self._swap_exporters([])
        self._close_exporters(old)

    def shutdown(self) -> None:
        self.flush_and_clear()


class _ManagedMetricReader(MetricReader):
    """Flush-on-shutdown MetricReader (zero background threads, DELTA temporality)."""

    def __init__(self) -> None:
        super().__init__(preferred_temporality=_DELTA_TEMPORALITY)
        self._lock = threading.RLock()
        self._exporters: list[MetricExporter] = []

    def set_exporters(self, exporters: Sequence[MetricExporter]) -> None:
        with self._lock:
            old = self._exporters
            self._exporters = []
        # Drain any stale unexported measurements from previous runs before enabling new exporters.
        try:
            self.collect()
        except Exception:
            pass
        self._close_exporters(old)
        with self._lock:
            self._exporters = list(exporters)

    @staticmethod
    def _close_exporters(exporters: Sequence[MetricExporter]) -> None:
        for exporter in exporters:
            try:
                exporter.force_flush()
            except Exception:
                pass
            try:
                exporter.shutdown()
            except Exception:
                pass

    def _receive_metrics(
        self,
        metrics_data: MetricsData,
        timeout_millis: float = 10_000,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            exporters = list(self._exporters)
        for exporter in exporters:
            try:
                exporter.export(metrics_data, timeout_millis=timeout_millis)
            except Exception as exc:  # pragma: no cover
                _internal_logger.debug("Metric exporter error: %r", exc)

    def flush_and_clear(self) -> None:
        try:
            self.collect()
        except Exception as exc:  # pragma: no cover
            _internal_logger.debug("Metric collection error during flush: %r", exc)
        with self._lock:
            old = self._exporters
            self._exporters = []
        self._close_exporters(old)

    def shutdown(self, timeout_millis: float = 30_000, **kwargs: Any) -> None:
        self.flush_and_clear()


class _TelemetryRuntime:
    """Process-wide manager for standalone OpenTelemetry providers and instruments."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._span_processor = _ManagedSpanProcessor()
        self._metric_reader = _ManagedMetricReader()
        self._providers_initialized = False
        self._capture_content = False

    def _build_resource(self, service_name: str) -> Resource:
        base = Resource.create(
            {
                "service.name": service_name,
                "service.version": __version__,
            }
        )
        # Merge OTEL_SERVICE_NAME / OTEL_RESOURCE_ATTRIBUTES if set by the user.
        return base.merge(OTELResourceDetector().detect())

    def _ensure_providers(self, service_name: str) -> None:
        if self._providers_initialized:
            return
        resource = self._build_resource(service_name)

        if isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider):
            tracer_provider = TracerProvider(resource=resource)
            tracer_provider.add_span_processor(self._span_processor)
            trace.set_tracer_provider(tracer_provider)

        if not isinstance(metrics.get_meter_provider(), MeterProvider):
            meter_provider = MeterProvider(
                resource=resource,
                metric_readers=[self._metric_reader],
                shutdown_on_exit=False,
            )
            metrics.set_meter_provider(meter_provider)

        self._providers_initialized = True

    def configure(
        self,
        *,
        exporter: OtelExporter = "file",
        traces_file: Path | None = None,
        metrics_file: Path | None = None,
        service_name: str = "weekly-menu",
        capture_content: bool = False,
        stderr_stream: TextIO | None = None,
        extra_span_exporters: Sequence[SpanExporter] = (),
        extra_metric_exporters: Sequence[MetricExporter] = (),
    ) -> None:
        normalized = exporter.strip().lower()
        if normalized not in ("none", "file", "console", "both"):
            raise ValueError(
                f"Invalid OpenTelemetry exporter '{exporter}'. "
                "Choose from: file, console, both, none."
            )

        with self._lock:
            self._ensure_providers(service_name)

            env_capture = (
                os.getenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "")
                .strip()
                .lower()
                in _TRUTHY_ENV_VALUES
            )
            self._capture_content = bool(capture_content or env_capture)

            span_exporters: list[SpanExporter] = list(extra_span_exporters)
            metric_exporters: list[MetricExporter] = list(extra_metric_exporters)

            if normalized in ("file", "both"):
                if traces_file is not None:
                    span_exporters.append(JsonlSpanExporter(file_path=traces_file))
                if metrics_file is not None:
                    metric_exporters.append(JsonlMetricExporter(file_path=metrics_file))

            if normalized in ("console", "both"):
                target_stream = stderr_stream or sys.stderr
                span_exporters.append(JsonlSpanExporter(stream=target_stream))
                metric_exporters.append(JsonlMetricExporter(stream=target_stream))

            self._span_processor.set_exporters(span_exporters)
            self._metric_reader.set_exporters(metric_exporters)

    def shutdown(self) -> None:
        with self._lock:
            if not self._providers_initialized:
                return
            self._span_processor.flush_and_clear()
            self._metric_reader.flush_and_clear()
            self._capture_content = False

    @property
    def capture_content(self) -> bool:
        return self._capture_content


_runtime = _TelemetryRuntime()

# Proxy tracer/meter automatically bind to the configured SDK providers once set.
_tracer = trace.get_tracer(TRACER_NAME, __version__)
_meter = metrics.get_meter(METER_NAME, __version__)

_command_duration_hist = _meter.create_histogram(
    "weekly_menu.command.duration",
    unit="ms",
    description="Duration of weekly-menu CLI command executions.",
)
_agent_calls_counter = _meter.create_counter(
    "weekly_menu.agent.calls",
    unit="{call}",
    description="Number of agent calls made by the orchestrator.",
)
_agent_duration_hist = _meter.create_histogram(
    "weekly_menu.agent.duration",
    unit="ms",
    description="Duration of individual agent calls made by the orchestrator.",
)
_recipe_cache_counter = _meter.create_counter(
    "weekly_menu.recipes.cache",
    unit="{lookup}",
    description="Recipe cache hits and misses.",
)
_recipes_fetched_counter = _meter.create_counter(
    "weekly_menu.recipes.fetched",
    unit="{recipe}",
    description="Recipes searched and translated via the native-language pipeline.",
)
_verification_issues_counter = _meter.create_counter(
    "weekly_menu.verification.issues",
    unit="{issue}",
    description="Verification issues detected across planned meals.",
)
_swaps_counter = _meter.create_counter(
    "weekly_menu.swaps",
    unit="{swap}",
    description="Meal slot swaps performed (auto or manual).",
)


def configure_telemetry(
    *,
    exporter: OtelExporter = "file",
    traces_file: Path | None = None,
    metrics_file: Path | None = None,
    service_name: str = "weekly-menu",
    capture_content: bool = False,
    stderr_stream: TextIO | None = None,
    extra_span_exporters: Sequence[SpanExporter] = (),
    extra_metric_exporters: Sequence[MetricExporter] = (),
) -> None:
    """Configure standalone local OpenTelemetry providers and exporters for the current run."""
    _runtime.configure(
        exporter=exporter,
        traces_file=traces_file,
        metrics_file=metrics_file,
        service_name=service_name,
        capture_content=capture_content,
        stderr_stream=stderr_stream,
        extra_span_exporters=extra_span_exporters,
        extra_metric_exporters=extra_metric_exporters,
    )


def shutdown_telemetry() -> None:
    """Flush and close active exporters while keeping global providers reusable."""
    _runtime.shutdown()


def capture_content_enabled() -> bool:
    """Return whether prompt/response content capture on spans is enabled."""
    return _runtime.capture_content


def get_tracer() -> trace.Tracer:
    """Return the weekly_menu OpenTelemetry Tracer."""
    return _tracer


def get_meter() -> metrics.Meter:
    """Return the weekly_menu OpenTelemetry Meter."""
    return _meter


def get_current_trace_context() -> tuple[str | None, str | None]:
    """Return (trace_id_hex, span_id_hex) for the currently active span, if valid."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return None, None
    return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")


def set_span_attributes(span: Span, attributes: Mapping[str, Any]) -> None:
    """Set non-None attributes on a span after coercing values to OTel-safe types."""
    if not span.is_recording():
        return
    filtered = _filter_attributes(attributes)
    if filtered:
        span.set_attributes(filtered)


@contextmanager
def start_span(
    name: str,
    *,
    attributes: Mapping[str, Any] | None = None,
    kind: SpanKind = SpanKind.INTERNAL,
) -> Iterator[Span]:
    """Start an OpenTelemetry span that records exceptions and marks OK/ERROR status."""
    with _tracer.start_as_current_span(
        name,
        kind=kind,
        attributes=_filter_attributes(attributes),
    ) as span:
        try:
            yield span
        except BaseException as exc:
            if isinstance(exc, Exception):
                span.set_attribute("error.type", type(exc).__name__)
                span.record_exception(exc)
                span.set_status(Status(StatusCode.ERROR, str(exc)))
            raise
        else:
            if span.is_recording():
                current_status = getattr(span, "status", None)
                if current_status is None or current_status.status_code == StatusCode.UNSET:
                    span.set_status(Status(StatusCode.OK))


def record_command_duration(command: str, duration_ms: float, *, status: str) -> None:
    """Record CLI command latency metric."""
    _command_duration_hist.record(
        duration_ms,
        attributes={"weekly_menu.command": command, "status": status},
    )


def record_agent_call(
    agent_name: str,
    model: str,
    mode: str,
    duration_ms: float,
    *,
    status: str,
) -> None:
    """Record agent invocation count and latency histogram."""
    attrs = {
        "gen_ai.agent.name": agent_name,
        "gen_ai.request.model": model,
        "weekly_menu.agent.mode": mode,
        "status": status,
    }
    _agent_calls_counter.add(1, attributes=attrs)
    _agent_duration_hist.record(duration_ms, attributes=attrs)


def record_recipe_cache(*, hit: bool, count: int = 1) -> None:
    """Record recipe cache lookup hits or misses."""
    if count <= 0:
        return
    _recipe_cache_counter.add(count, attributes={"result": "hit" if hit else "miss"})


def record_recipe_fetched(
    origin_country: str,
    origin_language: str,
    *,
    fallback_to_english: bool,
) -> None:
    """Record a recipe resolved through the native-language search/translate pipeline."""
    _recipes_fetched_counter.add(
        1,
        attributes={
            "weekly_menu.origin_country": origin_country,
            "weekly_menu.origin_language": origin_language,
            "weekly_menu.fallback_to_english": fallback_to_english,
        },
    )


def record_verification_issue(severity: str, category: str, count: int = 1) -> None:
    """Record verification issues detected by deterministic or semantic checks."""
    if count <= 0:
        return
    _verification_issues_counter.add(
        count,
        attributes={"severity": severity, "category": category},
    )


def record_swap(kind: Literal["auto", "manual"], slot: str) -> None:
    """Record an automatic or manual meal slot swap."""
    _swaps_counter.add(1, attributes={"kind": kind, "slot": slot})
