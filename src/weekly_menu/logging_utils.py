"""Structured JSON logging utilities with run and OpenTelemetry trace correlation."""

from __future__ import annotations

import json
import logging
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

from opentelemetry import trace as otel_trace

PACKAGE_LOGGER_NAME = "weekly_menu"

LogFormat = Literal["text", "json"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]

_run_id_var: ContextVar[str | None] = ContextVar("weekly_menu_run_id", default=None)
_command_var: ContextVar[str | None] = ContextVar("weekly_menu_command", default=None)

# Standard LogRecord attributes excluded when extracting structured `extra` fields.
_RESERVED_RECORD_ATTRS: frozenset[str] = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def get_run_id() -> str | None:
    """Return the active correlation run_id, if any."""
    return _run_id_var.get()


def get_command() -> str | None:
    """Return the active CLI command name, if any."""
    return _command_var.get()


@contextmanager
def log_run_context(command: str, run_id: str | None = None) -> Iterator[str]:
    """Bind run_id and command to async/thread-local context for all nested log calls."""
    resolved_run_id = run_id or uuid.uuid4().hex[:12]
    run_token = _run_id_var.set(resolved_run_id)
    cmd_token = _command_var.set(command)
    try:
        yield resolved_run_id
    finally:
        _run_id_var.reset(run_token)
        _command_var.reset(cmd_token)


class JsonLogFormatter(logging.Formatter):
    """Formats LogRecords as single-line JSON objects (JSONL / Cloud Logging friendly)."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        run_id = _run_id_var.get()
        if run_id is not None:
            payload["run_id"] = run_id

        command = _command_var.get()
        if command is not None:
            payload["command"] = command

        span_ctx = otel_trace.get_current_span().get_span_context()
        if span_ctx is not None and span_ctx.is_valid:
            payload["trace_id"] = format(span_ctx.trace_id, "032x")
            payload["span_id"] = format(span_ctx.span_id, "016x")

        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_ATTRS or key.startswith("_"):
                continue
            if value is not None:
                payload[key] = value

        if record.exc_info and record.exc_info[0] is not None:
            exc_type, exc_val, _ = record.exc_info
            payload["error"] = {
                "type": exc_type.__name__,
                "message": str(exc_val) if exc_val is not None else "",
                "traceback": self.formatException(record.exc_info),
            }

        return json.dumps(payload, ensure_ascii=False, default=str)


def log_event(
    logger: logging.Logger,
    level: int,
    event: str,
    message: str,
    *,
    exc_info: Any = None,
    **fields: Any,
) -> None:
    """Emit a structured log record with a stable event name and typed telemetry fields."""
    if not logger.isEnabledFor(level):
        return
    extra = {"event": event, **fields}
    logger.log(level, message, extra=extra, exc_info=exc_info)


def _clear_handlers(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        try:
            handler.flush()
        except Exception:
            pass
        if isinstance(handler, logging.FileHandler):
            handler.close()


def configure_logging(
    *,
    log_format: LogFormat = "text",
    log_level: str = "INFO",
    log_file: Path | None = None,
    stderr_stream: TextIO | None = None,
) -> logging.Logger:
    """Configure structured JSON logging handlers for the weekly_menu package logger.

    - `log_format="text"`: keeps stderr clean for the Rich CLI progress UI; JSON logs are
      only emitted if `log_file` is also provided.
    - `log_format="json"`: emits single-line JSON records to stderr (and to `log_file` if set).
    """
    normalized_level = log_level.strip().upper()
    numeric_level = getattr(logging, normalized_level, None)
    if not isinstance(numeric_level, int):
        raise ValueError(
            f"Invalid log level '{log_level}'. Choose from DEBUG, INFO, WARNING, ERROR."
        )

    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    _clear_handlers(logger)
    logger.setLevel(numeric_level)
    logger.propagate = False

    formatter = JsonLogFormatter()
    attached = False

    if log_format == "json":
        stream_handler = logging.StreamHandler(stderr_stream or sys.stderr)
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        attached = True

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        attached = True

    if not attached:
        logger.addHandler(logging.NullHandler())

    return logger


def shutdown_logging() -> None:
    """Flush and close all handlers attached to the weekly_menu package logger."""
    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    _clear_handlers(logger)
    logger.addHandler(logging.NullHandler())
