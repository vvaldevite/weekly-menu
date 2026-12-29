"""Typer CLI entrypoint for weekly-menu."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import typer
from opentelemetry.trace import Status, StatusCode
from rich.console import Console
from rich.markup import escape
from rich.status import Status as RichStatus

from weekly_menu.config import get_settings
from weekly_menu.formatter import render_json, render_markdown, render_single_recipe_markdown
from weekly_menu.logging_utils import (
    LogFormat,
    configure_logging,
    log_event,
    log_run_context,
    shutdown_logging,
)
from weekly_menu.orchestrator import ProgressCallback, WeeklyMenuOrchestrator
from weekly_menu.schemas import DayOfWeek, MealSlot
from weekly_menu.storage import LocalFileStateStore, PreferencesNotFoundError
from weekly_menu.telemetry import (
    OtelExporter,
    configure_telemetry,
    record_command_duration,
    set_span_attributes,
    shutdown_telemetry,
    start_span,
)
from weekly_menu.telemetry_view import (
    aggregate_metrics,
    load_jsonl,
    render_metrics_table,
    render_trace_waterfall,
    render_traces_table,
    select_trace_spans,
    summarize_traces,
)

app = typer.Typer(
    name="weekly-menu",
    help="CLI weekly menu planning agent (Google ADK + Gemini on Vertex AI).",
    no_args_is_help=True,
)
prefs_app = typer.Typer(
    name="prefs",
    help="Manage local data/preferences.md.",
    no_args_is_help=True,
)
telemetry_app = typer.Typer(
    name="telemetry",
    help="Inspect local OpenTelemetry traces and metrics without external tools.",
    no_args_is_help=True,
)
app.add_typer(prefs_app, name="prefs")
app.add_typer(telemetry_app, name="telemetry")

console = Console()
err_console = Console(stderr=True)
logger = logging.getLogger(__name__)


@dataclass
class _RootLogOptions:
    log_format: LogFormat | None = None
    log_level: str | None = None
    log_file: Path | None = None
    otel_exporter: OtelExporter | None = None
    otel_traces_file: Path | None = None
    otel_metrics_file: Path | None = None
    otel_capture_content: bool | None = None


class _CliProgressReporter:
    """Streams timestamped intermediate status updates (plus a TTY spinner) to stderr."""

    def __init__(self, target_console: Console, *, quiet: bool = False) -> None:
        self._console = target_console
        self._quiet = quiet
        self._start = time.monotonic()
        self._status: RichStatus | None = None

    def __enter__(self) -> _CliProgressReporter:
        self._start = time.monotonic()
        if not self._quiet and self._console.is_terminal:
            self._status = self._console.status("[cyan]Working...[/cyan]", spinner="dots")
            self._status.__enter__()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        if self._status is not None:
            self._status.__exit__(exc_type, exc_val, exc_tb)
            self._status = None

    def __call__(self, message: str) -> None:
        if self._quiet:
            return
        elapsed = max(0, int(time.monotonic() - self._start))
        minutes, seconds = divmod(elapsed, 60)
        safe_msg = escape(message)
        self._console.print(f"[dim][{minutes:02d}:{seconds:02d}][/dim] {safe_msg}")
        if self._status is not None:
            self._status.update(f"[cyan]{safe_msg}[/cyan]")


def _resolve_observability_options(
    ctx: typer.Context,
    *,
    log_format: LogFormat | None = None,
    log_level: str | None = None,
    log_file: Path | None = None,
    otel_exporter: OtelExporter | None = None,
    otel_traces_file: Path | None = None,
    otel_metrics_file: Path | None = None,
    otel_capture_content: bool | None = None,
) -> tuple[LogFormat, str, Path | None, OtelExporter, Path, Path, str, bool]:
    settings = get_settings()
    root_opts = ctx.find_object(_RootLogOptions) or _RootLogOptions()

    resolved_format: LogFormat = (
        log_format
        if log_format is not None
        else (root_opts.log_format or settings.weekly_menu_log_format)
    )
    resolved_level = (
        log_level
        if log_level is not None
        else (root_opts.log_level or settings.weekly_menu_log_level)
    ).strip().upper()
    if log_file is not None:
        resolved_file: Path | None = log_file
    elif root_opts.log_file is not None:
        resolved_file = root_opts.log_file
    else:
        resolved_file = settings.weekly_menu_log_file

    resolved_exporter: OtelExporter = (
        otel_exporter
        if otel_exporter is not None
        else (root_opts.otel_exporter or settings.weekly_menu_otel_exporter)
    )
    resolved_traces = (
        otel_traces_file
        if otel_traces_file is not None
        else (root_opts.otel_traces_file or settings.otel_traces_path)
    )
    resolved_metrics = (
        otel_metrics_file
        if otel_metrics_file is not None
        else (root_opts.otel_metrics_file or settings.otel_metrics_path)
    )
    if otel_capture_content is not None:
        resolved_capture = otel_capture_content
    elif root_opts.otel_capture_content is not None:
        resolved_capture = root_opts.otel_capture_content
    else:
        resolved_capture = settings.weekly_menu_otel_capture_content

    return (
        resolved_format,
        resolved_level,
        resolved_file,
        resolved_exporter,
        resolved_traces,
        resolved_metrics,
        settings.weekly_menu_otel_service_name,
        resolved_capture,
    )


@contextmanager
def _cli_logging_session(
    ctx: typer.Context,
    command: str,
    *,
    log_format: LogFormat | None = None,
    log_level: str | None = None,
    log_file: Path | None = None,
    otel_exporter: OtelExporter | None = None,
    otel_traces_file: Path | None = None,
    otel_metrics_file: Path | None = None,
    otel_capture_content: bool | None = None,
    quiet: bool = False,
    meta: dict[str, Any] | None = None,
) -> Iterator[tuple[_CliProgressReporter, LogFormat]]:
    (
        resolved_format,
        resolved_level,
        resolved_file,
        resolved_exporter,
        resolved_traces,
        resolved_metrics,
        service_name,
        resolved_capture,
    ) = _resolve_observability_options(
        ctx,
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        otel_capture_content=otel_capture_content,
    )
    configure_logging(
        log_format=resolved_format,
        log_level=resolved_level,
        log_file=resolved_file,
    )
    configure_telemetry(
        exporter=resolved_exporter,
        traces_file=resolved_traces,
        metrics_file=resolved_metrics,
        service_name=service_name,
        capture_content=resolved_capture,
    )
    started = time.monotonic()
    # Suppress Rich stderr progress when stderr is emitting structured JSON Lines.
    progress = _CliProgressReporter(
        err_console,
        quiet=quiet or resolved_format == "json",
    )
    span_name = f"weekly_menu.cli.{command.replace(' ', '_')}"
    try:
        with log_run_context(command) as run_id:
            exit_exc: typer.Exit | None = None
            try:
                span_attrs: dict[str, Any] = {
                    "weekly_menu.run_id": run_id,
                    "weekly_menu.command": command,
                    "weekly_menu.otel_exporter": resolved_exporter,
                    **{f"weekly_menu.{k}": v for k, v in (meta or {}).items()},
                }
                with start_span(span_name, attributes=span_attrs) as root_span:
                    log_event(
                        logger,
                        logging.INFO,
                        "cli.command.start",
                        f"Running weekly-menu {command}",
                        log_format=resolved_format,
                        log_level=resolved_level,
                        log_file=str(resolved_file) if resolved_file is not None else None,
                        otel_exporter=resolved_exporter,
                        **(meta or {}),
                    )
                    try:
                        yield progress, resolved_format
                    except typer.Exit as exc:
                        exit_exc = exc
                        duration_ms = round((time.monotonic() - started) * 1000, 1)
                        if exc.exit_code == 0:
                            record_command_duration(command, duration_ms, status="ok")
                            log_event(
                                logger,
                                logging.INFO,
                                "cli.command.complete",
                                f"Finished weekly-menu {command}",
                                duration_ms=duration_ms,
                            )
                        else:
                            cause = exc.__cause__
                            err_type = type(cause).__name__ if cause is not None else "Exit"
                            err_msg = (
                                str(cause) if cause is not None else f"exit code {exc.exit_code}"
                            )
                            set_span_attributes(root_span, {"error.type": err_type})
                            if cause is not None:
                                root_span.record_exception(cause)
                            root_span.set_status(Status(StatusCode.ERROR, err_msg))
                            record_command_duration(command, duration_ms, status="error")
                    except Exception:
                        duration_ms = round((time.monotonic() - started) * 1000, 1)
                        record_command_duration(command, duration_ms, status="error")
                        log_event(
                            logger,
                            logging.ERROR,
                            "cli.command.error",
                            f"Unhandled error in weekly-menu {command}",
                            exc_info=True,
                            duration_ms=duration_ms,
                        )
                        raise
                    else:
                        duration_ms = round((time.monotonic() - started) * 1000, 1)
                        record_command_duration(command, duration_ms, status="ok")
                        log_event(
                            logger,
                            logging.INFO,
                            "cli.command.complete",
                            f"Finished weekly-menu {command}",
                            duration_ms=duration_ms,
                        )
            finally:
                # Flush telemetry while run_id & command ContextVars are still active.
                shutdown_telemetry()
            if exit_exc is not None:
                raise exit_exc
    finally:
        shutdown_logging()


def _handle_expected_error(
    command: str,
    exc: Exception,
    resolved_format: LogFormat,
) -> None:
    log_event(
        logger,
        logging.ERROR,
        "cli.command.error",
        f"Command weekly-menu {command} failed: {exc}",
        error_type=type(exc).__name__,
        error_message=str(exc),
    )
    if resolved_format != "json":
        err_console.print(f"[red]Error:[/red] {exc}")
    raise typer.Exit(code=1) from exc


def _build_orchestrator(
    *,
    require_vertex_ai: bool = True,
    on_progress: ProgressCallback | None = None,
) -> WeeklyMenuOrchestrator:
    settings = get_settings()
    if require_vertex_ai:
        settings.validate_vertex_ai()
    store = LocalFileStateStore(
        settings.data_dir,
        max_history_weeks=settings.max_history_weeks,
    )
    return WeeklyMenuOrchestrator(settings=settings, store=store, on_progress=on_progress)


def _write_outputs(
    output_dir: Path | None,
    stem: str,
    fmt: Literal["md", "json", "both"],
    md_text: str,
    json_text: str,
) -> list[str]:
    written: list[str] = []
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if fmt in ("md", "both"):
            md_path = output_dir / f"{stem}.md"
            md_path.write_text(md_text, encoding="utf-8")
            written.append(str(md_path))
            console.print(f"Wrote Markdown to {md_path}")
        if fmt in ("json", "both"):
            json_path = output_dir / f"{stem}.json"
            json_path.write_text(json_text, encoding="utf-8")
            written.append(str(json_path))
            console.print(f"Wrote JSON to {json_path}")
        return written

    if fmt == "md":
        typer.echo(md_text)
    elif fmt == "json":
        typer.echo(json_text)
    else:
        typer.echo(md_text)
        typer.echo("\n---\n")
        typer.echo(json_text)
    return written


@app.callback()
def main(
    ctx: typer.Context,
    log_format: LogFormat | None = typer.Option(
        None,
        "--log-format",
        help="Stderr log format: text (Rich progress) or json (JSONL). Overrides .env.",
    ),
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = typer.Option(
        None,
        "--log-level",
        case_sensitive=False,
        help="Structured log verbosity (DEBUG includes full prompts/responses).",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Append structured JSON Lines logs to this file path.",
    ),
    otel_exporter: OtelExporter | None = typer.Option(
        None,
        "--otel-exporter",
        case_sensitive=False,
        help="Local OpenTelemetry exporter: file, console, both, or none.",
    ),
    otel_traces_file: Path | None = typer.Option(
        None,
        "--otel-traces-file",
        help="Path for local JSONL traces (default: <data_dir>/telemetry/traces.jsonl).",
    ),
    otel_metrics_file: Path | None = typer.Option(
        None,
        "--otel-metrics-file",
        help="Path for local JSONL metrics (default: <data_dir>/telemetry/metrics.jsonl).",
    ),
    otel_capture_content: bool | None = typer.Option(
        None,
        "--otel-capture-content/--no-otel-capture-content",
        help="Record prompt and completion content events on agent OpenTelemetry spans.",
    ),
) -> None:
    """Weekly menu planner CLI."""
    ctx.obj = _RootLogOptions(
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        otel_capture_content=otel_capture_content,
    )


@app.command()
def plan(
    ctx: typer.Context,
    week: str | None = typer.Option(None, "--week", help="Week start date (YYYY-MM-DD)."),
    notes: str | None = typer.Option(None, "--notes", help="Extra notes for this week."),
    fmt: Literal["md", "json", "both"] = typer.Option(
        "md",
        "--format",
        help="Output format: md, json, or both.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        "--output-dir",
        help="Directory to write menu.<ext> files instead of stdout.",
    ),
    refresh_cache: bool = typer.Option(
        False,
        "--refresh-cache",
        help="Ignore cached recipes in memory.json and re-search.",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress intermediate progress status on stderr.",
    ),
    log_format: LogFormat | None = typer.Option(
        None,
        "--log-format",
        help="Stderr log format: text (Rich progress) or json (JSONL).",
    ),
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = typer.Option(
        None,
        "--log-level",
        case_sensitive=False,
        help="Structured log verbosity (DEBUG includes full prompts/responses).",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Append structured JSON Lines logs to this file path.",
    ),
    otel_exporter: OtelExporter | None = typer.Option(
        None,
        "--otel-exporter",
        case_sensitive=False,
        help="Local OpenTelemetry exporter: file, console, both, or none.",
    ),
    otel_traces_file: Path | None = typer.Option(
        None,
        "--otel-traces-file",
        help="Path for local JSONL OpenTelemetry traces.",
    ),
    otel_metrics_file: Path | None = typer.Option(
        None,
        "--otel-metrics-file",
        help="Path for local JSONL OpenTelemetry metrics.",
    ),
) -> None:
    """Generate a verified 21-meal weekly plan."""
    with _cli_logging_session(
        ctx,
        "plan",
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        quiet=quiet,
        meta={
            "week": week,
            "output_format": fmt,
            "output_dir": str(output_dir) if output_dir is not None else None,
            "refresh_cache": refresh_cache,
        },
    ) as (progress, resolved_format):
        try:
            orchestrator = _build_orchestrator(require_vertex_ai=True, on_progress=progress)
            with progress:
                result = asyncio.run(
                    orchestrator.plan_week(
                        week_start=week,
                        user_notes=notes,
                        refresh_cache=refresh_cache,
                    )
                )
        except (PreferencesNotFoundError, ValueError, FileNotFoundError) as exc:
            _handle_expected_error("plan", exc, resolved_format)

        written = _write_outputs(
            output_dir,
            f"weekly-menu-{result.week_start}",
            fmt,
            render_markdown(result),
            render_json(result),
        )
        if written:
            log_event(
                logger,
                logging.INFO,
                "cli.output.written",
                "Wrote weekly plan output files",
                files=written,
            )


@app.command()
def find(
    ctx: typer.Context,
    dish: str = typer.Argument(..., help="Dish name to search and translate."),
    country: str = typer.Option(..., "--country", help="Origin country (e.g., Italy)."),
    lang: str = typer.Option(..., "--lang", help="Origin ISO 639-1 language code (e.g., it)."),
    cuisine: str | None = typer.Option(None, "--cuisine", help="Cuisine label (optional)."),
    native_name: str | None = typer.Option(
        None,
        "--native-name",
        help="Authentic dish name in the origin language (optional).",
    ),
    fmt: Literal["md", "json"] = typer.Option("md", "--format", help="Output format."),
    refresh_cache: bool = typer.Option(
        False,
        "--refresh-cache",
        help="Re-search even if cached in memory.json.",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress intermediate progress status on stderr.",
    ),
    log_format: LogFormat | None = typer.Option(
        None,
        "--log-format",
        help="Stderr log format: text (Rich progress) or json (JSONL).",
    ),
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = typer.Option(
        None,
        "--log-level",
        case_sensitive=False,
        help="Structured log verbosity (DEBUG includes full prompts/responses).",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Append structured JSON Lines logs to this file path.",
    ),
    otel_exporter: OtelExporter | None = typer.Option(
        None,
        "--otel-exporter",
        case_sensitive=False,
        help="Local OpenTelemetry exporter: file, console, both, or none.",
    ),
    otel_traces_file: Path | None = typer.Option(
        None,
        "--otel-traces-file",
        help="Path for local JSONL OpenTelemetry traces.",
    ),
    otel_metrics_file: Path | None = typer.Option(
        None,
        "--otel-metrics-file",
        help="Path for local JSONL OpenTelemetry metrics.",
    ),
) -> None:
    """Search a single native-language recipe, translate to English, and convert to metric."""
    with _cli_logging_session(
        ctx,
        "find",
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        quiet=quiet,
        meta={
            "dish": dish,
            "country": country,
            "lang": lang,
            "output_format": fmt,
            "refresh_cache": refresh_cache,
        },
    ) as (progress, resolved_format):
        try:
            orchestrator = _build_orchestrator(require_vertex_ai=True, on_progress=progress)
            with progress:
                recipe = asyncio.run(
                    orchestrator.find_recipe(
                        dish_name=dish,
                        origin_country=country,
                        origin_language=lang,
                        cuisine=cuisine,
                        native_name=native_name,
                        refresh_cache=refresh_cache,
                    )
                )
        except (PreferencesNotFoundError, ValueError, FileNotFoundError) as exc:
            _handle_expected_error("find", exc, resolved_format)

        if fmt == "json":
            typer.echo(render_json(recipe))
        else:
            typer.echo(render_single_recipe_markdown(recipe))


@app.command()
def swap(
    ctx: typer.Context,
    day: DayOfWeek = typer.Option(..., "--day", help="Day of week to swap."),
    slot: MealSlot = typer.Option(..., "--slot", help="Meal slot to swap."),
    reason: str = typer.Option(..., "--reason", help="Why this meal should be replaced."),
    fmt: Literal["md", "json"] = typer.Option("md", "--format", help="Output format."),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress intermediate progress status on stderr.",
    ),
    log_format: LogFormat | None = typer.Option(
        None,
        "--log-format",
        help="Stderr log format: text (Rich progress) or json (JSONL).",
    ),
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = typer.Option(
        None,
        "--log-level",
        case_sensitive=False,
        help="Structured log verbosity (DEBUG includes full prompts/responses).",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Append structured JSON Lines logs to this file path.",
    ),
    otel_exporter: OtelExporter | None = typer.Option(
        None,
        "--otel-exporter",
        case_sensitive=False,
        help="Local OpenTelemetry exporter: file, console, both, or none.",
    ),
    otel_traces_file: Path | None = typer.Option(
        None,
        "--otel-traces-file",
        help="Path for local JSONL OpenTelemetry traces.",
    ),
    otel_metrics_file: Path | None = typer.Option(
        None,
        "--otel-metrics-file",
        help="Path for local JSONL OpenTelemetry metrics.",
    ),
) -> None:
    """Replace a single meal slot in the latest weekly plan."""
    with _cli_logging_session(
        ctx,
        "swap",
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        quiet=quiet,
        meta={"day": day, "slot": slot, "output_format": fmt},
    ) as (progress, resolved_format):
        try:
            orchestrator = _build_orchestrator(require_vertex_ai=True, on_progress=progress)
            with progress:
                result = asyncio.run(orchestrator.swap_meal(day=day, slot=slot, reason=reason))
        except (PreferencesNotFoundError, ValueError, FileNotFoundError) as exc:
            _handle_expected_error("swap", exc, resolved_format)

        if fmt == "json":
            typer.echo(render_json(result))
        else:
            typer.echo(render_markdown(result))


@prefs_app.command("init")
def prefs_init(
    ctx: typer.Context,
    force: bool = typer.Option(False, "--force", help="Overwrite existing preferences.md."),
    log_format: LogFormat | None = typer.Option(
        None,
        "--log-format",
        help="Stderr log format: text or json (JSONL).",
    ),
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = typer.Option(
        None,
        "--log-level",
        case_sensitive=False,
        help="Structured log verbosity.",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Append structured JSON Lines logs to this file path.",
    ),
    otel_exporter: OtelExporter | None = typer.Option(
        None,
        "--otel-exporter",
        case_sensitive=False,
        help="Local OpenTelemetry exporter: file, console, both, or none.",
    ),
    otel_traces_file: Path | None = typer.Option(
        None,
        "--otel-traces-file",
        help="Path for local JSONL OpenTelemetry traces.",
    ),
    otel_metrics_file: Path | None = typer.Option(
        None,
        "--otel-metrics-file",
        help="Path for local JSONL OpenTelemetry metrics.",
    ),
) -> None:
    """Copy the starter preferences.md template into the local data folder."""
    with _cli_logging_session(
        ctx,
        "prefs init",
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        quiet=True,
        meta={"force": force},
    ) as (_, resolved_format):
        try:
            orchestrator = _build_orchestrator(require_vertex_ai=False)
            target = orchestrator.init_preferences(force=force)
        except (FileExistsError, FileNotFoundError) as exc:
            _handle_expected_error("prefs init", exc, resolved_format)
        console.print(f"Created starter preferences file at [bold]{target}[/bold].")


@prefs_app.command("show")
def prefs_show(
    ctx: typer.Context,
    log_format: LogFormat | None = typer.Option(
        None,
        "--log-format",
        help="Stderr log format: text or json (JSONL).",
    ),
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = typer.Option(
        None,
        "--log-level",
        case_sensitive=False,
        help="Structured log verbosity.",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Append structured JSON Lines logs to this file path.",
    ),
    otel_exporter: OtelExporter | None = typer.Option(
        None,
        "--otel-exporter",
        case_sensitive=False,
        help="Local OpenTelemetry exporter: file, console, both, or none.",
    ),
    otel_traces_file: Path | None = typer.Option(
        None,
        "--otel-traces-file",
        help="Path for local JSONL OpenTelemetry traces.",
    ),
    otel_metrics_file: Path | None = typer.Option(
        None,
        "--otel-metrics-file",
        help="Path for local JSONL OpenTelemetry metrics.",
    ),
) -> None:
    """Print raw preferences.md and currently cached parsed rules."""
    with _cli_logging_session(
        ctx,
        "prefs show",
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        quiet=True,
    ) as (_, resolved_format):
        try:
            orchestrator = _build_orchestrator(require_vertex_ai=False)
            raw_md, digest, memory = orchestrator.show_preferences()
        except PreferencesNotFoundError as exc:
            _handle_expected_error("prefs show", exc, resolved_format)

        console.print(f"[bold]preferences.md[/bold] (sha256: {digest[:12]}...)")
        typer.echo(raw_md)
        cache_status = "up to date" if memory.preferences_sha256 == digest else "stale / unparsed"
        console.print(f"\n[bold]Cached ParsedPreferences[/bold] ({cache_status}):")
        typer.echo(render_json(memory.parsed_preferences))


@prefs_app.command("parse")
def prefs_parse(
    ctx: typer.Context,
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress intermediate progress status on stderr.",
    ),
    log_format: LogFormat | None = typer.Option(
        None,
        "--log-format",
        help="Stderr log format: text (Rich progress) or json (JSONL).",
    ),
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] | None = typer.Option(
        None,
        "--log-level",
        case_sensitive=False,
        help="Structured log verbosity (DEBUG includes prompts/responses).",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Append structured JSON Lines logs to this file path.",
    ),
    otel_exporter: OtelExporter | None = typer.Option(
        None,
        "--otel-exporter",
        case_sensitive=False,
        help="Local OpenTelemetry exporter: file, console, both, or none.",
    ),
    otel_traces_file: Path | None = typer.Option(
        None,
        "--otel-traces-file",
        help="Path for local JSONL OpenTelemetry traces.",
    ),
    otel_metrics_file: Path | None = typer.Option(
        None,
        "--otel-metrics-file",
        help="Path for local JSONL OpenTelemetry metrics.",
    ),
) -> None:
    """Dry-run PreferencesParserAgent on your current preferences.md."""
    with _cli_logging_session(
        ctx,
        "prefs parse",
        log_format=log_format,
        log_level=log_level,
        log_file=log_file,
        otel_exporter=otel_exporter,
        otel_traces_file=otel_traces_file,
        otel_metrics_file=otel_metrics_file,
        quiet=quiet,
    ) as (progress, resolved_format):
        try:
            orchestrator = _build_orchestrator(require_vertex_ai=True, on_progress=progress)
            with progress:
                digest, parsed, _ = asyncio.run(orchestrator.parse_preferences_dry_run())
        except (PreferencesNotFoundError, ValueError) as exc:
            _handle_expected_error("prefs parse", exc, resolved_format)

        console.print(f"[bold]ParsedPreferences[/bold] (dry-run for sha256: {digest[:12]}...):")
        typer.echo(render_json(parsed))


@telemetry_app.command("traces")
def telemetry_traces(
    limit: int = typer.Option(20, "--limit", min=1, help="Maximum recent traces to show."),
    file: Path | None = typer.Option(
        None,
        "--file",
        help="Path to local JSONL traces file (defaults to configured traces path).",
    ),
    fmt: Literal["text", "json"] = typer.Option(
        "text",
        "--format",
        help="Output format: text (Rich table) or json.",
    ),
) -> None:
    """List recent locally recorded OpenTelemetry traces."""
    target = file or get_settings().otel_traces_path
    spans = load_jsonl(target)
    summaries = summarize_traces(spans)
    if fmt == "json":
        typer.echo(json.dumps(summaries[:limit], indent=2, ensure_ascii=False))
        return
    if not summaries:
        console.print(f"No traces found at [dim]{target}[/dim].")
        return
    render_traces_table(summaries, limit=limit, target_console=console)


@telemetry_app.command("show")
def telemetry_show(
    trace_id: str | None = typer.Argument(
        None,
        help="Trace ID or run ID prefix (defaults to the most recent trace).",
    ),
    file: Path | None = typer.Option(
        None,
        "--file",
        help="Path to local JSONL traces file (defaults to configured traces path).",
    ),
    fmt: Literal["text", "json"] = typer.Option(
        "text",
        "--format",
        help="Output format: text (Rich span waterfall) or json.",
    ),
) -> None:
    """Render the nested span waterfall for a local OpenTelemetry trace."""
    target = file or get_settings().otel_traces_path
    spans = load_jsonl(target)
    try:
        resolved_id, selected = select_trace_spans(spans, trace_id)
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc} (file: {target})")
        raise typer.Exit(code=1) from exc

    if fmt == "json":
        typer.echo(
            json.dumps(
                {"trace_id": resolved_id, "spans": selected},
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    render_trace_waterfall(resolved_id, selected, target_console=console)


@telemetry_app.command("metrics")
def telemetry_metrics(
    limit: int | None = typer.Option(
        None,
        "--limit",
        min=1,
        help="Aggregate only the N most recent metric snapshots (default: all).",
    ),
    file: Path | None = typer.Option(
        None,
        "--file",
        help="Path to local JSONL metrics file (defaults to configured metrics path).",
    ),
    fmt: Literal["text", "json"] = typer.Option(
        "text",
        "--format",
        help="Output format: text (Rich table) or json.",
    ),
) -> None:
    """Summarize locally recorded OpenTelemetry metrics."""
    target = file or get_settings().otel_metrics_path
    snapshots = load_jsonl(target)
    rows = aggregate_metrics(snapshots, limit=limit)
    if fmt == "json":
        typer.echo(json.dumps(rows, indent=2, ensure_ascii=False))
        return
    if not rows:
        console.print(f"No metrics found at [dim]{target}[/dim].")
        return
    used_count = len(snapshots[-limit:]) if limit is not None else len(snapshots)
    render_metrics_table(rows, snapshot_count=used_count, target_console=console)
