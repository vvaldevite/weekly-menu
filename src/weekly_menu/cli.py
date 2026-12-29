"""Typer CLI entrypoint for weekly-menu."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any, Literal

import typer
from rich.console import Console
from rich.markup import escape
from rich.status import Status

from weekly_menu.config import get_settings
from weekly_menu.formatter import render_json, render_markdown, render_single_recipe_markdown
from weekly_menu.orchestrator import ProgressCallback, WeeklyMenuOrchestrator
from weekly_menu.schemas import DayOfWeek, MealSlot
from weekly_menu.storage import LocalFileStateStore, PreferencesNotFoundError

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
app.add_typer(prefs_app, name="prefs")

console = Console()
err_console = Console(stderr=True)


class _CliProgressReporter:
    """Streams timestamped intermediate status updates (plus a TTY spinner) to stderr."""

    def __init__(self, target_console: Console, *, quiet: bool = False) -> None:
        self._console = target_console
        self._quiet = quiet
        self._start = time.monotonic()
        self._status: Status | None = None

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
) -> None:
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        if fmt in ("md", "both"):
            md_path = output_dir / f"{stem}.md"
            md_path.write_text(md_text, encoding="utf-8")
            console.print(f"Wrote Markdown to {md_path}")
        if fmt in ("json", "both"):
            json_path = output_dir / f"{stem}.json"
            json_path.write_text(json_text, encoding="utf-8")
            console.print(f"Wrote JSON to {json_path}")
        return

    if fmt == "md":
        typer.echo(md_text)
    elif fmt == "json":
        typer.echo(json_text)
    else:
        typer.echo(md_text)
        typer.echo("\n---\n")
        typer.echo(json_text)


@app.command()
def plan(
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
) -> None:
    """Generate a verified 21-meal weekly plan."""
    try:
        progress = _CliProgressReporter(err_console, quiet=quiet)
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
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    _write_outputs(
        output_dir,
        f"weekly-menu-{result.week_start}",
        fmt,
        render_markdown(result),
        render_json(result),
    )


@app.command()
def find(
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
) -> None:
    """Search a single native-language recipe, translate to English, and convert to metric."""
    try:
        progress = _CliProgressReporter(err_console, quiet=quiet)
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
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if fmt == "json":
        typer.echo(render_json(recipe))
    else:
        typer.echo(render_single_recipe_markdown(recipe))


@app.command()
def swap(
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
) -> None:
    """Replace a single meal slot in the latest weekly plan."""
    try:
        progress = _CliProgressReporter(err_console, quiet=quiet)
        orchestrator = _build_orchestrator(require_vertex_ai=True, on_progress=progress)
        with progress:
            result = asyncio.run(orchestrator.swap_meal(day=day, slot=slot, reason=reason))
    except (PreferencesNotFoundError, ValueError, FileNotFoundError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if fmt == "json":
        typer.echo(render_json(result))
    else:
        typer.echo(render_markdown(result))


@prefs_app.command("init")
def prefs_init(
    force: bool = typer.Option(False, "--force", help="Overwrite existing preferences.md."),
) -> None:
    """Copy the starter preferences.md template into the local data folder."""
    try:
        orchestrator = _build_orchestrator(require_vertex_ai=False)
        target = orchestrator.init_preferences(force=force)
    except (FileExistsError, FileNotFoundError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc
    console.print(f"Created starter preferences file at [bold]{target}[/bold].")


@prefs_app.command("show")
def prefs_show() -> None:
    """Print raw preferences.md and currently cached parsed rules."""
    try:
        orchestrator = _build_orchestrator(require_vertex_ai=False)
        raw_md, digest, memory = orchestrator.show_preferences()
    except PreferencesNotFoundError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold]preferences.md[/bold] (sha256: {digest[:12]}...)")
    typer.echo(raw_md)
    cache_status = "up to date" if memory.preferences_sha256 == digest else "stale / unparsed"
    console.print(f"\n[bold]Cached ParsedPreferences[/bold] ({cache_status}):")
    typer.echo(render_json(memory.parsed_preferences))


@prefs_app.command("parse")
def prefs_parse(
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress intermediate progress status on stderr.",
    ),
) -> None:
    """Dry-run PreferencesParserAgent on your current preferences.md."""
    try:
        progress = _CliProgressReporter(err_console, quiet=quiet)
        orchestrator = _build_orchestrator(require_vertex_ai=True, on_progress=progress)
        with progress:
            digest, parsed, _ = asyncio.run(orchestrator.parse_preferences_dry_run())
    except (PreferencesNotFoundError, ValueError) as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[bold]ParsedPreferences[/bold] (dry-run for sha256: {digest[:12]}...):")
    typer.echo(render_json(parsed))
