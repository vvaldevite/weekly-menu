"""CLI tests verifying intermediate status output on stderr and clean stdout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from weekly_menu import cli
from weekly_menu.config import Settings
from weekly_menu.orchestrator import ProgressCallback, WeeklyMenuOrchestrator
from weekly_menu.schemas import (
    ALL_DAYS,
    ALL_SLOTS,
    DishMetadata,
    MacroProfile,
    MetricIngredient,
    ParsedPreferences,
    PlannedMeal,
    RecipeResult,
    VerificationReport,
    WeeklyPlanDraft,
)
from weekly_menu.storage import LocalFileStateStore

runner = CliRunner()


class _StubRunner:
    """Minimal mocked ADK runner for CLI integration tests."""

    async def run_text(self, agent: Any, prompt: str) -> tuple[str, list[str]]:
        return "Original recipe: 400 g salmon, sea salt.", ["https://recipe.example.jp/salmon"]

    async def run_structured(self, agent: Any, prompt: str, schema: type[Any]) -> Any:
        meta = DishMetadata(
            origin_country="Japan",
            cuisine="Japanese",
            origin_language="ja",
            macros=MacroProfile(
                primary_macro="protein",
                macro_tags=["low_carb", "high_protein"],
                carbs_g=2.0,
                protein_g=36.0,
                fat_g=14.0,
                estimated_calories_kcal=300,
                estimation_source="recipe_ingredients",
            ),
        )
        if schema is ParsedPreferences:
            return ParsedPreferences(servings=2)
        if schema is WeeklyPlanDraft:
            meals = [
                PlannedMeal(
                    day=day,
                    slot=slot,
                    recipe_key="japan-grilled-salmon" if slot == "dinner" else f"simple-{slot}",
                    english_name="Grilled Salmon" if slot == "dinner" else f"Simple {slot}",
                    native_name="塩鮭" if slot == "dinner" else f"Simple {slot}",
                    metadata=meta,
                    estimated_minutes=15,
                    requires_recipe_search=(slot == "dinner"),
                )
                for day in ALL_DAYS
                for slot in ALL_SLOTS
            ]
            return WeeklyPlanDraft(week_start="2026-12-28", rationale="Stub plan", meals=meals)
        if schema is RecipeResult:
            return RecipeResult(
                recipe_key="japan-grilled-salmon",
                english_title="Grilled Salted Salmon",
                original_title="塩鮭",
                metadata=meta,
                source_url="https://recipe.example.jp/salmon",
                ingredients=[
                    MetricIngredient(
                        name_english="salmon",
                        quantity=400,
                        unit="g",
                        raw_english_text="400 g salmon fillets",
                    )
                ],
                steps=["Broil for 8 minutes."],
            )
        if schema is VerificationReport:
            return VerificationReport(issues=[])
        raise AssertionError(f"Unexpected schema: {schema}")


def test_cli_plan_streams_progress_to_stderr_and_keeps_stdout_clean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
        max_concurrency=3,
        max_swap_retries=2,
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Servings: 2\n")

    def _fake_build_orchestrator(
        *,
        require_vertex_ai: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> WeeklyMenuOrchestrator:
        return WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_StubRunner(),
            on_progress=on_progress,
        )

    monkeypatch.setattr(cli, "_build_orchestrator", _fake_build_orchestrator)

    result = runner.invoke(cli.app, ["plan", "--week", "2026-12-28", "--format", "json"])

    assert result.exit_code == 0, result.output
    # stdout must be pure, valid JSON with zero progress lines mixed in.
    parsed = json.loads(result.stdout)
    assert parsed["week_start"] == "2026-12-28"
    assert len(parsed["meals"]) == 21

    # stderr must contain timestamped intermediate progress updates.
    assert "Drafting 21-meal weekly plan" in result.stderr
    assert "Completed 1/1 recipes:" in result.stderr
    assert "Weekly menu plan for 2026-12-28 complete." in result.stderr


def test_cli_plan_quiet_suppresses_stderr_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Servings: 2\n")

    def _fake_build_orchestrator(
        *,
        require_vertex_ai: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> WeeklyMenuOrchestrator:
        return WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_StubRunner(),
            on_progress=on_progress,
        )

    monkeypatch.setattr(cli, "_build_orchestrator", _fake_build_orchestrator)

    result = runner.invoke(
        cli.app,
        ["plan", "--week", "2026-12-28", "--format", "json", "--quiet"],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["week_start"] == "2026-12-28"
    assert result.stderr.strip() == ""


def test_cli_progress_reporter_escapes_rich_markup() -> None:
    recording_console = Console(record=True, force_terminal=False)
    reporter = cli._CliProgressReporter(recording_console, quiet=False)
    with reporter:
        reporter("[1/2] Searching recipe (it): Pasta [al] limone...")

    rendered = recording_console.export_text()
    assert "[1/2] Searching recipe (it): Pasta [al] limone..." in rendered


def test_cli_plan_log_format_json_emits_pure_jsonl_on_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Servings: 2\n")

    def _fake_build_orchestrator(
        *,
        require_vertex_ai: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> WeeklyMenuOrchestrator:
        return WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_StubRunner(),
            on_progress=on_progress,
        )

    monkeypatch.setattr(cli, "_build_orchestrator", _fake_build_orchestrator)

    result = runner.invoke(
        cli.app,
        ["plan", "--week", "2026-12-28", "--format", "json", "--log-format", "json"],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["week_start"] == "2026-12-28"

    # Every single non-empty line on stderr must be valid JSON (no Rich progress text mixed in).
    stderr_lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(stderr_lines) >= 5
    records = [json.loads(line) for line in stderr_lines]
    run_ids = {rec["run_id"] for rec in records}
    assert len(run_ids) == 1
    events = [rec["event"] for rec in records]
    assert events[0] == "cli.command.start"
    assert "plan.complete" in events
    assert events[-1] == "cli.command.complete"


def test_cli_plan_log_file_keeps_rich_progress_and_writes_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    log_file = tmp_path / "logs" / "run.jsonl"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Servings: 2\n")

    def _fake_build_orchestrator(
        *,
        require_vertex_ai: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> WeeklyMenuOrchestrator:
        return WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_StubRunner(),
            on_progress=on_progress,
        )

    monkeypatch.setattr(cli, "_build_orchestrator", _fake_build_orchestrator)

    # Test root-level flags before subcommand as well.
    result = runner.invoke(
        cli.app,
        [
            "--log-file",
            str(log_file),
            "--log-level",
            "DEBUG",
            "plan",
            "--week",
            "2026-12-28",
            "--format",
            "json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["week_start"] == "2026-12-28"
    # Rich progress is still visible on stderr in default text mode.
    assert "Drafting 21-meal weekly plan" in result.stderr

    # Log file contains structured JSONL including DEBUG prompts.
    file_records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    file_events = [rec["event"] for rec in file_records]
    assert "cli.command.start" in file_events
    assert "agent.call.prompt" in file_events
    assert "cli.command.complete" in file_events


def test_cli_error_in_json_log_mode_keeps_stderr_valid_jsonl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "empty_data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)

    def _fake_build_orchestrator(
        *,
        require_vertex_ai: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> WeeklyMenuOrchestrator:
        return WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_StubRunner(),
            on_progress=on_progress,
        )

    monkeypatch.setattr(cli, "_build_orchestrator", _fake_build_orchestrator)

    result = runner.invoke(cli.app, ["plan", "--log-format", "json"])
    assert result.exit_code == 1
    records = [json.loads(line) for line in result.stderr.splitlines() if line.strip()]
    error_records = [rec for rec in records if rec["event"] == "cli.command.error"]
    assert len(error_records) == 1
    assert error_records[0]["error_type"] == "PreferencesNotFoundError"

