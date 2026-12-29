"""Unit tests for structured JSON logging utilities and orchestrator telemetry."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import pytest

from weekly_menu.config import Settings
from weekly_menu.logging_utils import (
    configure_logging,
    log_event,
    log_run_context,
    shutdown_logging,
)
from weekly_menu.orchestrator import WeeklyMenuOrchestrator
from weekly_menu.schemas import (
    ALL_DAYS,
    ALL_SLOTS,
    DishMetadata,
    MacroProfile,
    MetricIngredient,
    ParsedPreferences,
    PlannedMeal,
    RecipeResult,
    SlotRule,
    VerificationReport,
    WeeklyPlanDraft,
)
from weekly_menu.storage import LocalFileStateStore


class _TelemetryFakeRunner:
    """Mocked runner exercising planner, recipe pipeline, verifier, and swap logging."""

    async def run_text(self, agent: Any, prompt: str) -> tuple[str, list[str]]:
        return "300 g chicken breast, olive oil, lemon.", ["https://example.it/pollo"]

    async def run_structured(self, agent: Any, prompt: str, schema: type[Any]) -> Any:
        meta = DishMetadata(
            origin_country="Italy",
            cuisine="Italian",
            origin_language="it",
            macros=MacroProfile(
                primary_macro="protein",
                macro_tags=["low_carb", "high_protein"],
                carbs_g=4.0,
                protein_g=38.0,
                fat_g=11.0,
                estimated_calories_kcal=290,
                estimation_source="recipe_ingredients",
            ),
        )
        if schema is ParsedPreferences:
            return ParsedPreferences(
                servings=2,
                slot_rules=[
                    SlotRule(
                        slot="dinner",
                        required_macro_tags=["low_carb"],
                        max_carbs_g=25.0,
                        raw_rule="Dinner: low-carb",
                    )
                ],
            )
        if schema is WeeklyPlanDraft:
            meals = [
                PlannedMeal(
                    day=day,
                    slot=slot,
                    recipe_key="italy-pollo" if slot == "dinner" else f"simple-{slot}",
                    english_name="Lemon Chicken" if slot == "dinner" else f"Simple {slot}",
                    native_name="Pollo al limone" if slot == "dinner" else f"Simple {slot}",
                    metadata=meta,
                    estimated_minutes=20,
                    requires_recipe_search=(slot == "dinner"),
                )
                for day in ALL_DAYS
                for slot in ALL_SLOTS
            ]
            return WeeklyPlanDraft(week_start="2026-12-28", rationale="Test", meals=meals)
        if schema is RecipeResult:
            return RecipeResult(
                recipe_key="italy-pollo",
                english_title="Lemon Chicken",
                original_title="Pollo al limone",
                metadata=meta,
                source_url="https://example.it/pollo",
                ingredients=[
                    MetricIngredient(
                        name_english="chicken breast",
                        quantity=300,
                        unit="g",
                        raw_english_text="300 g chicken breast",
                    )
                ],
                steps=["Sear chicken until cooked through."],
            )
        if schema is VerificationReport:
            return VerificationReport(issues=[])
        raise AssertionError(f"Unexpected schema: {schema}")


def test_json_formatter_emits_valid_json_with_run_context_and_errors() -> None:
    buf = io.StringIO()
    configure_logging(log_format="json", log_level="INFO", stderr_stream=buf)
    try:
        pkg_logger = logging.getLogger("weekly_menu.test")
        with log_run_context("plan", run_id="abc123def456"):
            log_event(
                pkg_logger,
                logging.INFO,
                "agent.call.complete",
                "Completed agent",
                agent_name="menu_planner_agent",
                duration_ms=42.5,
            )
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                log_event(
                    pkg_logger,
                    logging.ERROR,
                    "agent.call.error",
                    "Agent failed",
                    exc_info=True,
                    agent_name="menu_planner_agent",
                )
    finally:
        shutdown_logging()

    lines = [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2

    info_rec, err_rec = lines
    assert info_rec["severity"] == "INFO"
    assert info_rec["run_id"] == "abc123def456"
    assert info_rec["command"] == "plan"
    assert info_rec["event"] == "agent.call.complete"
    assert info_rec["agent_name"] == "menu_planner_agent"
    assert info_rec["duration_ms"] == 42.5
    assert "timestamp" in info_rec

    assert err_rec["severity"] == "ERROR"
    assert err_rec["event"] == "agent.call.error"
    assert err_rec["error"]["type"] == "RuntimeError"
    assert err_rec["error"]["message"] == "boom"
    assert "RuntimeError: boom" in err_rec["error"]["traceback"]


def test_invalid_log_level_raises() -> None:
    with pytest.raises(ValueError, match="Invalid log level"):
        configure_logging(log_format="json", log_level="VERBOSE")


async def test_orchestrator_logs_operational_telemetry_and_hides_prompts_at_info(
    tmp_path: Path,
) -> None:
    log_path = tmp_path / "logs" / "weekly-menu.jsonl"
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Dinner: low-carb\n")

    configure_logging(log_format="text", log_level="INFO", log_file=log_path)
    try:
        orchestrator = WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_TelemetryFakeRunner(),
        )
        with log_run_context("plan", run_id="run-info-1"):
            await orchestrator.plan_week(week_start="2026-12-28")
    finally:
        shutdown_logging()

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    events = [r["event"] for r in records]

    # Every record carries the correlated run_id and command (even inside concurrent workers).
    assert all(r["run_id"] == "run-info-1" and r["command"] == "plan" for r in records)

    # Operational lifecycle events are recorded.
    for expected in (
        "plan.start",
        "preferences.parsed",
        "plan.drafted",
        "recipes.batch.start",
        "recipe.pipeline.start",
        "agent.call.start",
        "agent.call.complete",
        "recipe.pipeline.complete",
        "recipes.batch.complete",
        "verification.deterministic.complete",
        "verification.complete",
        "memory.saved",
        "plan.complete",
    ):
        assert expected in events

    # Prompts/responses must NOT be emitted at INFO level.
    assert "agent.call.prompt" not in events
    assert "agent.call.response" not in events

    # Agent completion telemetry includes model and duration_ms.
    agent_completes = [r for r in records if r["event"] == "agent.call.complete"]
    assert any(r["agent_name"] == "recipe_search_agent" for r in agent_completes)
    for rec in agent_completes:
        assert isinstance(rec["duration_ms"], (int, float))
        assert rec["model"] == settings.gemini_planner_model


async def test_orchestrator_logs_prompts_and_responses_at_debug(tmp_path: Path) -> None:
    log_path = tmp_path / "debug.jsonl"
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Dinner: low-carb\n")

    configure_logging(log_format="text", log_level="DEBUG", log_file=log_path)
    try:
        orchestrator = WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_TelemetryFakeRunner(),
        )
        with log_run_context("plan", run_id="run-debug-1"):
            await orchestrator.plan_week(week_start="2026-12-28")
    finally:
        shutdown_logging()

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    events = [r["event"] for r in records]
    assert "agent.call.prompt" in events
    assert "agent.call.response" in events
    prompt_rec = next(r for r in records if r["event"] == "agent.call.prompt")
    assert "prompt" in prompt_rec and len(prompt_rec["prompt"]) > 0
