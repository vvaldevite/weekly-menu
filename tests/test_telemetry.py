"""Offline tests for standalone local OpenTelemetry tracing, metrics, and CLI viewer."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from google.adk.telemetry import _metrics as adk_metrics
from google.adk.telemetry import tracing as adk_tracing
from typer.testing import CliRunner

from weekly_menu import cli
from weekly_menu.config import Settings
from weekly_menu.logging_utils import configure_logging, log_run_context, shutdown_logging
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
    SlotRule,
    VerificationReport,
    WeeklyPlanDraft,
)
from weekly_menu.storage import LocalFileStateStore
from weekly_menu.telemetry import (
    configure_telemetry,
    shutdown_telemetry,
    start_span,
)
from weekly_menu.telemetry_view import (
    aggregate_metrics,
    load_jsonl,
    select_trace_spans,
    summarize_traces,
)

cli_runner = CliRunner()


def _meta(country: str, lang: str, tags: list[str], carbs: float, protein: float) -> DishMetadata:
    return DishMetadata(
        origin_country=country,
        cuisine=country,
        origin_language=lang,
        macros=MacroProfile(
            primary_macro="protein" if "high_protein" in tags else "carbohydrates",
            macro_tags=tags,  # type: ignore[arg-type]
            carbs_g=carbs,
            protein_g=protein,
            fat_g=12.0,
            estimated_calories_kcal=340,
            estimation_source="recipe_ingredients",
        ),
    )


class _OtelFakeRunner:
    """Offline mocked ADK runner that also triggers a hard-violation auto-swap."""

    async def run_text(self, agent: Any, prompt: str) -> tuple[str, list[str]]:
        if "Pasta al limone" in prompt:
            return "300 g spaghetti, lemon.", ["https://ricette.example.it/pasta"]
        if "Pollo" in prompt:
            return "400 g chicken breast, olive oil.", ["https://ricette.example.it/pollo"]
        return "400 g salmon, salt.", ["https://recipe.example.jp/salmon"]

    async def run_structured(self, agent: Any, prompt: str, schema: type[Any]) -> Any:
        if schema is ParsedPreferences:
            return ParsedPreferences(
                servings=2,
                slot_rules=[
                    SlotRule(
                        slot="dinner",
                        required_macro_tags=["low_carb"],
                        max_carbs_g=25.0,
                        raw_rule="Dinner: low-carb (<= 25g carbs)",
                    )
                ],
            )
        if schema is WeeklyPlanDraft:
            meals: list[PlannedMeal] = []
            for day in ALL_DAYS:
                for slot in ALL_SLOTS:
                    if day == "monday" and slot == "dinner":
                        meals.append(
                            PlannedMeal(
                                day=day,
                                slot=slot,
                                recipe_key="italy-lemon-pasta",
                                english_name="Lemon Pasta",
                                native_name="Pasta al limone",
                                metadata=_meta("Italy", "it", ["low_carb"], 18.0, 14.0),
                                estimated_minutes=20,
                                requires_recipe_search=True,
                            )
                        )
                    elif slot == "dinner":
                        meals.append(
                            PlannedMeal(
                                day=day,
                                slot=slot,
                                recipe_key="japan-salmon",
                                english_name="Grilled Salmon",
                                native_name="塩鮭",
                                metadata=_meta(
                                    "Japan", "ja", ["low_carb", "high_protein"], 2.0, 36.0
                                ),
                                estimated_minutes=15,
                                requires_recipe_search=True,
                            )
                        )
                    else:
                        meals.append(
                            PlannedMeal(
                                day=day,
                                slot=slot,
                                recipe_key=f"simple-{slot}",
                                english_name=f"Simple {slot}",
                                native_name=f"Simple {slot}",
                                metadata=_meta("Greece", "el", ["high_protein"], 10.0, 25.0),
                                estimated_minutes=10,
                                requires_recipe_search=False,
                            )
                        )
            return WeeklyPlanDraft(week_start="2026-12-28", rationale="OTel test", meals=meals)
        if schema is RecipeResult:
            if "italy-lemon-pasta" in prompt:
                return RecipeResult(
                    recipe_key="italy-lemon-pasta",
                    english_title="Lemon Pasta",
                    original_title="Pasta al limone",
                    metadata=_meta("Italy", "it", ["high_carb"], 58.0, 14.0),
                    source_url="https://ricette.example.it/pasta",
                    ingredients=[
                        MetricIngredient(
                            name_english="spaghetti",
                            quantity=300,
                            unit="g",
                            raw_english_text="300 g spaghetti",
                        )
                    ],
                    steps=["Boil pasta."],
                )
            if "italy-chicken" in prompt:
                return RecipeResult(
                    recipe_key="italy-chicken",
                    english_title="Grilled Chicken",
                    original_title="Pollo alla griglia",
                    metadata=_meta("Italy", "it", ["low_carb", "high_protein"], 3.0, 40.0),
                    source_url="https://ricette.example.it/pollo",
                    ingredients=[
                        MetricIngredient(
                            name_english="chicken breast",
                            quantity=400,
                            unit="g",
                            raw_english_text="400 g chicken breast",
                        )
                    ],
                    steps=["Grill chicken."],
                )
            return RecipeResult(
                recipe_key="japan-salmon",
                english_title="Grilled Salmon",
                original_title="塩鮭",
                metadata=_meta("Japan", "ja", ["low_carb", "high_protein"], 2.0, 36.0),
                source_url="https://recipe.example.jp/salmon",
                ingredients=[
                    MetricIngredient(
                        name_english="salmon",
                        quantity=400,
                        unit="g",
                        raw_english_text="400 g salmon",
                    )
                ],
                steps=["Broil salmon."],
            )
        if schema is PlannedMeal:
            return PlannedMeal(
                day="monday",
                slot="dinner",
                recipe_key="italy-chicken",
                english_name="Grilled Chicken",
                native_name="Pollo alla griglia",
                metadata=_meta("Italy", "it", ["low_carb", "high_protein"], 3.0, 40.0),
                estimated_minutes=20,
                requires_recipe_search=True,
            )
        if schema is VerificationReport:
            return VerificationReport(issues=[])
        raise AssertionError(f"Unexpected schema: {schema}")


class _FailingRunner(_OtelFakeRunner):
    async def run_structured(self, agent: Any, prompt: str, schema: type[Any]) -> Any:
        if schema is WeeklyPlanDraft:
            raise RuntimeError("simulated planner outage")
        return await super().run_structured(agent, prompt, schema)


async def test_local_otel_traces_metrics_and_log_correlation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    traces_file = tmp_path / "telemetry" / "traces.jsonl"
    metrics_file = tmp_path / "telemetry" / "metrics.jsonl"
    log_file = tmp_path / "logs" / "weekly-menu.jsonl"

    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
        max_concurrency=2,
        max_swap_retries=2,
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Dinner: low-carb\n")

    configure_logging(log_format="text", log_level="INFO", log_file=log_file)
    configure_telemetry(
        exporter="file",
        traces_file=traces_file,
        metrics_file=metrics_file,
        service_name="weekly-menu-test",
    )
    try:
        orchestrator = WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_OtelFakeRunner(),
        )
        with log_run_context("plan", run_id="otel-run-001"):
            with start_span(
                "weekly_menu.cli.plan",
                attributes={"weekly_menu.run_id": "otel-run-001", "weekly_menu.command": "plan"},
            ):
                await orchestrator.plan_week(week_start="2026-12-28")
            shutdown_telemetry()
    finally:
        shutdown_telemetry()
        shutdown_logging()

    spans = load_jsonl(traces_file)
    assert len(spans) >= 15

    # All spans belong to the single trace tree.
    trace_ids = {s["trace_id"] for s in spans}
    assert len(trace_ids) == 1
    trace_id = next(iter(trace_ids))
    assert len(trace_id) == 32

    span_by_id = {s["span_id"]: s for s in spans}
    span_names = {s["name"] for s in spans}
    for expected_span in (
        "weekly_menu.cli.plan",
        "weekly_menu.plan_week",
        "weekly_menu.preferences.parse",
        "weekly_menu.plan.draft",
        "weekly_menu.recipes.batch",
        "weekly_menu.recipe.pipeline",
        "weekly_menu.agent.menu_planner_agent",
        "weekly_menu.agent.recipe_search_agent",
        "weekly_menu.agent.recipe_translate_agent",
        "weekly_menu.verify",
        "weekly_menu.verify.deterministic",
        "weekly_menu.plan.swap_round",
        "weekly_menu.plan.slot_swap",
        "weekly_menu.memory.save",
    ):
        assert expected_span in span_names

    # Concurrent recipe.pipeline spans must be children of recipes.batch.
    pipeline_spans = [s for s in spans if s["name"] == "weekly_menu.recipe.pipeline"]
    assert len(pipeline_spans) == 3
    for ps in pipeline_spans:
        parent = span_by_id[ps["parent_span_id"]]
        assert parent["name"] == "weekly_menu.recipes.batch"
        assert ps["status"]["code"] == "OK"

    # Agent spans follow GenAI semantic conventions and hide prompt content by default.
    planner_span = next(s for s in spans if s["name"] == "weekly_menu.agent.menu_planner_agent")
    assert planner_span["kind"] == "CLIENT"
    assert planner_span["attributes"]["gen_ai.operation.name"] == "invoke_agent"
    assert planner_span["attributes"]["gen_ai.agent.name"] == "menu_planner_agent"
    assert planner_span["attributes"]["gen_ai.request.model"] == settings.gemini_planner_model
    assert planner_span["attributes"]["gen_ai.provider.name"] == "gcp.vertex_ai"
    assert planner_span["events"] == []

    # Structured JSON logs correlate to the exact OTel trace_id and span_ids.
    log_records = load_jsonl(log_file)
    assert len(log_records) > 5
    for rec in log_records:
        assert rec["trace_id"] == trace_id
        assert rec["span_id"] in span_by_id

    # Metrics snapshot was flushed locally with run correlation and DELTA measurements.
    metric_snapshots = load_jsonl(metrics_file)
    assert len(metric_snapshots) == 1
    assert metric_snapshots[0]["run_id"] == "otel-run-001"
    rows = aggregate_metrics(metric_snapshots)
    metric_names = {r["name"] for r in rows}
    for expected_metric in (
        "weekly_menu.agent.calls",
        "weekly_menu.agent.duration",
        "weekly_menu.recipes.cache",
        "weekly_menu.recipes.fetched",
        "weekly_menu.verification.issues",
        "weekly_menu.swaps",
    ):
        assert expected_metric in metric_names

    swap_rows = [r for r in rows if r["name"] == "weekly_menu.swaps"]
    assert sum(r["value"] for r in swap_rows) == 1

    # Second run reuses cache -> DELTA metrics should record cache hits and zero new fetches!
    configure_telemetry(
        exporter="file",
        traces_file=traces_file,
        metrics_file=metrics_file,
    )
    try:
        orchestrator = WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_OtelFakeRunner(),
        )
        with log_run_context("plan", run_id="otel-run-002"):
            await orchestrator.plan_week(week_start="2027-01-04")
            shutdown_telemetry()
    finally:
        shutdown_telemetry()

    snapshots_after = load_jsonl(metrics_file)
    assert len(snapshots_after) == 2
    second_run_rows = aggregate_metrics(snapshots_after, limit=1)
    cache_hits = [
        r for r in second_run_rows
        if r["name"] == "weekly_menu.recipes.cache" and r["attributes"].get("result") == "hit"
    ]
    assert cache_hits and cache_hits[0]["value"] >= 2
    assert not [r for r in second_run_rows if r["name"] == "weekly_menu.recipes.fetched"]


async def test_otel_captures_errors_and_optional_content_events(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    traces_file = tmp_path / "traces.jsonl"
    metrics_file = tmp_path / "metrics.jsonl"
    settings = Settings(weekly_menu_data_dir=data_dir, google_cloud_project="demo-project")
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Servings: 2\n")

    configure_telemetry(
        exporter="file",
        traces_file=traces_file,
        metrics_file=metrics_file,
        capture_content=True,
    )
    try:
        orchestrator = WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_FailingRunner(),
        )
        with pytest.raises(RuntimeError, match="simulated planner outage"):
            await orchestrator.plan_week(week_start="2026-12-28")
    finally:
        shutdown_telemetry()

    spans = load_jsonl(traces_file)
    prefs_span = next(
        s for s in spans if s["name"] == "weekly_menu.agent.preferences_parser_agent"
    )
    event_names = [e["name"] for e in prefs_span["events"]]
    assert "gen_ai.content.prompt" in event_names
    assert "gen_ai.content.completion" in event_names

    planner_span = next(s for s in spans if s["name"] == "weekly_menu.agent.menu_planner_agent")
    assert planner_span["status"]["code"] == "ERROR"
    assert planner_span["attributes"]["error.type"] == "RuntimeError"
    assert any(e["name"] == "exception" for e in planner_span["events"])

    rows = aggregate_metrics(load_jsonl(metrics_file))
    err_calls = [
        r for r in rows
        if r["name"] == "weekly_menu.agent.calls"
        and r["attributes"].get("gen_ai.agent.name") == "menu_planner_agent"
        and r["attributes"].get("status") == "error"
    ]
    assert len(err_calls) == 1 and err_calls[0]["value"] == 1


def test_google_adk_native_spans_and_metrics_flow_into_local_exporters(tmp_path: Path) -> None:
    traces_file = tmp_path / "traces.jsonl"
    metrics_file = tmp_path / "metrics.jsonl"

    configure_telemetry(
        exporter="file",
        traces_file=traces_file,
        metrics_file=metrics_file,
    )
    try:
        with start_span("weekly_menu.adk.session"):
            with adk_tracing.tracer.start_as_current_span("invoke_agent menu_planner_agent"):
                adk_metrics.record_agent_invocation_duration("menu_planner_agent", 0.35)
    finally:
        shutdown_telemetry()

    spans = load_jsonl(traces_file)
    adk_span = next(s for s in spans if s["name"] == "invoke_agent menu_planner_agent")
    parent_span = next(s for s in spans if s["name"] == "weekly_menu.adk.session")
    assert adk_span["scope"]["name"] == "gcp.vertex.agent"
    assert adk_span["trace_id"] == parent_span["trace_id"]
    assert adk_span["parent_span_id"] == parent_span["span_id"]

    rows = aggregate_metrics(load_jsonl(metrics_file))
    adk_metric = next(r for r in rows if r["name"] == "gen_ai.invoke_agent.duration")
    assert adk_metric["scope"] == "gcp.vertex.agent"
    assert adk_metric["count"] == 1


def test_exporter_modes_none_console_and_invalid(tmp_path: Path) -> None:
    traces_file = tmp_path / "should_not_exist_traces.jsonl"
    metrics_file = tmp_path / "should_not_exist_metrics.jsonl"

    with pytest.raises(ValueError, match="Invalid OpenTelemetry exporter"):
        configure_telemetry(exporter="otlp")  # type: ignore[arg-type]

    # Mode "none" creates zero files while still emitting valid trace/span IDs.
    log_buf = io.StringIO()
    configure_logging(log_format="json", log_level="INFO", stderr_stream=log_buf)
    configure_telemetry(
        exporter="none",
        traces_file=traces_file,
        metrics_file=metrics_file,
    )
    try:
        with start_span("weekly_menu.noop_export"):
            import logging

            from weekly_menu.logging_utils import log_event

            log_event(logging.getLogger("weekly_menu.test"), logging.INFO, "test.ev", "hi")
    finally:
        shutdown_telemetry()
        shutdown_logging()

    assert not traces_file.exists()
    assert not metrics_file.exists()
    logged = json.loads(log_buf.getvalue().strip())
    assert len(logged["trace_id"]) == 32
    assert len(logged["span_id"]) == 16

    # Mode "console" streams compact valid JSONL spans directly to stderr stream.
    console_buf = io.StringIO()
    configure_telemetry(exporter="console", stderr_stream=console_buf)
    try:
        with start_span("weekly_menu.console_test"):
            pass
    finally:
        shutdown_telemetry()

    lines = [json.loads(line) for line in console_buf.getvalue().splitlines() if line.strip()]
    assert any(
        line["signal"] == "span" and line["name"] == "weekly_menu.console_test"
        for line in lines
    )


def test_cli_otel_file_and_built_in_telemetry_viewer_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    traces_file = tmp_path / "otel" / "traces.jsonl"
    metrics_file = tmp_path / "otel" / "metrics.jsonl"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Dinner: low-carb\n")

    def _fake_build_orchestrator(
        *,
        require_vertex_ai: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> WeeklyMenuOrchestrator:
        return WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_OtelFakeRunner(),
            on_progress=on_progress,
        )

    monkeypatch.setattr(cli, "_build_orchestrator", _fake_build_orchestrator)

    plan_res = cli_runner.invoke(
        cli.app,
        [
            "plan",
            "--week",
            "2026-12-28",
            "--format",
            "json",
            "--otel-exporter",
            "file",
            "--otel-traces-file",
            str(traces_file),
            "--otel-metrics-file",
            str(metrics_file),
        ],
    )
    assert plan_res.exit_code == 0, plan_res.output
    assert json.loads(plan_res.stdout)["week_start"] == "2026-12-28"

    span_count_before_viewer = len(load_jsonl(traces_file))
    assert span_count_before_viewer >= 10

    # 1. `weekly-menu telemetry traces` (JSON + text)
    traces_json_res = cli_runner.invoke(
        cli.app,
        ["telemetry", "traces", "--file", str(traces_file), "--format", "json"],
    )
    assert traces_json_res.exit_code == 0, traces_json_res.output
    summaries = json.loads(traces_json_res.stdout)
    assert len(summaries) == 1
    assert summaries[0]["root_name"] == "weekly_menu.cli.plan"
    assert summaries[0]["status"] == "OK"
    trace_prefix = summaries[0]["trace_id"][:10]

    traces_text_res = cli_runner.invoke(
        cli.app,
        ["telemetry", "traces", "--file", str(traces_file)],
    )
    assert traces_text_res.exit_code == 0
    assert trace_prefix in traces_text_res.stdout

    # 2. `weekly-menu telemetry show` (default latest + prefix match + JSON)
    show_latest = cli_runner.invoke(
        cli.app,
        ["telemetry", "show", "--file", str(traces_file)],
    )
    assert show_latest.exit_code == 0
    assert "weekly_menu.cli.plan" in show_latest.stdout
    assert "weekly_menu.recipe.pipeline" in show_latest.stdout

    show_prefix_json = cli_runner.invoke(
        cli.app,
        ["telemetry", "show", trace_prefix, "--file", str(traces_file), "--format", "json"],
    )
    assert show_prefix_json.exit_code == 0
    shown = json.loads(show_prefix_json.stdout)
    assert shown["trace_id"] == summaries[0]["trace_id"]
    assert len(shown["spans"]) == span_count_before_viewer

    # 3. `weekly-menu telemetry metrics` (JSON + text)
    metrics_json_res = cli_runner.invoke(
        cli.app,
        ["telemetry", "metrics", "--file", str(metrics_file), "--format", "json"],
    )
    assert metrics_json_res.exit_code == 0
    metric_rows = json.loads(metrics_json_res.stdout)
    assert any(r["name"] == "weekly_menu.command.duration" for r in metric_rows)
    assert any(r["name"] == "weekly_menu.agent.calls" for r in metric_rows)

    metrics_text_res = cli_runner.invoke(
        cli.app,
        ["telemetry", "metrics", "--file", str(metrics_file)],
    )
    assert metrics_text_res.exit_code == 0
    assert "weekly_menu.agent.calls" in metrics_text_res.stdout

    # Inspecting telemetry must NOT emit extra spans into traces.jsonl!
    assert len(load_jsonl(traces_file)) == span_count_before_viewer


def test_cli_otel_console_keeps_stdout_clean_and_emits_spans_on_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Dinner: low-carb\n")

    def _fake_build_orchestrator(
        *,
        require_vertex_ai: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> WeeklyMenuOrchestrator:
        return WeeklyMenuOrchestrator(
            settings=settings,
            store=store,
            agent_runner=_OtelFakeRunner(),
            on_progress=on_progress,
        )

    monkeypatch.setattr(cli, "_build_orchestrator", _fake_build_orchestrator)

    res = cli_runner.invoke(
        cli.app,
        [
            "plan",
            "--week",
            "2026-12-28",
            "--format",
            "json",
            "--quiet",
            "--otel-exporter",
            "console",
        ],
    )
    assert res.exit_code == 0, res.output
    # stdout stays pure plan JSON!
    assert json.loads(res.stdout)["week_start"] == "2026-12-28"
    # stderr contains valid JSONL spans and metrics!
    stderr_records = [json.loads(line) for line in res.stderr.splitlines() if line.strip()]
    assert any(
        r.get("signal") == "span" and r.get("name") == "weekly_menu.cli.plan"
        for r in stderr_records
    )
    assert any(r.get("signal") == "metrics" for r in stderr_records)


def test_select_trace_spans_errors_for_missing_or_unknown() -> None:
    with pytest.raises(ValueError, match="No traces recorded"):
        select_trace_spans([])

    sample = [
        {
            "trace_id": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "span_id": "1111111111111111",
            "parent_span_id": None,
            "name": "root",
            "start_time_unix_nano": 1000,
            "end_time_unix_nano": 2000,
            "status": {"code": "OK"},
            "attributes": {"weekly_menu.run_id": "run-aaa"},
        }
    ]
    assert len(summarize_traces(sample)) == 1
    tid, matched = select_trace_spans(sample, "run-aaa")
    assert tid == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert len(matched) == 1

    with pytest.raises(ValueError, match="No trace matching"):
        select_trace_spans(sample, "zzz")
