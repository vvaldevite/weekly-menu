"""Orchestrator coordinating ADK agents, caching, bounded parallelism, verification, and swaps."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol, TypeVar

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
from opentelemetry.trace import SpanKind
from pydantic import BaseModel

from weekly_menu.agents import (
    NATIVE_RECIPE_KEYWORDS,
    build_planner_agent,
    build_prefs_parser_agent,
    build_recipe_search_agent,
    build_recipe_translate_agent,
    build_semantic_verifier_agent,
    build_swap_agent,
    extract_grounding_urls,
    verify_deterministic,
)
from weekly_menu.config import Settings
from weekly_menu.logging_utils import log_event
from weekly_menu.schemas import (
    DayOfWeek,
    DishMetadata,
    MacroProfile,
    MealSlot,
    MemoryDocument,
    MenuHistoryEntry,
    ParsedPreferences,
    PlannedMeal,
    RecipeResult,
    ResolvedMeal,
    VerificationIssue,
    VerificationReport,
    WeeklyPlanDraft,
    WeeklyPlanResult,
)
from weekly_menu.storage import StateStore
from weekly_menu.telemetry import (
    capture_content_enabled,
    record_agent_call,
    record_recipe_cache,
    record_recipe_fetched,
    record_swap,
    record_verification_issue,
    set_span_attributes,
    start_span,
)

T = TypeVar("T", bound=BaseModel)
ProgressCallback = Callable[[str], None]
logger = logging.getLogger(__name__)


def _elapsed_ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 1)

APP_NAME = "weekly_menu"
USER_ID = "local_user"
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def slugify_recipe_key(origin_country: str, dish_name: str) -> str:
    """Build a stable lowercase kebab-case slug for caching/deduplication."""
    raw = f"{origin_country}-{dish_name}".lower()
    slug = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    return slug or "dish"


def _strip_code_fence(text: str) -> str:
    match = _CODE_FENCE_RE.match(text)
    return match.group(1) if match else text.strip()


def _default_week_start() -> str:
    """Return the upcoming Monday (or today if Monday) in YYYY-MM-DD."""
    today = date.today()
    days_until_monday = (7 - today.weekday()) % 7
    if days_until_monday == 0:
        return today.isoformat()
    return (today + timedelta(days=days_until_monday)).isoformat()


def sanitize_source_url(recipe: RecipeResult, verified_urls: list[str]) -> RecipeResult:
    """Ensure source_url is strictly grounded in verified_urls (never hallucinated)."""
    deduped = list(dict.fromkeys(verified_urls))
    chosen = (
        recipe.source_url
        if recipe.source_url in deduped
        else (deduped[0] if deduped else None)
    )
    return recipe.model_copy(
        update={
            "verified_source_urls": deduped,
            "source_url": chosen,
        }
    )


class AgentRunnerProtocol(Protocol):
    """Abstraction over ADK Runner so unit tests can mock agent calls cleanly."""

    async def run_text(self, agent: LlmAgent, prompt: str) -> tuple[str, list[str]]:
        """Execute an agent and return (response_text, grounding_urls)."""
        ...

    async def run_structured(
        self,
        agent: LlmAgent,
        prompt: str,
        schema: type[T],
    ) -> T:
        """Execute an agent with output_schema and return a validated Pydantic model."""
        ...


class AdkAgentRunner:
    """Executes Google ADK LlmAgents with ephemeral InMemorySessionService sessions."""

    def __init__(self, app_name: str = APP_NAME, user_id: str = USER_ID) -> None:
        self.app_name = app_name
        self.user_id = user_id

    async def run_text(self, agent: LlmAgent, prompt: str) -> tuple[str, list[str]]:
        session_service = InMemorySessionService()
        session_id = f"{agent.name}-{uuid.uuid4().hex}"
        with start_span(
            "weekly_menu.adk.session",
            attributes={
                "gen_ai.agent.name": agent.name,
                "gen_ai.conversation.id": session_id,
            },
        ) as span:
            log_event(
                logger,
                logging.DEBUG,
                "adk.session.start",
                f"Created ephemeral ADK session {session_id}",
                agent_name=agent.name,
                session_id=session_id,
            )
            await session_service.create_session(
                app_name=self.app_name,
                user_id=self.user_id,
                session_id=session_id,
            )
            runner = Runner(
                agent=agent,
                app_name=self.app_name,
                session_service=session_service,
            )
            message = types.Content(role="user", parts=[types.Part(text=prompt)])

            text_chunks: list[str] = []
            grounding_urls: list[str] = []
            seen_urls: set[str] = set()

            async for event in runner.run_async(
                user_id=self.user_id,
                session_id=session_id,
                new_message=message,
            ):
                for url in extract_grounding_urls(event):
                    if url not in seen_urls:
                        seen_urls.add(url)
                        grounding_urls.append(url)
                content = getattr(event, "content", None)
                parts = getattr(content, "parts", None) or []
                if getattr(event, "is_final_response", lambda: False)():
                    for part in parts:
                        part_text = getattr(part, "text", None)
                        if part_text:
                            text_chunks.append(part_text)

            set_span_attributes(
                span,
                {"weekly_menu.grounding_url_count": len(grounding_urls)},
            )
            log_event(
                logger,
                logging.DEBUG,
                "adk.session.complete",
                f"Closed ephemeral ADK session {session_id}",
                agent_name=agent.name,
                session_id=session_id,
                grounding_url_count=len(grounding_urls),
            )
            return "\n".join(text_chunks).strip(), grounding_urls

    async def run_structured(
        self,
        agent: LlmAgent,
        prompt: str,
        schema: type[T],
    ) -> T:
        raw_text, _ = await self.run_text(agent, prompt)
        cleaned = _strip_code_fence(raw_text)
        return schema.model_validate_json(cleaned)


class WeeklyMenuOrchestrator:
    """Coordinates preference parsing, 21-meal planning, recipe search, verification, and swaps."""

    def __init__(
        self,
        settings: Settings,
        store: StateStore,
        agent_runner: AgentRunnerProtocol | None = None,
        *,
        template_path: Path | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.agent_runner = agent_runner or AdkAgentRunner()
        self.template_path = template_path or (
            Path(__file__).resolve().parents[2] / "templates" / "preferences.md"
        )
        self._on_progress = on_progress

    def _emit(self, message: str) -> None:
        if self._on_progress is not None:
            self._on_progress(message)

    async def _call_text_agent(
        self,
        agent: LlmAgent,
        prompt: str,
        **log_fields: Any,
    ) -> tuple[str, list[str]]:
        model_name = str(getattr(agent, "model", ""))
        provider = "gcp.vertex_ai" if self.settings.google_genai_use_vertexai else "google"
        span_attrs: dict[str, Any] = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent.name,
            "gen_ai.request.model": model_name,
            "gen_ai.provider.name": provider,
            "weekly_menu.agent.mode": "text",
            "weekly_menu.prompt_chars": len(prompt),
            **{f"weekly_menu.{k}": v for k, v in log_fields.items()},
        }
        started = time.monotonic()
        with start_span(
            f"weekly_menu.agent.{agent.name}",
            kind=SpanKind.CLIENT,
            attributes=span_attrs,
        ) as span:
            if capture_content_enabled() and span.is_recording():
                span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": prompt})
            log_event(
                logger,
                logging.INFO,
                "agent.call.start",
                f"Starting {agent.name}",
                agent_name=agent.name,
                model=model_name,
                mode="text",
                prompt_chars=len(prompt),
                **log_fields,
            )
            log_event(
                logger,
                logging.DEBUG,
                "agent.call.prompt",
                f"Prompt for {agent.name}",
                agent_name=agent.name,
                prompt=prompt,
                **log_fields,
            )
            try:
                raw_text, urls = await self.agent_runner.run_text(agent, prompt)
            except Exception:
                duration_ms = _elapsed_ms(started)
                record_agent_call(agent.name, model_name, "text", duration_ms, status="error")
                log_event(
                    logger,
                    logging.ERROR,
                    "agent.call.error",
                    f"Agent {agent.name} failed",
                    exc_info=True,
                    agent_name=agent.name,
                    model=model_name,
                    mode="text",
                    duration_ms=duration_ms,
                    **log_fields,
                )
                raise
            duration_ms = _elapsed_ms(started)
            record_agent_call(agent.name, model_name, "text", duration_ms, status="ok")
            set_span_attributes(
                span,
                {
                    "weekly_menu.response_chars": len(raw_text),
                    "weekly_menu.grounding_url_count": len(urls),
                },
            )
            if capture_content_enabled() and span.is_recording():
                span.add_event("gen_ai.content.completion", {"gen_ai.completion": raw_text})
            log_event(
                logger,
                logging.INFO,
                "agent.call.complete",
                f"Completed {agent.name}",
                agent_name=agent.name,
                model=model_name,
                mode="text",
                duration_ms=duration_ms,
                response_chars=len(raw_text),
                grounding_url_count=len(urls),
                **log_fields,
            )
            log_event(
                logger,
                logging.DEBUG,
                "agent.call.response",
                f"Response from {agent.name}",
                agent_name=agent.name,
                response_text=raw_text,
                grounding_urls=urls,
                **log_fields,
            )
            return raw_text, urls

    async def _call_structured_agent(
        self,
        agent: LlmAgent,
        prompt: str,
        schema: type[T],
        **log_fields: Any,
    ) -> T:
        model_name = str(getattr(agent, "model", ""))
        provider = "gcp.vertex_ai" if self.settings.google_genai_use_vertexai else "google"
        span_attrs: dict[str, Any] = {
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent.name,
            "gen_ai.request.model": model_name,
            "gen_ai.provider.name": provider,
            "weekly_menu.agent.mode": "structured",
            "weekly_menu.agent.schema": schema.__name__,
            "weekly_menu.prompt_chars": len(prompt),
            **{f"weekly_menu.{k}": v for k, v in log_fields.items()},
        }
        started = time.monotonic()
        with start_span(
            f"weekly_menu.agent.{agent.name}",
            kind=SpanKind.CLIENT,
            attributes=span_attrs,
        ) as span:
            if capture_content_enabled() and span.is_recording():
                span.add_event("gen_ai.content.prompt", {"gen_ai.prompt": prompt})
            log_event(
                logger,
                logging.INFO,
                "agent.call.start",
                f"Starting {agent.name}",
                agent_name=agent.name,
                model=model_name,
                mode="structured",
                schema=schema.__name__,
                prompt_chars=len(prompt),
                **log_fields,
            )
            log_event(
                logger,
                logging.DEBUG,
                "agent.call.prompt",
                f"Prompt for {agent.name}",
                agent_name=agent.name,
                schema=schema.__name__,
                prompt=prompt,
                **log_fields,
            )
            try:
                result = await self.agent_runner.run_structured(agent, prompt, schema)
            except Exception:
                duration_ms = _elapsed_ms(started)
                record_agent_call(
                    agent.name, model_name, "structured", duration_ms, status="error"
                )
                log_event(
                    logger,
                    logging.ERROR,
                    "agent.call.error",
                    f"Agent {agent.name} failed",
                    exc_info=True,
                    agent_name=agent.name,
                    model=model_name,
                    mode="structured",
                    schema=schema.__name__,
                    duration_ms=duration_ms,
                    **log_fields,
                )
                raise
            duration_ms = _elapsed_ms(started)
            record_agent_call(agent.name, model_name, "structured", duration_ms, status="ok")
            if capture_content_enabled() and span.is_recording():
                span.add_event(
                    "gen_ai.content.completion",
                    {"gen_ai.completion": result.model_dump_json()},
                )
            log_event(
                logger,
                logging.INFO,
                "agent.call.complete",
                f"Completed {agent.name}",
                agent_name=agent.name,
                model=model_name,
                mode="structured",
                schema=schema.__name__,
                duration_ms=duration_ms,
                **log_fields,
            )
            if logger.isEnabledFor(logging.DEBUG):
                log_event(
                    logger,
                    logging.DEBUG,
                    "agent.call.response",
                    f"Structured response from {agent.name}",
                    agent_name=agent.name,
                    schema=schema.__name__,
                    response=result.model_dump(mode="json"),
                    **log_fields,
                )
            return result

    @staticmethod
    def _format_recipe_status_summary(recipe: RecipeResult) -> str:
        macros = recipe.metadata.macros
        bits: list[str] = [recipe.metadata.origin_country]
        if macros.carbs_g is not None:
            bits.append(f"~{macros.carbs_g:g}g C")
        if macros.protein_g is not None:
            bits.append(f"~{macros.protein_g:g}g P")
        return ", ".join(bits)

    def init_preferences(self, *, force: bool = False) -> Path:
        """Copy starter preferences.md template into the local data directory."""
        target = self.settings.preferences_path
        if target.exists() and not force:
            raise FileExistsError(
                f"Preferences file already exists at '{target}'. Pass --force to overwrite."
            )
        if not self.template_path.exists():
            raise FileNotFoundError(f"Starter template not found at '{self.template_path}'.")
        content = self.template_path.read_text(encoding="utf-8")
        self.store.save_preferences_md(content)
        return target

    def show_preferences(self) -> tuple[str, str, MemoryDocument]:
        """Return raw preferences.md, its SHA-256 hash, and current memory.json."""
        raw_md, digest = self.store.load_preferences_md()
        memory = self.store.load_memory()
        return raw_md, digest, memory

    async def _ensure_parsed_preferences(
        self,
        raw_md: str,
        digest: str,
        memory: MemoryDocument,
        *,
        force: bool = False,
    ) -> tuple[ParsedPreferences, bool]:
        """Return (parsed_preferences, cache_hit). Re-parses only when hash changed."""
        with start_span(
            "weekly_menu.preferences.parse",
            attributes={
                "weekly_menu.preferences_sha256": digest,
                "weekly_menu.force_parse": force,
            },
        ) as span:
            if not force and memory.preferences_sha256 == digest:
                set_span_attributes(span, {"weekly_menu.cache_hit": True})
                self._emit(
                    f"Preferences unchanged (sha256 {digest[:8]}); using cached parsed rules."
                )
                log_event(
                    logger,
                    logging.INFO,
                    "preferences.cache_hit",
                    "Loaded parsed preferences from cache",
                    preferences_sha256=digest,
                )
                return memory.parsed_preferences, True

            started = time.monotonic()
            self._emit(
                f"Parsing preferences.md (sha256 {digest[:8]}) with "
                f"PreferencesParserAgent ({self.settings.gemini_planner_model})..."
            )
            parser_agent = build_prefs_parser_agent(
                self.settings.gemini_planner_model,
                default_low_carb_max_g=self.settings.default_low_carb_max_g,
            )
            prompt = f"Parse the following preferences.md document:\n\n{raw_md}"
            parsed = await self._call_structured_agent(
                parser_agent,
                prompt,
                ParsedPreferences,
                preferences_sha256=digest,
            )
            set_span_attributes(
                span,
                {
                    "weekly_menu.cache_hit": False,
                    "weekly_menu.servings": parsed.servings,
                    "weekly_menu.dietary_restrictions_count": len(parsed.dietary_restrictions),
                    "weekly_menu.allergies_count": len(parsed.allergies),
                    "weekly_menu.slot_rules_count": len(parsed.slot_rules),
                },
            )
            self._emit(
                f"Parsed preferences: {len(parsed.dietary_restrictions)} restriction(s), "
                f"{len(parsed.allergies)} allergy(ies), {len(parsed.slot_rules)} slot rule(s)."
            )
            log_event(
                logger,
                logging.INFO,
                "preferences.parsed",
                "Parsed preferences.md into structured rules",
                preferences_sha256=digest,
                servings=parsed.servings,
                dietary_restrictions_count=len(parsed.dietary_restrictions),
                allergies_count=len(parsed.allergies),
                slot_rules_count=len(parsed.slot_rules),
                duration_ms=_elapsed_ms(started),
            )
            return parsed, False

    async def parse_preferences_dry_run(self) -> tuple[str, ParsedPreferences, bool]:
        """Preview how PreferencesParserAgent interprets current preferences.md."""
        raw_md, digest = self.store.load_preferences_md()
        memory = self.store.load_memory()
        parsed, cache_hit = await self._ensure_parsed_preferences(
            raw_md,
            digest,
            memory,
            force=True,
        )
        return digest, parsed, cache_hit

    async def _run_recipe_pipeline(
        self,
        planned: PlannedMeal,
        servings: int,
        *,
        progress_prefix: str = "",
    ) -> RecipeResult:
        """Isolated native-language search -> structured English metric extraction."""
        started = time.monotonic()
        lang = planned.metadata.origin_language.lower()
        keyword = NATIVE_RECIPE_KEYWORDS.get(lang, "recipe")
        dish_label = (
            f"{planned.english_name} ({planned.native_name})"
            if planned.native_name and planned.native_name != planned.english_name
            else planned.english_name
        )

        with start_span(
            "weekly_menu.recipe.pipeline",
            attributes={
                "weekly_menu.recipe_key": planned.recipe_key,
                "weekly_menu.english_name": planned.english_name,
                "weekly_menu.origin_country": planned.metadata.origin_country,
                "weekly_menu.origin_language": lang,
                "weekly_menu.servings": servings,
            },
        ) as span:
            log_event(
                logger,
                logging.INFO,
                "recipe.pipeline.start",
                f"Starting recipe pipeline for {planned.recipe_key}",
                recipe_key=planned.recipe_key,
                english_name=planned.english_name,
                native_name=planned.native_name,
                origin_country=planned.metadata.origin_country,
                origin_language=lang,
                servings=servings,
            )
            self._emit(f"{progress_prefix}Searching recipe ({lang}): {dish_label}...")
            search_agent = build_recipe_search_agent(self.settings.gemini_search_model)
            search_prompt = (
                f"Find an authentic recipe for:\n"
                f"- English name: {planned.english_name}\n"
                f"- Native name: {planned.native_name}\n"
                f"- Origin country: {planned.metadata.origin_country}\n"
                f"- Cuisine: {planned.metadata.cuisine}\n"
                f"- Origin language (ISO 639-1): {lang}\n"
                f"- Suggested native recipe keyword: {keyword}\n"
                f"- Target servings: {servings}\n"
            )
            raw_findings, verified_urls = await self._call_text_agent(
                search_agent,
                search_prompt,
                recipe_key=planned.recipe_key,
                origin_language=lang,
            )

            self._emit(
                f"{progress_prefix}Translating to English & metric: {planned.english_name} "
                f"({len(verified_urls)} source URL(s))..."
            )
            translate_agent = build_recipe_translate_agent(self.settings.gemini_translate_model)
            translate_prompt = json.dumps(
                {
                    "recipe_key": planned.recipe_key,
                    "target_servings": servings,
                    "planned_metadata": planned.metadata.model_dump(mode="json"),
                    "verified_source_urls": verified_urls,
                    "raw_recipe_findings": raw_findings,
                },
                ensure_ascii=False,
                indent=2,
            )
            recipe = await self._call_structured_agent(
                translate_agent,
                translate_prompt,
                RecipeResult,
                recipe_key=planned.recipe_key,
                origin_language=lang,
            )
            recipe = sanitize_source_url(recipe, verified_urls)
            fallback = recipe.fallback_to_english or ("ENGLISH_FALLBACK_USED" in raw_findings)
            final_recipe = recipe.model_copy(
                update={
                    "recipe_key": planned.recipe_key,
                    "fallback_to_english": fallback,
                    "cached": False,
                    "fetched_at": datetime.now(UTC),
                }
            )
            macros = final_recipe.metadata.macros
            record_recipe_fetched(
                final_recipe.metadata.origin_country,
                final_recipe.metadata.origin_language,
                fallback_to_english=final_recipe.fallback_to_english,
            )
            set_span_attributes(
                span,
                {
                    "weekly_menu.grounding_url_count": len(final_recipe.verified_source_urls),
                    "weekly_menu.has_source_url": final_recipe.source_url is not None,
                    "weekly_menu.fallback_to_english": final_recipe.fallback_to_english,
                    "weekly_menu.macros.carbs_g": macros.carbs_g,
                    "weekly_menu.macros.protein_g": macros.protein_g,
                    "weekly_menu.macros.fat_g": macros.fat_g,
                    "weekly_menu.macros.calories_kcal": macros.estimated_calories_kcal,
                },
            )
            log_event(
                logger,
                logging.INFO,
                "recipe.pipeline.complete",
                f"Completed recipe pipeline for {planned.recipe_key}",
                recipe_key=planned.recipe_key,
                english_title=final_recipe.english_title,
                origin_country=final_recipe.metadata.origin_country,
                origin_language=final_recipe.metadata.origin_language,
                grounding_url_count=len(final_recipe.verified_source_urls),
                has_source_url=final_recipe.source_url is not None,
                fallback_to_english=final_recipe.fallback_to_english,
                carbs_g=macros.carbs_g,
                protein_g=macros.protein_g,
                fat_g=macros.fat_g,
                calories_kcal=macros.estimated_calories_kcal,
                duration_ms=_elapsed_ms(started),
            )
            return final_recipe

    async def find_recipe(
        self,
        dish_name: str,
        origin_country: str,
        origin_language: str,
        *,
        cuisine: str | None = None,
        native_name: str | None = None,
        save_to_cache: bool = True,
        refresh_cache: bool = False,
    ) -> RecipeResult:
        """Search, translate, metric-normalize, and cache a single recipe."""
        memory = self.store.load_memory()
        recipe_key = slugify_recipe_key(origin_country, dish_name)
        with start_span(
            "weekly_menu.find_recipe",
            attributes={
                "weekly_menu.recipe_key": recipe_key,
                "weekly_menu.origin_country": origin_country,
                "weekly_menu.origin_language": origin_language,
                "weekly_menu.refresh_cache": refresh_cache,
            },
        ) as span:
            if not refresh_cache and recipe_key in memory.recipe_cache:
                record_recipe_cache(hit=True)
                set_span_attributes(span, {"weekly_menu.cache_hit": True})
                self._emit(f"Recipe '{recipe_key}' loaded from cache.")
                log_event(
                    logger,
                    logging.INFO,
                    "recipe.cache_hit",
                    f"Loaded recipe '{recipe_key}' from local cache",
                    recipe_key=recipe_key,
                )
                cached = memory.recipe_cache[recipe_key]
                return cached.model_copy(update={"cached": True})

            record_recipe_cache(hit=False)
            set_span_attributes(span, {"weekly_menu.cache_hit": False})
            planned = PlannedMeal(
                day="monday",
                slot="dinner",
                recipe_key=recipe_key,
                english_name=dish_name,
                native_name=native_name or dish_name,
                metadata=DishMetadata(
                    origin_country=origin_country,
                    cuisine=cuisine or origin_country,
                    origin_language=origin_language,
                    macros=MacroProfile(primary_macro="balanced"),
                ),
                estimated_minutes=30,
                requires_recipe_search=True,
            )
            servings = memory.parsed_preferences.servings or 2
            recipe = await self._run_recipe_pipeline(planned, servings)
            self._emit(
                f"Recipe ready: {recipe.english_title} "
                f"({self._format_recipe_status_summary(recipe)})."
            )

            if save_to_cache:
                memory.recipe_cache[recipe_key] = recipe
                with start_span(
                    "weekly_menu.memory.save",
                    attributes={
                        "weekly_menu.cached_recipes": len(memory.recipe_cache),
                        "weekly_menu.history_weeks": len(memory.history),
                    },
                ):
                    self.store.save_memory(memory)
                self._emit(f"Saved '{recipe_key}' to {self.settings.memory_path}.")
                log_event(
                    logger,
                    logging.INFO,
                    "memory.saved",
                    f"Saved recipe '{recipe_key}' to memory",
                    memory_path=str(self.settings.memory_path),
                    cached_recipes=len(memory.recipe_cache),
                    history_weeks=len(memory.history),
                )
            return recipe

    async def _fetch_unique_recipes(
        self,
        meals: list[PlannedMeal],
        memory: MemoryDocument,
        servings: int,
        *,
        refresh_cache: bool = False,
    ) -> dict[str, RecipeResult]:
        """Deduplicate recipe_keys and fetch uncached recipes with bounded concurrency."""
        unique_meals: dict[str, PlannedMeal] = {}
        for meal in meals:
            if meal.requires_recipe_search and meal.recipe_key not in unique_meals:
                unique_meals[meal.recipe_key] = meal

        results: dict[str, RecipeResult] = {}
        to_fetch: list[PlannedMeal] = []
        for key, meal in unique_meals.items():
            if not refresh_cache and key in memory.recipe_cache:
                results[key] = memory.recipe_cache[key].model_copy(update={"cached": True})
            else:
                to_fetch.append(meal)

        cached_count = len(results)
        fetch_count = len(to_fetch)
        record_recipe_cache(hit=True, count=cached_count)
        record_recipe_cache(hit=False, count=fetch_count)

        with start_span(
            "weekly_menu.recipes.batch",
            attributes={
                "weekly_menu.unique_count": len(unique_meals),
                "weekly_menu.cached_count": cached_count,
                "weekly_menu.to_fetch_count": fetch_count,
                "weekly_menu.max_concurrency": self.settings.max_concurrency,
            },
        ):
            if fetch_count == 0:
                if cached_count > 0:
                    self._emit(f"All {cached_count} unique recipe(s) loaded from cache.")
                    log_event(
                        logger,
                        logging.INFO,
                        "recipes.batch.cache_hit_all",
                        "All unique recipes loaded from cache",
                        cached_count=cached_count,
                    )
                return results

            batch_started = time.monotonic()
            self._emit(
                f"Resolving {len(unique_meals)} unique recipe(s): {cached_count} cached, "
                f"{fetch_count} to search & translate "
                f"(max concurrency: {self.settings.max_concurrency})."
            )
            log_event(
                logger,
                logging.INFO,
                "recipes.batch.start",
                "Starting bounded recipe fan-out",
                unique_count=len(unique_meals),
                cached_count=cached_count,
                to_fetch_count=fetch_count,
                max_concurrency=self.settings.max_concurrency,
            )
            semaphore = asyncio.Semaphore(self.settings.max_concurrency)
            completed = 0

            async def _worker(index: int, item: PlannedMeal) -> tuple[str, RecipeResult]:
                nonlocal completed
                async with semaphore:
                    recipe = await self._run_recipe_pipeline(
                        item,
                        servings,
                        progress_prefix=f"[{index}/{fetch_count}] ",
                    )
                    completed += 1
                    summary = self._format_recipe_status_summary(recipe)
                    self._emit(
                        f"Completed {completed}/{fetch_count} recipes: "
                        f"{recipe.english_title} ({summary})."
                    )
                    return item.recipe_key, recipe

            fetched = await asyncio.gather(
                *(_worker(idx, item) for idx, item in enumerate(to_fetch, start=1))
            )
            for key, recipe in fetched:
                results[key] = recipe
                memory.recipe_cache[key] = recipe

            log_event(
                logger,
                logging.INFO,
                "recipes.batch.complete",
                "Completed bounded recipe fan-out",
                fetched_count=len(fetched),
                cached_count=cached_count,
                duration_ms=_elapsed_ms(batch_started),
            )
            return results

    async def _verify_meals(
        self,
        meals: list[ResolvedMeal],
        raw_md: str,
        prefs: ParsedPreferences,
    ) -> list[VerificationIssue]:
        """Run deterministic checks plus semantic LLM verification when nuanced rules exist."""
        started = time.monotonic()
        with start_span(
            "weekly_menu.verify",
            attributes={"weekly_menu.meal_count": len(meals)},
        ) as span:
            self._emit(
                f"Verifying {len(meals)} meal(s) (deterministic restriction, macro, "
                "country & metric checks)..."
            )
            det_started = time.monotonic()
            with start_span(
                "weekly_menu.verify.deterministic",
                attributes={"weekly_menu.meal_count": len(meals)},
            ) as det_span:
                issues = verify_deterministic(meals, prefs)
                det_hard = sum(1 for i in issues if i.severity == "hard")
                det_soft = len(issues) - det_hard
                set_span_attributes(
                    det_span,
                    {
                        "weekly_menu.hard_issues": det_hard,
                        "weekly_menu.soft_issues": det_soft,
                    },
                )

            needs_semantic = bool(
                prefs.dietary_restrictions
                or prefs.allergies
                or prefs.slot_rules
                or prefs.additional_notes
            )
            log_event(
                logger,
                logging.INFO,
                "verification.deterministic.complete",
                "Completed deterministic meal checks",
                meal_count=len(meals),
                hard_issues=det_hard,
                soft_issues=det_soft,
                needs_semantic=needs_semantic,
                duration_ms=_elapsed_ms(det_started),
            )
            if not needs_semantic:
                for (severity, category), count in Counter(
                    (i.severity, i.category) for i in issues
                ).items():
                    record_verification_issue(severity, category, count)
                set_span_attributes(
                    span,
                    {
                        "weekly_menu.hard_issues": det_hard,
                        "weekly_menu.soft_issues": det_soft,
                        "weekly_menu.semantic_ran": False,
                    },
                )
                self._emit(
                    f"Verification complete: {det_hard} hard issue(s), "
                    f"{det_soft} soft warning(s)."
                )
                log_event(
                    logger,
                    logging.INFO,
                    "verification.complete",
                    "Completed meal verification",
                    meal_count=len(meals),
                    hard_issues=det_hard,
                    soft_issues=det_soft,
                    semantic_ran=False,
                    categories=dict(Counter(i.category for i in issues)),
                    duration_ms=_elapsed_ms(started),
                )
                return issues

            self._emit(
                f"Deterministic checks found {det_hard} hard / {det_soft} soft issue(s). "
                f"Running SemanticVerifierAgent ({self.settings.gemini_planner_model})..."
            )
            verifier_agent = build_semantic_verifier_agent(self.settings.gemini_planner_model)
            compact_meals = [
                {
                    "day": rm.planned.day,
                    "slot": rm.planned.slot,
                    "recipe_key": rm.planned.recipe_key,
                    "english_name": rm.planned.english_name,
                    "origin_country": rm.effective_metadata.origin_country,
                    "macros": rm.effective_metadata.macros.model_dump(mode="json"),
                    "ingredients": (
                        [ing.raw_english_text for ing in rm.recipe.ingredients]
                        if rm.recipe is not None
                        else []
                    ),
                    "quick_description": rm.planned.quick_description,
                }
                for rm in meals
            ]
            prompt = json.dumps(
                {
                    "raw_preferences_md": raw_md,
                    "parsed_preferences": prefs.model_dump(mode="json"),
                    "meals": compact_meals,
                },
                ensure_ascii=False,
                indent=2,
            )
            report = await self._call_structured_agent(
                verifier_agent,
                prompt,
                VerificationReport,
                meal_count=len(meals),
            )
            combined = [*issues, *report.issues]
            hard_count = sum(1 for i in combined if i.severity == "hard")
            soft_count = len(combined) - hard_count
            for (severity, category), count in Counter(
                (i.severity, i.category) for i in combined
            ).items():
                record_verification_issue(severity, category, count)
            set_span_attributes(
                span,
                {
                    "weekly_menu.hard_issues": hard_count,
                    "weekly_menu.soft_issues": soft_count,
                    "weekly_menu.semantic_ran": True,
                    "weekly_menu.semantic_issues_added": len(report.issues),
                },
            )
            self._emit(
                f"Verification complete: {hard_count} hard issue(s), {soft_count} soft warning(s)."
            )
            log_event(
                logger,
                logging.INFO,
                "verification.complete",
                "Completed meal verification",
                meal_count=len(meals),
                hard_issues=hard_count,
                soft_issues=soft_count,
                semantic_ran=True,
                semantic_issues_added=len(report.issues),
                categories=dict(Counter(i.category for i in combined)),
                duration_ms=_elapsed_ms(started),
            )
            return combined

    def _attach_issues(
        self,
        meals: list[ResolvedMeal],
        issues: list[VerificationIssue],
    ) -> list[ResolvedMeal]:
        by_slot: dict[tuple[DayOfWeek, MealSlot], list[VerificationIssue]] = {}
        for issue in issues:
            by_slot.setdefault((issue.day, issue.slot), []).append(issue)
        return [
            rm.model_copy(update={"issues": by_slot.get((rm.planned.day, rm.planned.slot), [])})
            for rm in meals
        ]

    async def _request_swap(
        self,
        current: PlannedMeal,
        reason: str,
        raw_md: str,
        prefs: ParsedPreferences,
        existing_keys: list[str],
    ) -> PlannedMeal:
        swap_agent = build_swap_agent(self.settings.gemini_planner_model)
        prompt = json.dumps(
            {
                "target_day": current.day,
                "target_slot": current.slot,
                "rejected_meal": current.model_dump(mode="json"),
                "reason": reason,
                "existing_recipe_keys": existing_keys,
                "raw_preferences_md": raw_md,
                "parsed_preferences": prefs.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
        )
        replacement = await self._call_structured_agent(
            swap_agent,
            prompt,
            PlannedMeal,
            day=current.day,
            slot=current.slot,
            rejected_recipe_key=current.recipe_key,
        )
        return replacement.model_copy(update={"day": current.day, "slot": current.slot})

    async def plan_week(
        self,
        *,
        week_start: str | None = None,
        user_notes: str | None = None,
        refresh_cache: bool = False,
    ) -> WeeklyPlanResult:
        """Generate, fetch, verify, auto-swap hard violations, and save a 21-meal weekly plan."""
        plan_started = time.monotonic()
        target_week = week_start or _default_week_start()
        with start_span(
            "weekly_menu.plan_week",
            attributes={
                "weekly_menu.week_start": target_week,
                "weekly_menu.refresh_cache": refresh_cache,
                "weekly_menu.has_user_notes": bool(user_notes),
            },
        ) as plan_span:
            self._emit(f"Starting weekly menu plan for week of {target_week}...")
            log_event(
                logger,
                logging.INFO,
                "plan.start",
                f"Starting weekly menu plan for {target_week}",
                week_start=target_week,
                refresh_cache=refresh_cache,
                has_user_notes=bool(user_notes),
            )
            raw_md, digest = self.store.load_preferences_md()
            memory = self.store.load_memory()

            parsed_prefs, _ = await self._ensure_parsed_preferences(raw_md, digest, memory)
            recent_dish_keys = [
                key for entry in memory.history[-4:] for key in entry.dish_keys
            ]

            draft_started = time.monotonic()
            with start_span(
                "weekly_menu.plan.draft",
                attributes={"weekly_menu.week_start": target_week},
            ) as draft_span:
                self._emit(
                    f"Drafting 21-meal weekly plan with MenuPlannerAgent "
                    f"({self.settings.gemini_planner_model})..."
                )
                planner_agent = build_planner_agent(self.settings.gemini_planner_model)
                plan_prompt = json.dumps(
                    {
                        "week_start": target_week,
                        "raw_preferences_md": raw_md,
                        "parsed_preferences": parsed_prefs.model_dump(mode="json"),
                        "recent_history_dish_keys": sorted(set(recent_dish_keys)),
                        "extra_user_notes": user_notes or "",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                draft = await self._call_structured_agent(
                    planner_agent,
                    plan_prompt,
                    WeeklyPlanDraft,
                    week_start=target_week,
                )
                unique_search_keys = {
                    m.recipe_key for m in draft.meals if m.requires_recipe_search
                }
                simple_slots = sum(1 for m in draft.meals if not m.requires_recipe_search)
                set_span_attributes(
                    draft_span,
                    {
                        "weekly_menu.meal_count": len(draft.meals),
                        "weekly_menu.unique_search_recipes": len(unique_search_keys),
                        "weekly_menu.simple_slots": simple_slots,
                    },
                )
            self._emit(
                f"Drafted {len(draft.meals)} meals ({len(unique_search_keys)} unique recipe(s) "
                f"to resolve, {simple_slots} simple/no-search slot(s))."
            )
            log_event(
                logger,
                logging.INFO,
                "plan.drafted",
                f"Drafted {len(draft.meals)} meals for {draft.week_start}",
                week_start=draft.week_start,
                meal_count=len(draft.meals),
                unique_search_recipes=len(unique_search_keys),
                simple_slots=simple_slots,
                duration_ms=_elapsed_ms(draft_started),
            )

            recipe_map = await self._fetch_unique_recipes(
                draft.meals,
                memory,
                parsed_prefs.servings,
                refresh_cache=refresh_cache,
            )
            resolved: list[ResolvedMeal] = [
                ResolvedMeal(
                    planned=meal,
                    recipe=(
                        recipe_map.get(meal.recipe_key) if meal.requires_recipe_search else None
                    ),
                )
                for meal in draft.meals
            ]

            swap_events: list[str] = []
            issues = await self._verify_meals(resolved, raw_md, parsed_prefs)

            for attempt in range(self.settings.max_swap_retries):
                hard_by_slot: dict[tuple[DayOfWeek, MealSlot], list[VerificationIssue]] = {}
                for issue in issues:
                    if issue.severity == "hard":
                        hard_by_slot.setdefault((issue.day, issue.slot), []).append(issue)
                if not hard_by_slot:
                    break

                with start_span(
                    "weekly_menu.plan.swap_round",
                    attributes={
                        "weekly_menu.attempt": attempt + 1,
                        "weekly_menu.max_retries": self.settings.max_swap_retries,
                        "weekly_menu.violating_slot_count": len(hard_by_slot),
                    },
                ):
                    self._emit(
                        f"Auto-swap attempt {attempt + 1}/{self.settings.max_swap_retries}: "
                        f"replacing {len(hard_by_slot)} slot(s) with hard violations..."
                    )
                    log_event(
                        logger,
                        logging.INFO,
                        "plan.swap_round.start",
                        f"Starting auto-swap attempt {attempt + 1}",
                        attempt=attempt + 1,
                        max_retries=self.settings.max_swap_retries,
                        violating_slots=[f"{d}:{s}" for d, s in hard_by_slot],
                    )
                    new_resolved: list[ResolvedMeal] = []
                    existing_keys = [rm.planned.recipe_key for rm in resolved]
                    for rm in resolved:
                        slot_issues = hard_by_slot.get((rm.planned.day, rm.planned.slot))
                        if not slot_issues:
                            new_resolved.append(rm)
                            continue
                        reason = "; ".join(i.detail for i in slot_issues)
                        with start_span(
                            "weekly_menu.plan.slot_swap",
                            attributes={
                                "weekly_menu.attempt": attempt + 1,
                                "weekly_menu.day": rm.planned.day,
                                "weekly_menu.slot": rm.planned.slot,
                                "weekly_menu.old_recipe_key": rm.planned.recipe_key,
                            },
                        ) as slot_span:
                            self._emit(
                                f"Swapping {rm.planned.day} {rm.planned.slot} "
                                f"({rm.planned.english_name}): {reason}"
                            )
                            replacement = await self._request_swap(
                                rm.planned,
                                reason,
                                raw_md,
                                parsed_prefs,
                                existing_keys,
                            )
                            record_swap("auto", rm.planned.slot)
                            set_span_attributes(
                                slot_span,
                                {
                                    "weekly_menu.new_recipe_key": replacement.recipe_key,
                                    "weekly_menu.origin_country": (
                                        replacement.metadata.origin_country
                                    ),
                                },
                            )
                            self._emit(
                                f"Replacement chosen for {rm.planned.day} {rm.planned.slot}: "
                                f"{replacement.english_name} "
                                f"({replacement.metadata.origin_country})."
                            )
                            log_event(
                                logger,
                                logging.INFO,
                                "plan.slot.swapped",
                                f"Swapped {rm.planned.day} {rm.planned.slot}",
                                attempt=attempt + 1,
                                day=rm.planned.day,
                                slot=rm.planned.slot,
                                old_recipe_key=rm.planned.recipe_key,
                                old_dish=rm.planned.english_name,
                                new_recipe_key=replacement.recipe_key,
                                new_dish=replacement.english_name,
                                new_origin_country=replacement.metadata.origin_country,
                                reason=reason,
                            )
                            swap_events.append(
                                f"[attempt {attempt + 1}] {rm.planned.day} {rm.planned.slot}: "
                                f"{rm.planned.english_name} -> {replacement.english_name} "
                                f"({reason})"
                            )
                            existing_keys.append(replacement.recipe_key)

                            rep_recipe: RecipeResult | None = None
                            if replacement.requires_recipe_search:
                                rep_map = await self._fetch_unique_recipes(
                                    [replacement],
                                    memory,
                                    parsed_prefs.servings,
                                    refresh_cache=refresh_cache,
                                )
                                rep_recipe = rep_map.get(replacement.recipe_key)
                            new_resolved.append(
                                ResolvedMeal(planned=replacement, recipe=rep_recipe)
                            )

                    resolved = new_resolved
                    issues = await self._verify_meals(resolved, raw_md, parsed_prefs)

            resolved = self._attach_issues(resolved, issues)
            created_at = datetime.now(UTC)

            memory.preferences_sha256 = digest
            memory.parsed_preferences = parsed_prefs
            memory.history.append(
                MenuHistoryEntry(
                    week_start=draft.week_start,
                    created_at=created_at,
                    dish_keys=list(dict.fromkeys(rm.planned.recipe_key for rm in resolved)),
                    meals=[rm.planned for rm in resolved],
                )
            )
            self._emit(f"Saving weekly plan and recipe cache to {self.settings.memory_path}...")
            with start_span(
                "weekly_menu.memory.save",
                attributes={
                    "weekly_menu.cached_recipes": len(memory.recipe_cache),
                    "weekly_menu.history_weeks": len(memory.history),
                },
            ):
                self.store.save_memory(memory)
            hard_remaining = sum(1 for i in issues if i.severity == "hard")
            soft_remaining = len(issues) - hard_remaining
            set_span_attributes(
                plan_span,
                {
                    "weekly_menu.meal_count": len(resolved),
                    "weekly_menu.hard_issues": hard_remaining,
                    "weekly_menu.soft_issues": soft_remaining,
                    "weekly_menu.swap_count": len(swap_events),
                },
            )
            log_event(
                logger,
                logging.INFO,
                "memory.saved",
                "Saved weekly plan and recipe cache",
                memory_path=str(self.settings.memory_path),
                cached_recipes=len(memory.recipe_cache),
                history_weeks=len(memory.history),
            )
            log_event(
                logger,
                logging.INFO,
                "plan.complete",
                f"Completed weekly menu plan for {draft.week_start}",
                week_start=draft.week_start,
                meal_count=len(resolved),
                hard_issues=hard_remaining,
                soft_issues=soft_remaining,
                swap_count=len(swap_events),
                duration_ms=_elapsed_ms(plan_started),
            )
            self._emit(f"Weekly menu plan for {draft.week_start} complete.")

            return WeeklyPlanResult(
                week_start=draft.week_start,
                created_at=created_at,
                rationale=draft.rationale,
                preferences_sha256=digest,
                meals=resolved,
                issues=issues,
                swap_events=swap_events,
            )

    async def swap_meal(
        self,
        day: DayOfWeek,
        slot: MealSlot,
        reason: str,
    ) -> WeeklyPlanResult:
        """Replace a single slot in the latest week's history, re-fetch, verify, and save."""
        swap_started = time.monotonic()
        with start_span(
            "weekly_menu.swap_meal",
            attributes={"weekly_menu.day": day, "weekly_menu.slot": slot},
        ) as swap_span:
            self._emit(f"Loading latest weekly plan to swap {day} {slot}...")
            log_event(
                logger,
                logging.INFO,
                "swap.start",
                f"Starting manual swap for {day} {slot}",
                day=day,
                slot=slot,
                reason=reason,
            )
            raw_md, digest = self.store.load_preferences_md()
            memory = self.store.load_memory()
            if not memory.history:
                raise ValueError(
                    "No previous weekly plan found in memory.json. Run 'weekly-menu plan' first."
                )

            parsed_prefs, _ = await self._ensure_parsed_preferences(raw_md, digest, memory)
            latest = memory.history[-1]
            target_index = next(
                (i for i, m in enumerate(latest.meals) if m.day == day and m.slot == slot),
                None,
            )
            if target_index is None:
                raise ValueError(f"Slot {day}:{slot} not found in latest weekly plan.")

            current = latest.meals[target_index]
            existing_keys = [m.recipe_key for m in latest.meals]
            self._emit(
                f"Swapping {day} {slot} ({current.english_name}) with SwapAgent "
                f"({self.settings.gemini_planner_model})..."
            )
            replacement = await self._request_swap(
                current, reason, raw_md, parsed_prefs, existing_keys
            )
            record_swap("manual", slot)
            self._emit(
                f"Replacement chosen for {day} {slot}: "
                f"{replacement.english_name} ({replacement.metadata.origin_country})."
            )

            updated_meals = list(latest.meals)
            updated_meals[target_index] = replacement

            recipe_map = await self._fetch_unique_recipes(
                updated_meals,
                memory,
                parsed_prefs.servings,
            )
            resolved = [
                ResolvedMeal(
                    planned=meal,
                    recipe=(
                        recipe_map.get(meal.recipe_key) if meal.requires_recipe_search else None
                    ),
                )
                for meal in updated_meals
            ]
            issues = await self._verify_meals(resolved, raw_md, parsed_prefs)
            resolved = self._attach_issues(resolved, issues)

            created_at = datetime.now(UTC)
            memory.preferences_sha256 = digest
            memory.parsed_preferences = parsed_prefs
            memory.history[-1] = MenuHistoryEntry(
                week_start=latest.week_start,
                created_at=created_at,
                dish_keys=list(dict.fromkeys(rm.planned.recipe_key for rm in resolved)),
                meals=[rm.planned for rm in resolved],
            )
            self._emit(f"Saving updated weekly plan to {self.settings.memory_path}...")
            with start_span(
                "weekly_menu.memory.save",
                attributes={
                    "weekly_menu.cached_recipes": len(memory.recipe_cache),
                    "weekly_menu.history_weeks": len(memory.history),
                },
            ):
                self.store.save_memory(memory)
            hard_remaining = sum(1 for i in issues if i.severity == "hard")
            soft_remaining = len(issues) - hard_remaining
            set_span_attributes(
                swap_span,
                {
                    "weekly_menu.week_start": latest.week_start,
                    "weekly_menu.old_recipe_key": current.recipe_key,
                    "weekly_menu.new_recipe_key": replacement.recipe_key,
                    "weekly_menu.hard_issues": hard_remaining,
                    "weekly_menu.soft_issues": soft_remaining,
                },
            )
            log_event(
                logger,
                logging.INFO,
                "memory.saved",
                "Saved updated weekly plan after swap",
                memory_path=str(self.settings.memory_path),
                cached_recipes=len(memory.recipe_cache),
                history_weeks=len(memory.history),
            )
            log_event(
                logger,
                logging.INFO,
                "swap.complete",
                f"Completed manual swap for {day} {slot}",
                week_start=latest.week_start,
                day=day,
                slot=slot,
                old_recipe_key=current.recipe_key,
                new_recipe_key=replacement.recipe_key,
                hard_issues=hard_remaining,
                soft_issues=soft_remaining,
                duration_ms=_elapsed_ms(swap_started),
            )
            self._emit(f"Swap complete for {day} {slot}.")

            return WeeklyPlanResult(
                week_start=latest.week_start,
                created_at=created_at,
                rationale=(
                    f"Swapped {day} {slot}: {current.english_name} -> "
                    f"{replacement.english_name} ({reason})"
                ),
                preferences_sha256=digest,
                meals=resolved,
                issues=issues,
                swap_events=[
                    f"{day} {slot}: {current.english_name} -> "
                    f"{replacement.english_name} ({reason})"
                ],
            )
