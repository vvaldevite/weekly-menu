"""Unit tests for Pydantic schemas and 21-slot validation."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from weekly_menu.schemas import (
    ALL_DAYS,
    ALL_SLOTS,
    DishMetadata,
    MacroProfile,
    MemoryDocument,
    MenuHistoryEntry,
    MetricIngredient,
    PlannedMeal,
    RecipeResult,
    WeeklyPlanDraft,
)


def _make_meal(day: str, slot: str, key: str = "italy-dish") -> PlannedMeal:
    return PlannedMeal(
        day=day,  # type: ignore[arg-type]
        slot=slot,  # type: ignore[arg-type]
        recipe_key=key,
        english_name=f"{day} {slot} dish",
        native_name="Piatto",
        metadata=DishMetadata(
            origin_country="Italy",
            cuisine="Italian",
            origin_language="it",
            macros=MacroProfile(
                primary_macro="protein",
                macro_tags=["low_carb", "high_protein"],
                carbs_g=12.0,
                protein_g=35.0,
                fat_g=18.0,
                estimated_calories_kcal=350,
            ),
        ),
        estimated_minutes=25,
    )


def test_weekly_plan_draft_requires_all_21_slots() -> None:
    meals = [_make_meal(d, s, f"{d}-{s}") for d in ALL_DAYS for s in ALL_SLOTS]
    draft = WeeklyPlanDraft(week_start="2026-12-28", rationale="Balanced week", meals=meals)
    assert len(draft.meals) == 21


def test_weekly_plan_draft_rejects_missing_slot() -> None:
    meals = [_make_meal(d, s, f"{d}-{s}") for d in ALL_DAYS for s in ALL_SLOTS][:-1]
    with pytest.raises(ValidationError, match="missing required meal slots"):
        WeeklyPlanDraft(week_start="2026-12-28", rationale="Missing one", meals=meals)


def test_weekly_plan_draft_rejects_duplicate_slot() -> None:
    meals = [_make_meal(d, s, f"{d}-{s}") for d in ALL_DAYS for s in ALL_SLOTS]
    meals[-1] = _make_meal("monday", "breakfast", "dupe-key")
    with pytest.raises(ValidationError, match="Duplicate meal slots"):
        WeeklyPlanDraft(week_start="2026-12-28", rationale="Dupe slot", meals=meals)


def test_metric_ingredient_rejects_imperial_unit() -> None:
    with pytest.raises(ValidationError):
        MetricIngredient(
            name_english="flour",
            quantity=1.0,
            unit="cup",  # type: ignore[arg-type]
            raw_english_text="1 cup flour",
        )


def test_memory_document_round_trip() -> None:
    meal = _make_meal("monday", "dinner", "italy-parmigiana")
    recipe = RecipeResult(
        recipe_key="italy-parmigiana",
        english_title="Eggplant Parmesan",
        original_title="Melanzane alla Parmigiana",
        metadata=meal.metadata.model_copy(
            update={
                "macros": meal.metadata.macros.model_copy(
                    update={"estimation_source": "recipe_ingredients"}
                )
            }
        ),
        source_url="https://example.it/parmigiana",
        verified_source_urls=["https://example.it/parmigiana"],
        servings=2,
        prep_minutes=20,
        cook_minutes=35,
        oven_temp_c=180,
        ingredients=[
            MetricIngredient(
                name_english="eggplant",
                original_term="melanzane",
                quantity=500,
                unit="g",
                raw_english_text="500 g eggplant, sliced",
            )
        ],
        steps=["Bake at 180°C for 35 minutes."],
    )
    doc = MemoryDocument(
        preferences_sha256="abc123",
        history=[
            MenuHistoryEntry(
                week_start="2026-12-28",
                created_at=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
                dish_keys=["italy-parmigiana"],
                meals=[meal],
            )
        ],
        recipe_cache={"italy-parmigiana": recipe},
    )
    restored = MemoryDocument.model_validate_json(doc.model_dump_json())
    assert restored.preferences_sha256 == "abc123"
    assert restored.recipe_cache["italy-parmigiana"].metadata.origin_country == "Italy"
    assert (
        restored.recipe_cache["italy-parmigiana"].metadata.macros.estimation_source
        == "recipe_ingredients"
    )
