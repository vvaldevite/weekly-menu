"""Unit tests for Markdown and JSON formatters (ensuring no grocery list in v1)."""

from __future__ import annotations

from datetime import UTC, datetime

from weekly_menu.formatter import render_json, render_markdown, render_single_recipe_markdown
from weekly_menu.schemas import (
    ALL_DAYS,
    ALL_SLOTS,
    DishMetadata,
    MacroProfile,
    MetricIngredient,
    PlannedMeal,
    RecipeResult,
    ResolvedMeal,
    WeeklyPlanResult,
)


def test_markdown_and_json_include_metadata_and_omit_grocery_list() -> None:
    meta = DishMetadata(
        origin_country="Japan",
        cuisine="Japanese",
        origin_language="ja",
        macros=MacroProfile(
            primary_macro="protein",
            macro_tags=["low_carb", "high_protein"],
            carbs_g=9.0,
            protein_g=38.0,
            fat_g=16.0,
            estimated_calories_kcal=340,
            estimation_source="recipe_ingredients",
            notes="Protein-focused salmon dish",
        ),
    )
    recipe = RecipeResult(
        recipe_key="japan-miso-salmon",
        english_title="Miso-Glazed Salmon",
        original_title="鮭の味噌焼き",
        metadata=meta,
        source_url="https://example.jp/salmon",
        verified_source_urls=["https://example.jp/salmon"],
        servings=2,
        prep_minutes=10,
        cook_minutes=15,
        oven_temp_c=200,
        ingredients=[
            MetricIngredient(
                name_english="red miso",
                original_term="赤味噌",
                quantity=30,
                unit="g",
                raw_english_text="30 g red miso",
            )
        ],
        steps=["Roast at 200°C for 15 minutes."],
    )

    resolved_meals: list[ResolvedMeal] = []
    for day in ALL_DAYS:
        for slot in ALL_SLOTS:
            planned = PlannedMeal(
                day=day,
                slot=slot,
                recipe_key="japan-miso-salmon" if slot == "dinner" else f"staple-{slot}",
                english_name="Miso-Glazed Salmon" if slot == "dinner" else f"Simple {slot}",
                native_name="鮭の味噌焼き" if slot == "dinner" else "Simple",
                metadata=meta,
                estimated_minutes=25 if slot == "dinner" else 10,
                requires_recipe_search=(slot == "dinner"),
                leftover_from="monday:dinner" if (day == "tuesday" and slot == "lunch") else None,
            )
            resolved_meals.append(
                ResolvedMeal(planned=planned, recipe=recipe if slot == "dinner" else None)
            )

    result = WeeklyPlanResult(
        week_start="2026-12-28",
        created_at=datetime(2026, 12, 29, 12, 0, tzinfo=UTC),
        rationale="Low-carb dinners with Japanese inspiration.",
        preferences_sha256="deadbeef",
        meals=resolved_meals,
    )

    md = render_markdown(result)
    assert "Japan" in md
    assert "low_carb, high_protein" in md
    assert "9g C / 38g P / 16g F / 340 kcal" in md
    assert "leftover from monday:dinner" in md
    assert "赤味噌" in md
    assert "https://example.jp/salmon" in md
    assert "grocery list" not in md.lower()

    single = render_single_recipe_markdown(recipe)
    assert "200°C" in single
    assert "30 g red miso" in single

    json_str = render_json(result)
    assert '"origin_country": "Japan"' in json_str
    assert '"estimation_source": "recipe_ingredients"' in json_str
