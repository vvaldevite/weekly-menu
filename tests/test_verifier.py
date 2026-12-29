"""Unit tests for ADK agent isolation rules and deterministic verifier checks."""

from __future__ import annotations

from google.adk.tools import google_search

from weekly_menu.agents import (
    build_planner_agent,
    build_prefs_parser_agent,
    build_recipe_search_agent,
    build_recipe_translate_agent,
    build_semantic_verifier_agent,
    build_swap_agent,
    extract_grounding_urls,
    has_imperial_units,
    verify_deterministic,
)
from weekly_menu.schemas import (
    DishMetadata,
    MacroProfile,
    MetricIngredient,
    ParsedPreferences,
    PlannedMeal,
    RecipeResult,
    ResolvedMeal,
    SlotRule,
)


def _sample_resolved(
    *,
    slot: str = "dinner",
    country: str = "Italy",
    macro_tags: list[str] | None = None,
    carbs_g: float = 12.0,
    protein_g: float = 35.0,
    ingredient_text: str = "200 g chicken breast",
    step_text: str = "Bake at 180°C for 25 minutes.",
    source_url: str | None = "https://example.it/recipe",
) -> ResolvedMeal:
    tags = macro_tags if macro_tags is not None else ["low_carb", "high_protein"]
    meta = DishMetadata(
        origin_country=country,
        cuisine=country,
        origin_language="it",
        macros=MacroProfile(
            primary_macro="protein",
            macro_tags=tags,  # type: ignore[arg-type]
            carbs_g=carbs_g,
            protein_g=protein_g,
            fat_g=14.0,
            estimated_calories_kcal=320,
            estimation_source="recipe_ingredients",
        ),
    )
    planned = PlannedMeal(
        day="monday",
        slot=slot,  # type: ignore[arg-type]
        recipe_key="italy-test-dish",
        english_name="Test Dish",
        native_name="Piatto di prova",
        metadata=meta,
        estimated_minutes=25,
    )
    recipe = RecipeResult(
        recipe_key="italy-test-dish",
        english_title="Test Dish",
        original_title="Piatto di prova",
        metadata=meta,
        source_url=source_url,
        verified_source_urls=[source_url] if source_url else [],
        ingredients=[
            MetricIngredient(
                name_english="main item",
                quantity=200,
                unit="g",
                raw_english_text=ingredient_text,
            )
        ],
        steps=[step_text],
    )
    return ResolvedMeal(planned=planned, recipe=recipe)


def test_adk_tool_and_output_schema_isolation() -> None:
    search_agent = build_recipe_search_agent("gemini-2.5-flash")
    assert search_agent.tools == [google_search]
    assert search_agent.output_schema is None

    for agent in (
        build_prefs_parser_agent("gemini-2.5-flash"),
        build_planner_agent("gemini-2.5-flash"),
        build_swap_agent("gemini-2.5-flash"),
        build_recipe_translate_agent("gemini-2.5-flash"),
        build_semantic_verifier_agent("gemini-2.5-flash"),
    ):
        assert agent.output_schema is not None
        assert not agent.tools


def test_extract_grounding_urls_deduplicates() -> None:
    class _Web:
        def __init__(self, uri: str) -> None:
            self.uri = uri

    class _Chunk:
        def __init__(self, uri: str) -> None:
            self.web = _Web(uri)

    class _Meta:
        grounding_chunks = [
            _Chunk("https://ricette.example.it/a"),
            _Chunk("https://ricette.example.it/a"),
            _Chunk("https://ricette.example.it/b"),
            _Chunk("ftp://ignored.example"),
        ]

    class _Event:
        grounding_metadata = _Meta()

    assert extract_grounding_urls(_Event()) == [
        "https://ricette.example.it/a",
        "https://ricette.example.it/b",
    ]


def test_has_imperial_units() -> None:
    assert has_imperial_units("200 g mozzarella cheese") is None
    assert has_imperial_units("Bake at 180°C for 25 minutes") is None
    assert has_imperial_units("1 cup flour") is not None
    assert has_imperial_units("8 oz salmon fillet") is not None
    assert has_imperial_units("Preheat oven to 350°F") is not None
    assert has_imperial_units("醤油 大さじ2") is not None


def test_verifier_rejects_high_carb_dinner() -> None:
    prefs = ParsedPreferences(
        slot_rules=[
            SlotRule(
                slot="dinner",
                required_macro_tags=["low_carb"],
                max_carbs_g=25.0,
                raw_rule="Dinner: low-carb dishes only (<= 25g carbs)",
            )
        ]
    )
    pasta = _sample_resolved(
        slot="dinner",
        macro_tags=["high_carb"],
        carbs_g=48.0,
        protein_g=16.0,
    )
    issues = verify_deterministic([pasta], prefs)
    assert any(i.severity == "hard" and i.category == "macro_rule" for i in issues)
    assert any("48g carbs" in i.detail for i in issues)


def test_verifier_catches_restriction_synonym_and_excluded_country() -> None:
    prefs = ParsedPreferences(
        dietary_restrictions=["no pork"],
        excluded_countries=["Italy"],
    )
    meal = _sample_resolved(
        country="Italy",
        ingredient_text="100 g pancetta, diced",
    )
    issues = verify_deterministic([meal], prefs)
    categories = {i.category for i in issues if i.severity == "hard"}
    assert "restriction" in categories
    assert "country_rule" in categories


def test_verifier_flags_imperial_unit_and_missing_source_as_soft() -> None:
    meal = _sample_resolved(
        ingredient_text="1 cup olive oil",
        step_text="Bake at 375°F for 20 min.",
        source_url=None,
    )
    issues = verify_deterministic([meal], ParsedPreferences())
    assert all(i.severity == "soft" for i in issues)
    categories = {i.category for i in issues}
    assert {"unit", "missing_source"} <= categories
