"""End-to-end mocked orchestrator tests (zero live API calls)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from weekly_menu.config import Settings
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
            fat_g=14.0,
            estimated_calories_kcal=380,
        ),
    )


def _build_draft() -> WeeklyPlanDraft:
    meals: list[PlannedMeal] = []
    for day in ALL_DAYS:
        for slot in ALL_SLOTS:
            if day == "monday" and slot == "dinner":
                # Initially planned as pasta (will come back high-carb after recipe extraction!)
                meals.append(
                    PlannedMeal(
                        day=day,
                        slot=slot,
                        recipe_key="italy-tricky-pasta",
                        english_name="Lemon Pasta",
                        native_name="Pasta al limone",
                        metadata=_meta("Italy", "it", ["low_carb"], 18.0, 14.0),
                        estimated_minutes=20,
                        requires_recipe_search=True,
                    )
                )
            elif slot == "dinner":
                # Shared low-carb dinner key to verify deduplication
                meals.append(
                    PlannedMeal(
                        day=day,
                        slot=slot,
                        recipe_key="japan-grilled-salmon",
                        english_name="Grilled Salmon",
                        native_name="塩鮭",
                        metadata=_meta("Japan", "ja", ["low_carb", "high_protein"], 2.0, 36.0),
                        estimated_minutes=20,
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
                        metadata=_meta("Greece", "el", ["high_protein"], 14.0, 28.0),
                        estimated_minutes=10,
                        requires_recipe_search=False,
                    )
                )
    return WeeklyPlanDraft(week_start="2026-12-28", rationale="Test plan", meals=meals)


class FakeAgentRunner:
    """Mocked ADK Runner tracking call counts and returning deterministic fixtures."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.search_count = 0

    async def run_text(self, agent: Any, prompt: str) -> tuple[str, list[str]]:
        self.calls.append(agent.name)
        self.search_count += 1
        if "Pasta al limone" in prompt:
            return "Original recipe: 300 g spaghetti, lemon, olive oil.", [
                "https://ricette.example.it/pasta-al-limone"
            ]
        if "Pollo alla griglia" in prompt:
            return "Original recipe: 400 g chicken breast, herbs, olive oil.", [
                "https://ricette.example.it/pollo"
            ]
        return "Original recipe: 400 g salmon, sea salt.", [
            "https://recipe.example.jp/salmon"
        ]

    async def run_structured(self, agent: Any, prompt: str, schema: type[Any]) -> Any:
        self.calls.append(agent.name)
        if schema is ParsedPreferences:
            return ParsedPreferences(
                servings=2,
                slot_rules=[
                    SlotRule(
                        slot="dinner",
                        required_macro_tags=["low_carb"],
                        max_carbs_g=25.0,
                        raw_rule="Dinner: low-carb dishes only (<= 25g carbs)",
                    )
                ],
            )
        if schema is WeeklyPlanDraft:
            return _build_draft()
        if schema is RecipeResult:
            if "italy-tricky-pasta" in prompt:
                # Real recipe has 58g carbs -> must trigger verifier rejection + swap!
                return RecipeResult(
                    recipe_key="italy-tricky-pasta",
                    english_title="Lemon Pasta",
                    original_title="Pasta al limone",
                    metadata=_meta("Italy", "it", ["high_carb"], 58.0, 14.0).model_copy(
                        update={
                            "macros": MacroProfile(
                                primary_macro="carbohydrates",
                                macro_tags=["high_carb"],
                                carbs_g=58.0,
                                protein_g=14.0,
                                fat_g=12.0,
                                estimated_calories_kcal=410,
                                estimation_source="recipe_ingredients",
                            )
                        }
                    ),
                    source_url="https://hallucinated.example/bad",  # must be sanitized!
                    ingredients=[
                        MetricIngredient(
                            name_english="spaghetti",
                            quantity=300,
                            unit="g",
                            raw_english_text="300 g spaghetti",
                        )
                    ],
                    steps=["Boil pasta for 9 minutes."],
                )
            if "italy-grilled-chicken" in prompt:
                return RecipeResult(
                    recipe_key="italy-grilled-chicken",
                    english_title="Herb Grilled Chicken",
                    original_title="Pollo alla griglia",
                    metadata=_meta(
                        "Italy", "it", ["low_carb", "high_protein"], 3.0, 42.0
                    ).model_copy(
                        update={
                            "macros": MacroProfile(
                                primary_macro="protein",
                                macro_tags=["low_carb", "high_protein"],
                                carbs_g=3.0,
                                protein_g=42.0,
                                fat_g=10.0,
                                estimated_calories_kcal=290,
                                estimation_source="recipe_ingredients",
                            )
                        }
                    ),
                    source_url="https://ricette.example.it/pollo",
                    ingredients=[
                        MetricIngredient(
                            name_english="chicken breast",
                            quantity=400,
                            unit="g",
                            raw_english_text="400 g chicken breast",
                        )
                    ],
                    steps=["Grill until cooked through."],
                )
            return RecipeResult(
                recipe_key="japan-grilled-salmon",
                english_title="Grilled Salted Salmon",
                original_title="塩鮭",
                metadata=_meta("Japan", "ja", ["low_carb", "high_protein"], 1.5, 36.0).model_copy(
                    update={
                        "macros": MacroProfile(
                            primary_macro="protein",
                            macro_tags=["low_carb", "high_protein"],
                            carbs_g=1.5,
                            protein_g=36.0,
                            fat_g=15.0,
                            estimated_calories_kcal=305,
                            estimation_source="recipe_ingredients",
                        )
                    }
                ),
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
        if schema is PlannedMeal:
            return PlannedMeal(
                day="monday",
                slot="dinner",
                recipe_key="italy-grilled-chicken",
                english_name="Herb Grilled Chicken",
                native_name="Pollo alla griglia",
                metadata=_meta("Italy", "it", ["low_carb", "high_protein"], 3.0, 42.0),
                estimated_minutes=25,
                requires_recipe_search=True,
            )
        if schema is VerificationReport:
            return VerificationReport(issues=[])
        raise AssertionError(f"Unexpected schema: {schema}")


async def test_plan_week_dedupes_sanitizes_urls_and_swaps_high_carb_dinner(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
        max_concurrency=3,
        max_swap_retries=2,
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Dinner: low-carb dishes only (<= 25g carbs)\n")

    fake_runner = FakeAgentRunner()
    orchestrator = WeeklyMenuOrchestrator(settings=settings, store=store, agent_runner=fake_runner)

    result = await orchestrator.plan_week(week_start="2026-12-28")

    # 1. All 21 slots returned
    assert len(result.meals) == 21

    # 2. High-carb pasta on Monday dinner was automatically swapped to Herb Grilled Chicken
    monday_dinner = next(
        m for m in result.meals if m.planned.day == "monday" and m.planned.slot == "dinner"
    )
    assert monday_dinner.planned.recipe_key == "italy-grilled-chicken"
    assert len(result.swap_events) == 1
    assert not [i for i in result.issues if i.severity == "hard"]

    # 3. Search ran only 3 times total (pasta + shared salmon once + replacement chicken)
    assert fake_runner.search_count == 3

    # 4. Hallucinated source URL on cached pasta was replaced by grounded URL
    saved_memory = store.load_memory()
    assert saved_memory.recipe_cache["italy-tricky-pasta"].source_url == (
        "https://ricette.example.it/pasta-al-limone"
    )
    assert saved_memory.preferences_sha256 == result.preferences_sha256
    assert len(saved_memory.history) == 1

    # 5. Re-running plan_week with unchanged preferences.md skips PreferencesParserAgent
    fake_runner.calls.clear()
    await orchestrator.plan_week(week_start="2027-01-04")
    assert "preferences_parser_agent" not in fake_runner.calls
    # All recipes cached -> zero new searches!
    assert fake_runner.search_count == 3


async def test_plan_week_emits_intermediate_status_updates(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    settings = Settings(
        weekly_menu_data_dir=data_dir,
        google_cloud_project="demo-project",
        max_concurrency=3,
        max_swap_retries=2,
    )
    store = LocalFileStateStore(data_dir)
    store.save_preferences_md("# Prefs\n- Dinner: low-carb dishes only (<= 25g carbs)\n")

    progress_events: list[str] = []
    fake_runner = FakeAgentRunner()
    orchestrator = WeeklyMenuOrchestrator(
        settings=settings,
        store=store,
        agent_runner=fake_runner,
        on_progress=progress_events.append,
    )

    await orchestrator.plan_week(week_start="2026-12-28")

    joined = "\n".join(progress_events)
    assert "Starting weekly menu plan for week of 2026-12-28" in joined
    assert "Parsing preferences.md" in joined
    assert "Drafting 21-meal weekly plan with MenuPlannerAgent" in joined
    assert "Resolving 2 unique recipe(s): 0 cached, 2 to search & translate" in joined
    assert "Searching recipe (it): Lemon Pasta (Pasta al limone)" in joined
    assert "Translating to English & metric: Lemon Pasta" in joined
    assert "Completed 1/2 recipes:" in joined
    assert "Completed 2/2 recipes:" in joined
    assert "Running SemanticVerifierAgent" in joined
    assert "Auto-swap attempt 1/2: replacing 1 slot(s) with hard violations" in joined
    assert "Replacement chosen for monday dinner: Herb Grilled Chicken" in joined
    assert "Saving weekly plan and recipe cache" in joined
    assert "Weekly menu plan for 2026-12-28 complete." in joined

    # Second run should report cached preferences and cached recipes.
    progress_events.clear()
    await orchestrator.plan_week(week_start="2027-01-04")
    second_joined = "\n".join(progress_events)
    assert "using cached parsed rules" in second_joined
    assert "loaded from cache" in second_joined
