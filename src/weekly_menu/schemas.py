"""Strict Pydantic schemas shared across agents, verifier, storage, and CLI."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

MealSlot = Literal["breakfast", "lunch", "dinner"]
DayOfWeek = Literal[
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"
]

ALL_DAYS: tuple[DayOfWeek, ...] = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)
ALL_SLOTS: tuple[MealSlot, ...] = ("breakfast", "lunch", "dinner")
EXPECTED_WEEKLY_SLOTS: frozenset[tuple[DayOfWeek, MealSlot]] = frozenset(
    (day, slot) for day in ALL_DAYS for slot in ALL_SLOTS
)

MacroTag = Literal[
    "low_carb",
    "high_carb",
    "high_protein",
    "low_fat",
    "healthy_fats",
    "high_fiber",
    "balanced",
]
PrimaryMacro = Literal["protein", "carbohydrates", "fats", "fiber", "balanced"]


class MacroProfile(BaseModel):
    """Estimated per-serving macronutrient profile."""

    primary_macro: PrimaryMacro
    macro_tags: list[MacroTag] = Field(default_factory=list)
    estimated_calories_kcal: int | None = None
    protein_g: float | None = None
    carbs_g: float | None = None
    fat_g: float | None = None
    fiber_g: float | None = None
    estimation_source: Literal["recipe_ingredients", "dish_name_estimate"] = (
        "dish_name_estimate"
    )
    notes: str | None = None


class DishMetadata(BaseModel):
    """Origin country, cuisine, native language, and macronutrient metadata."""

    origin_country: str = Field(
        description="Country of origin, e.g. 'Italy', 'Japan', 'Thailand'."
    )
    cuisine: str
    origin_language: str = Field(
        description="ISO 639-1 code, e.g. 'it', 'ja', 'th', 'fr', 'es'."
    )
    macros: MacroProfile


class SlotRule(BaseModel):
    """Slot-specific dietary, macro, and prep-time rule parsed from preferences.md."""

    slot: MealSlot
    required_macro_tags: list[MacroTag] = Field(default_factory=list)
    forbidden_macro_tags: list[MacroTag] = Field(default_factory=list)
    max_carbs_g: float | None = None
    min_protein_g: float | None = None
    max_fat_g: float | None = None
    max_minutes: int | None = None
    raw_rule: str = ""


class ParsedPreferences(BaseModel):
    """Structured representation of human-editable preferences.md."""

    dietary_restrictions: list[str] = Field(default_factory=list)
    allergies: list[str] = Field(default_factory=list)
    dislikes: list[str] = Field(default_factory=list)
    favorite_countries: list[str] = Field(default_factory=list)
    excluded_countries: list[str] = Field(default_factory=list)
    servings: int = Field(default=2, ge=1)
    max_weeknight_minutes: int = Field(default=45, ge=5)
    allow_repeats_and_leftovers: bool = True
    slot_rules: list[SlotRule] = Field(default_factory=list)
    additional_notes: list[str] = Field(default_factory=list)


class PlannedMeal(BaseModel):
    """A single slot in a weekly meal plan."""

    day: DayOfWeek
    slot: MealSlot
    recipe_key: str = Field(
        description="Stable lowercase slug used to dedupe repeats across slots."
    )
    english_name: str
    native_name: str = Field(description="Authentic dish name in its origin language.")
    metadata: DishMetadata
    estimated_minutes: int = Field(ge=0)
    requires_recipe_search: bool = True
    quick_description: str = ""
    leftover_from: str | None = None  # e.g., "monday:dinner"


class WeeklyPlanDraft(BaseModel):
    """A complete 21-meal weekly plan returned by MenuPlannerAgent."""

    week_start: str  # YYYY-MM-DD
    rationale: str
    meals: list[PlannedMeal]

    @model_validator(mode="after")
    def validate_all_21_slots(self) -> WeeklyPlanDraft:
        seen: list[tuple[DayOfWeek, MealSlot]] = [(m.day, m.slot) for m in self.meals]
        seen_set = set(seen)
        if len(seen) != len(seen_set):
            dupes = [s for s in seen_set if seen.count(s) > 1]
            raise ValueError(f"Duplicate meal slots in weekly plan: {sorted(dupes)}")
        missing = EXPECTED_WEEKLY_SLOTS - seen_set
        if missing:
            formatted = ", ".join(f"{d}:{s}" for d, s in sorted(missing))
            raise ValueError(f"Weekly plan is missing required meal slots: {formatted}")
        return self


class MetricIngredient(BaseModel):
    """Ingredient normalized to the International Metric System."""

    name_english: str
    original_term: str | None = None
    quantity: float | None = None
    unit: Literal["g", "kg", "ml", "L", "cm", "unit", "pinch", "to_taste"] | None = None
    notes: str | None = None
    raw_english_text: str


class RecipeResult(BaseModel):
    """Translated metric recipe with ingredient-based macro metadata."""

    recipe_key: str
    english_title: str
    original_title: str
    metadata: DishMetadata
    source_url: str | None = None
    verified_source_urls: list[str] = Field(default_factory=list)
    servings: int | None = None
    prep_minutes: int | None = None
    cook_minutes: int | None = None
    oven_temp_c: int | None = None
    ingredients: list[MetricIngredient]
    steps: list[str]
    detected_allergens: list[str] = Field(default_factory=list)
    fallback_to_english: bool = False
    cached: bool = False
    fetched_at: datetime | None = None


class VerificationIssue(BaseModel):
    """Issue identified during deterministic or LLM verification."""

    day: DayOfWeek
    slot: MealSlot
    recipe_key: str
    severity: Literal["hard", "soft"]
    category: Literal[
        "restriction",
        "allergen",
        "macro_rule",
        "unit",
        "missing_source",
        "country_rule",
    ]
    detail: str
    offending_ingredient: str | None = None


class VerificationReport(BaseModel):
    """Structured output wrapper returned by the semantic verifier LLM agent."""

    issues: list[VerificationIssue] = Field(default_factory=list)


class MenuHistoryEntry(BaseModel):
    """Historical snapshot of a generated weekly plan."""

    week_start: str
    created_at: datetime
    dish_keys: list[str]
    meals: list[PlannedMeal]


class MemoryDocument(BaseModel):
    """Machine-managed state persisted in data/memory.json."""

    schema_version: int = 1
    preferences_sha256: str | None = None
    parsed_preferences: ParsedPreferences = Field(default_factory=ParsedPreferences)
    history: list[MenuHistoryEntry] = Field(default_factory=list)
    recipe_cache: dict[str, RecipeResult] = Field(default_factory=dict)


class ResolvedMeal(BaseModel):
    """A planned meal paired with its fetched/cached recipe (if searched)."""

    planned: PlannedMeal
    recipe: RecipeResult | None = None
    issues: list[VerificationIssue] = Field(default_factory=list)

    @property
    def effective_metadata(self) -> DishMetadata:
        return self.recipe.metadata if self.recipe is not None else self.planned.metadata


class WeeklyPlanResult(BaseModel):
    """Final verified weekly menu output rendered as Markdown and/or JSON."""

    week_start: str
    created_at: datetime
    rationale: str
    preferences_sha256: str
    meals: list[ResolvedMeal]
    issues: list[VerificationIssue] = Field(default_factory=list)
    swap_events: list[str] = Field(default_factory=list)
