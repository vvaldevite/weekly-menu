"""MenuPlannerAgent and SwapAgent for 21-meal weekly planning and targeted replacements."""

from __future__ import annotations

from google.adk.agents import LlmAgent

from weekly_menu.schemas import PlannedMeal, WeeklyPlanDraft


def build_planner_agent(model: str) -> LlmAgent:
    """Create the 21-meal weekly MenuPlannerAgent (output_schema only, no tools)."""
    instruction = """
You are an expert international weekly meal planner.
Design a complete 7-day weekly menu covering ALL 21 slots:
days = monday, tuesday, wednesday, thursday, friday, saturday, sunday
slots = breakfast, lunch, dinner.

You will receive:
- The user's raw `preferences.md`
- The structured `parsed_preferences` (including slot-level macro rules)
- Recent history `dish_keys` to avoid unnecessary repetition
- Optional extra user notes for this week

Rules:
1. Return ALL 21 (day, slot) pairs with zero duplicates and zero missing slots.
2. Strictly honor all hard `dietary_restrictions`, `allergies`, `excluded_countries`,
   and every rule in `slot_rules` (for example, if dinner requires `low_carb`, every
   single dinner must genuinely be low-carb by traditional ingredients—do NOT pick
   pasta, rice bowls, ramen, tacos on wheat/corn tortillas, or breaded fried dishes
   for a low-carb slot unless explicitly a low-carb variant).
3. Populate `metadata` (`origin_country`, `cuisine`, `origin_language` ISO 639-1 code,
   and estimated `macros` with `estimation_source="dish_name_estimate"`) for EVERY meal,
   even trivial no-search staples (`requires_recipe_search=False`).
4. Provide an authentic `native_name` in the dish's `origin_language` (e.g., "鶏の照り焼き",
   "Melanzane alla Parmigiana", "Shakshuka").
5. Use a stable lowercase kebab-case `recipe_key` (e.g., "italy-melanzane-parmigiana").
   If `allow_repeats_and_leftovers` is true, you may intentionally reuse a `recipe_key`
   for practical breakfast staples or planned lunch leftovers (setting `leftover_from`,
   e.g., "monday:dinner").
6. Aim for diverse `origin_country` values across the week while favoring
   `favorite_countries` when specified.
7. Respect `max_weeknight_minutes` and slot `max_minutes` caps.
""".strip()

    return LlmAgent(
        name="menu_planner_agent",
        description="Plans all 21 meals for the week with origin country and macro metadata.",
        model=model,
        instruction=instruction,
        output_schema=WeeklyPlanDraft,
    )


def build_swap_agent(model: str) -> LlmAgent:
    """Create a targeted swap LlmAgent returning a single replacement PlannedMeal."""
    instruction = """
You are an expert international meal planner replacing ONE meal slot in a weekly menu.

You will receive:
- The target `day` and `slot`
- The rejected/current meal and the reason or verification issue
- Raw `preferences.md` and `parsed_preferences` (including `slot_rules`)
- Existing `recipe_key`s already used this week (avoid duplicates unless intentionally repeating)

Rules:
1. Keep the exact requested `day` and `slot`.
2. Pick a genuinely different dish that fully resolves the issue/reason and complies
   with ALL hard restrictions, allergies, excluded countries, and slot macro rules.
3. Populate `metadata` (`origin_country`, `cuisine`, `origin_language` ISO 639-1,
   and estimated `macros` with `estimation_source="dish_name_estimate"`).
4. Set `leftover_from` to null unless explicitly instructed to use leftovers.
5. Use a clean lowercase kebab-case `recipe_key` and authentic `native_name`.
""".strip()

    return LlmAgent(
        name="meal_swap_agent",
        description="Replaces a single meal slot to satisfy a user request or fix a violation.",
        model=model,
        instruction=instruction,
        output_schema=PlannedMeal,
    )
