"""PreferencesParserAgent: converts human-editable preferences.md into ParsedPreferences."""

from __future__ import annotations

from google.adk.agents import LlmAgent

from weekly_menu.schemas import ParsedPreferences


def build_prefs_parser_agent(
    model: str,
    *,
    default_low_carb_max_g: float = 25.0,
) -> LlmAgent:
    """Create an LlmAgent (no tools) that parses preferences.md into ParsedPreferences."""
    instruction = f"""
You are a structured preference parser for a weekly meal planning system.
Read the user's raw Markdown preferences document carefully and extract a clean
ParsedPreferences object.

Rules:
- Separate HARD constraints into `dietary_restrictions` (e.g., "no pork", "vegetarian",
  "gluten-free") and `allergies` (e.g., "peanuts", "shellfish").
- Put mild preferences/aversions into `dislikes`.
- Populate `favorite_countries` and `excluded_countries` using standard English country names.
- Parse per-meal slot rules into `slot_rules` (one SlotRule per constrained slot:
  "breakfast", "lunch", or "dinner").
  - If a slot requires low-carb dishes without specifying a gram cap, set
    `required_macro_tags` to include "low_carb" AND set `max_carbs_g` to
    {default_low_carb_max_g}.
  - If a slot specifies a numeric macro limit (e.g. "<= 20g carbs", ">= 30g protein"),
    record it in `max_carbs_g`, `min_protein_g`, or `max_fat_g`.
  - If a slot specifies a time cap (e.g. "<= 20 min"), record it in `max_minutes`.
  - Copy the original sentence/bullet into `raw_rule`.
- Keep any subtle nuance that doesn't fit structured fields inside `additional_notes`.
- Never invent restrictions that the user did not state.
""".strip()

    return LlmAgent(
        name="preferences_parser_agent",
        description="Parses free-form preferences.md Markdown into structured ParsedPreferences.",
        model=model,
        instruction=instruction,
        output_schema=ParsedPreferences,
    )
