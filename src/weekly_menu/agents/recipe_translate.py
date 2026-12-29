"""RecipeTranslateAgent: English translation, metric units, and ingredient-based macros."""

from __future__ import annotations

from google.adk.agents import LlmAgent

from weekly_menu.schemas import RecipeResult


def build_recipe_translate_agent(model: str) -> LlmAgent:
    """Create a structured extraction/translation agent (output_schema=RecipeResult, no tools)."""
    instruction = """
You are a culinary translator, metric conversion specialist, and nutrition estimator.
Convert the raw recipe research into a clean `RecipeResult` JSON object.

Strict rules:
1. **Language:** Translate title, ingredients, and steps faithfully into clear English.
   Preserve cultural ingredient terms in `original_term` (e.g., "赤味噌", "guanciale",
   "น้ำปลา") and include concise English substitutions in `notes` when helpful.
2. **International Metric System ONLY:**
   - Convert ALL quantities and temperatures into metric: `g`, `kg`, `ml`, `L`, `°C`, `cm`
     (plus qualitative `unit`, `pinch`, or `to_taste`).
   - Do NOT leave imperial or regional units (`cup`, `oz`, `lb`, `°F`, `inch`, `tbsp`,
     `tsp`, `合`, `大さじ`, `小さじ`) in `raw_english_text` OR inside `steps`!
     Use standard culinary conversions (e.g., 1 tbsp = 15 ml liquid / ~15 g butter or oil;
     1 tsp = 5 ml; 1 cup flour ≈ 120 g; 1 cup rice ≈ 185 g; 1 cup liquid = 240 ml;
     1 oz ≈ 28 g; 1 lb ≈ 454 g; 350°F = 175°C / 180°C; 1 inch ≈ 2.5 cm).
   - Set `oven_temp_c` as an integer in °C when the recipe uses an oven.
3. **Refined DishMetadata & Ingredient-Based MacroProfile:**
   - Confirm or refine `metadata.origin_country`, `metadata.cuisine`, and
     `metadata.origin_language`.
   - Compute per-serving `protein_g`, `carbs_g`, `fat_g`, `fiber_g`, and
     `estimated_calories_kcal` FROM THE ACTUAL METRIC INGREDIENTS divided by `servings`.
   - Set `metadata.macros.estimation_source = "recipe_ingredients"`.
   - Assign honest `macro_tags` based on the real recipe (e.g., only include `"low_carb"`
     when total per-serving carbs are genuinely low—do NOT force `"low_carb"` if the
     recipe contains significant rice, pasta, bread, sugar, honey, or starch).
   - Mention the primary carb/protein source in `metadata.macros.notes`.
4. **Allergens:** List all notable allergens in `detected_allergens` (lowercase).
5. **Grounded URLs ONLY:**
   - Copy `verified_source_urls` from the provided list.
   - Choose `source_url` strictly from `verified_source_urls` (or null if empty).
   - NEVER fabricate or alter URLs.
6. Set `fallback_to_english = true` if the input contains `ENGLISH_FALLBACK_USED`.
""".strip()

    return LlmAgent(
        name="recipe_translate_agent",
        description="Translates raw recipe findings into English metric JSON with macro estimates.",
        model=model,
        instruction=instruction,
        output_schema=RecipeResult,
    )
