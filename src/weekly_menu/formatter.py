"""Markdown and JSON formatters for weekly plans and single recipes (no grocery list in v1)."""

from __future__ import annotations

from collections import Counter

from pydantic import BaseModel

from weekly_menu.schemas import (
    ALL_DAYS,
    ALL_SLOTS,
    MacroProfile,
    RecipeResult,
    ResolvedMeal,
    WeeklyPlanResult,
)


def _fmt_num(val: float | None) -> str:
    if val is None:
        return "?"
    return f"{val:g}"


def _format_macro_summary(macros: MacroProfile) -> str:
    tags = ", ".join(macros.macro_tags) if macros.macro_tags else macros.primary_macro
    parts: list[str] = []
    if macros.carbs_g is not None:
        parts.append(f"{_fmt_num(macros.carbs_g)}g C")
    if macros.protein_g is not None:
        parts.append(f"{_fmt_num(macros.protein_g)}g P")
    if macros.fat_g is not None:
        parts.append(f"{_fmt_num(macros.fat_g)}g F")
    if macros.estimated_calories_kcal is not None:
        parts.append(f"{macros.estimated_calories_kcal} kcal")
    if parts:
        return f"{tags} · {' / '.join(parts)}"
    return tags


def _meal_minutes(rm: ResolvedMeal) -> int:
    if rm.recipe is not None and (
        rm.recipe.prep_minutes is not None or rm.recipe.cook_minutes is not None
    ):
        return (rm.recipe.prep_minutes or 0) + (rm.recipe.cook_minutes or 0)
    return rm.planned.estimated_minutes


def render_json(model: BaseModel) -> str:
    """Render any Pydantic result model as pretty-printed JSON."""
    return model.model_dump_json(indent=2)


def render_single_recipe_markdown(recipe: RecipeResult) -> str:
    """Render a single translated metric recipe in Markdown."""
    meta = recipe.metadata
    lines: list[str] = [
        f"## {recipe.english_title} ({recipe.original_title})",
        "",
        f"- **Origin Country:** {meta.origin_country} ({meta.cuisine}, `{meta.origin_language}`)",
        f"- **Estimated Macros (per serving, {meta.macros.estimation_source}):** "
        f"{_format_macro_summary(meta.macros)}",
    ]
    if meta.macros.fiber_g is not None:
        lines.append(f"- **Fiber (est.):** {_fmt_num(meta.macros.fiber_g)}g")
    if meta.macros.notes:
        lines.append(f"- **Macro Note:** {meta.macros.notes}")
    if recipe.servings is not None:
        lines.append(f"- **Servings:** {recipe.servings}")
    timing_bits: list[str] = []
    if recipe.prep_minutes is not None:
        timing_bits.append(f"Prep {recipe.prep_minutes} min")
    if recipe.cook_minutes is not None:
        timing_bits.append(f"Cook {recipe.cook_minutes} min")
    if timing_bits:
        lines.append(f"- **Time:** {', '.join(timing_bits)}")
    if recipe.oven_temp_c is not None:
        lines.append(f"- **Oven Temperature:** {recipe.oven_temp_c}°C")
    if recipe.detected_allergens:
        lines.append(f"- **Detected Allergens:** {', '.join(recipe.detected_allergens)}")
    if recipe.source_url:
        lines.append(f"- **Source:** {recipe.source_url}")
    if recipe.fallback_to_english:
        lines.append("- **Search Note:** Used English fallback (native recipe unavailable).")
    if recipe.cached:
        lines.append("- **Cache:** Loaded from local `memory.json`.")

    lines.extend(["", "### Ingredients (Metric)", ""])
    for ing in recipe.ingredients:
        suffix = f" *(original: {ing.original_term})*" if ing.original_term else ""
        note = f" — {ing.notes}" if ing.notes else ""
        lines.append(f"- {ing.raw_english_text}{suffix}{note}")

    lines.extend(["", "### Steps", ""])
    for idx, step in enumerate(recipe.steps, start=1):
        lines.append(f"{idx}. {step}")

    return "\n".join(lines)


def render_markdown(result: WeeklyPlanResult) -> str:
    """Render a full 21-meal WeeklyPlanResult as Markdown (overview, summary, recipes)."""
    lines: list[str] = [
        f"# Weekly Menu Plan — Week of {result.week_start}",
        "",
        "> **Note:** Macronutrient figures are estimates derived from recipe ingredients "
        "or dish names, not laboratory nutrition data.",
        "",
        result.rationale,
        "",
        "## Weekly Overview",
        "",
        "| Day | Slot | Dish | Origin Country | Macros (est. / serving) | Time |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    meal_lookup = {(rm.planned.day, rm.planned.slot): rm for rm in result.meals}
    country_counts: Counter[str] = Counter()

    for day in ALL_DAYS:
        for slot in ALL_SLOTS:
            rm = meal_lookup.get((day, slot))
            if rm is None:
                continue
            meta = rm.effective_metadata
            country_counts[meta.origin_country] += 1
            dish_label = rm.planned.english_name
            if rm.planned.leftover_from:
                dish_label += f" *(leftover from {rm.planned.leftover_from})*"
            elif not rm.planned.requires_recipe_search:
                dish_label += " *(simple staple)*"
            lines.append(
                f"| {day.capitalize()} | {slot.capitalize()} | {dish_label} | "
                f"{meta.origin_country} | {_format_macro_summary(meta.macros)} | "
                f"{_meal_minutes(rm)} min |"
            )

    lines.extend(["", "## Origin Country Diversity", ""])
    for country, count in country_counts.most_common():
        lines.append(f"- **{country}:** {count} meal(s)")

    hard_issues = [i for i in result.issues if i.severity == "hard"]
    soft_issues = [i for i in result.issues if i.severity == "soft"]
    lines.extend(["", "## Verification Summary", ""])
    if not result.issues:
        lines.append("- All 21 meals passed dietary, macro, origin-country, and metric checks.")
    else:
        lines.append(f"- Hard issues remaining: **{len(hard_issues)}**")
        lines.append(f"- Soft warnings: **{len(soft_issues)}**")
        for issue in result.issues:
            lines.append(
                f"  - [{issue.severity.upper()}] {issue.day.capitalize()} {issue.slot} "
                f"(`{issue.recipe_key}`, {issue.category}): {issue.detail}"
            )

    if result.swap_events:
        lines.extend(["", "## Automatic / Requested Swaps", ""])
        for event in result.swap_events:
            lines.append(f"- {event}")

    lines.extend(["", "## Recipes (English, International Metric)", ""])
    seen_keys: set[str] = set()
    for rm in result.meals:
        if rm.recipe is None or rm.planned.recipe_key in seen_keys:
            continue
        seen_keys.add(rm.planned.recipe_key)
        lines.append(render_single_recipe_markdown(rm.recipe))
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
