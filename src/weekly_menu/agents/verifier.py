"""Deterministic and semantic LLM verification for restrictions, macros, and metric units."""

from __future__ import annotations

import re

from google.adk.agents import LlmAgent

from weekly_menu.schemas import (
    ParsedPreferences,
    ResolvedMeal,
    SlotRule,
    VerificationIssue,
    VerificationReport,
)

# Common restriction/allergen synonyms for zero-cost deterministic checks.
RESTRICTION_SYNONYMS: dict[str, tuple[str, ...]] = {
    "pork": ("pork", "bacon", "ham", "prosciutto", "pancetta", "guanciale", "lard", "sausage"),
    "beef": ("beef", "steak", "brisket", "veal", "oxtail"),
    "dairy": ("milk", "butter", "cream", "cheese", "yogurt", "parmesan", "mozzarella", "ghee"),
    "peanut": ("peanut", "peanuts", "groundnut"),
    "peanuts": ("peanut", "peanuts", "groundnut"),
    "tree nut": ("almond", "walnut", "cashew", "pistachio", "hazelnut", "pecan", "macadamia"),
    "shellfish": ("shrimp", "prawn", "crab", "lobster", "clam", "mussel", "oyster", "scallop"),
    "fish": ("salmon", "tuna", "cod", "anchovy", "anchovies", "fish sauce", "dashi", "bonito"),
    "gluten": ("wheat", "barley", "rye", "spelt", "farro", "couscous", "soy sauce", "pasta"),
    "egg": ("egg", "eggs", "mayonnaise", "aioli"),
    "eggs": ("egg", "eggs", "mayonnaise", "aioli"),
    "soy": ("soy", "tofu", "miso", "edamame", "tempeh", "tamari"),
    "alcohol": ("wine", "sake", "mirin", "beer", "brandy", "rum", "vodka", "sherry"),
}

# Detect un-converted imperial/regional units while avoiding false positives inside words.
_IMPERIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b\d+(?:\.\d+|/\d+)?\s*"
        r"(?:cups?|oz|ounces?|lbs?|pounds?|tbsp|tsp|tablespoons?|teaspoons?)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b\d+(?:\.\d+)?\s*(?:°\s*f|deg(?:rees?)?\s*f|fahrenheit)\b", re.IGNORECASE),
    re.compile(r"\b(?:fahrenheit|tablespoons?|teaspoons?|ounces?|pounds?)\b", re.IGNORECASE),
    re.compile(r"\b\d+(?:\.\d+|/\d+)?\s*(?:inch(?:es)?|in\.?)\b", re.IGNORECASE),
    re.compile(r"(?:大さじ|小さじ|合)"),
)


def has_imperial_units(text: str) -> str | None:
    """Return the first matched imperial/non-metric unit fragment, or None."""
    for pattern in _IMPERIAL_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def _expand_terms(raw_constraint: str) -> tuple[str, ...]:
    cleaned = raw_constraint.strip().lower()
    for prefix in ("no ", "avoid ", "free of ", "without "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
    for suffix in ("-free", " free", " allergy"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    if not cleaned:
        return ()
    synonyms = RESTRICTION_SYNONYMS.get(cleaned, ())
    return tuple(dict.fromkeys((cleaned, *synonyms)))


def _match_term(term: str, haystack: str) -> bool:
    return re.search(rf"\b{re.escape(term)}\b", haystack, re.IGNORECASE) is not None


def _slot_rule_map(prefs: ParsedPreferences) -> dict[str, SlotRule]:
    return {rule.slot: rule for rule in prefs.slot_rules}


def _check_restrictions_and_allergens(
    resolved: ResolvedMeal,
    prefs: ParsedPreferences,
) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    planned = resolved.planned
    recipe = resolved.recipe

    candidate_texts: list[tuple[str, str]] = [
        (planned.english_name, planned.english_name),
        (planned.quick_description, planned.quick_description),
    ]
    if recipe is not None:
        candidate_texts.append((recipe.english_title, recipe.english_title))
        for ing in recipe.ingredients:
            combined = " ".join(
                part
                for part in (
                    ing.name_english,
                    ing.original_term or "",
                    ing.raw_english_text,
                    ing.notes or "",
                )
                if part
            )
            candidate_texts.append((ing.name_english, combined))
        for allergen in recipe.detected_allergens:
            candidate_texts.append((allergen, allergen))

    constraints: list[tuple[str, str]] = [
        ("restriction", r) for r in prefs.dietary_restrictions
    ] + [("allergen", a) for a in prefs.allergies]

    seen_keys: set[tuple[str, str]] = set()
    for category, raw_rule in constraints:
        terms = _expand_terms(raw_rule)
        for display_name, haystack in candidate_texts:
            for term in terms:
                if _match_term(term, haystack):
                    dedupe = (category, raw_rule.lower())
                    if dedupe not in seen_keys:
                        seen_keys.add(dedupe)
                        issues.append(
                            VerificationIssue(
                                day=planned.day,
                                slot=planned.slot,
                                recipe_key=planned.recipe_key,
                                severity="hard",
                                category=category,  # type: ignore[arg-type]
                                detail=(
                                    f"Dish violates {category} '{raw_rule}' "
                                    f"(matched '{term}' in '{display_name}')."
                                ),
                                offending_ingredient=display_name,
                            )
                        )
                    break
    return issues


def _check_macro_and_time_rules(
    resolved: ResolvedMeal,
    rule: SlotRule | None,
) -> list[VerificationIssue]:
    if rule is None:
        return []
    issues: list[VerificationIssue] = []
    planned = resolved.planned
    macros = resolved.effective_metadata.macros
    tags = set(macros.macro_tags)

    for required in rule.required_macro_tags:
        if required not in tags:
            issues.append(
                VerificationIssue(
                    day=planned.day,
                    slot=planned.slot,
                    recipe_key=planned.recipe_key,
                    severity="hard",
                    category="macro_rule",
                    detail=(
                        f"Slot '{planned.slot}' requires macro tag '{required}', "
                        f"but dish has {sorted(tags) or 'none'} "
                        f"(source: {macros.estimation_source})."
                    ),
                )
            )

    for forbidden in rule.forbidden_macro_tags:
        if forbidden in tags:
            issues.append(
                VerificationIssue(
                    day=planned.day,
                    slot=planned.slot,
                    recipe_key=planned.recipe_key,
                    severity="hard",
                    category="macro_rule",
                    detail=(
                        f"Slot '{planned.slot}' forbids macro tag '{forbidden}', "
                        f"but dish has {sorted(tags)}."
                    ),
                )
            )

    if rule.max_carbs_g is not None and macros.carbs_g is not None:
        if macros.carbs_g > rule.max_carbs_g:
            issues.append(
                VerificationIssue(
                    day=planned.day,
                    slot=planned.slot,
                    recipe_key=planned.recipe_key,
                    severity="hard",
                    category="macro_rule",
                    detail=(
                        f"Slot '{planned.slot}' caps carbs at {rule.max_carbs_g:g}g, "
                        f"but dish has ~{macros.carbs_g:g}g carbs/serving."
                    ),
                )
            )

    if rule.min_protein_g is not None and macros.protein_g is not None:
        if macros.protein_g < rule.min_protein_g:
            issues.append(
                VerificationIssue(
                    day=planned.day,
                    slot=planned.slot,
                    recipe_key=planned.recipe_key,
                    severity="hard",
                    category="macro_rule",
                    detail=(
                        f"Slot '{planned.slot}' requires >= {rule.min_protein_g:g}g protein, "
                        f"but dish has ~{macros.protein_g:g}g protein/serving."
                    ),
                )
            )

    if rule.max_fat_g is not None and macros.fat_g is not None:
        if macros.fat_g > rule.max_fat_g:
            issues.append(
                VerificationIssue(
                    day=planned.day,
                    slot=planned.slot,
                    recipe_key=planned.recipe_key,
                    severity="hard",
                    category="macro_rule",
                    detail=(
                        f"Slot '{planned.slot}' caps fat at {rule.max_fat_g:g}g, "
                        f"but dish has ~{macros.fat_g:g}g fat/serving."
                    ),
                )
            )

    if rule.max_minutes is not None:
        total_minutes = planned.estimated_minutes
        if resolved.recipe is not None and (
            resolved.recipe.prep_minutes is not None or resolved.recipe.cook_minutes is not None
        ):
            total_minutes = (resolved.recipe.prep_minutes or 0) + (
                resolved.recipe.cook_minutes or 0
            )
        if total_minutes > rule.max_minutes:
            issues.append(
                VerificationIssue(
                    day=planned.day,
                    slot=planned.slot,
                    recipe_key=planned.recipe_key,
                    severity="soft",
                    category="macro_rule",
                    detail=(
                        f"Slot '{planned.slot}' prefers <= {rule.max_minutes} min, "
                        f"but dish takes ~{total_minutes} min."
                    ),
                )
            )

    return issues


def verify_deterministic(
    meals: list[ResolvedMeal],
    preferences: ParsedPreferences,
) -> list[VerificationIssue]:
    """Run zero-cost deterministic checks across all resolved meals."""
    issues: list[VerificationIssue] = []
    excluded = {c.strip().casefold() for c in preferences.excluded_countries if c.strip()}
    rules = _slot_rule_map(preferences)

    for resolved in meals:
        planned = resolved.planned
        meta = resolved.effective_metadata

        # 1. Restrictions & allergens
        issues.extend(_check_restrictions_and_allergens(resolved, preferences))

        # 2. Slot macro & time rules
        issues.extend(_check_macro_and_time_rules(resolved, rules.get(planned.slot)))

        # 3. Excluded origin country
        if meta.origin_country.strip().casefold() in excluded:
            issues.append(
                VerificationIssue(
                    day=planned.day,
                    slot=planned.slot,
                    recipe_key=planned.recipe_key,
                    severity="hard",
                    category="country_rule",
                    detail=f"Origin country '{meta.origin_country}' is excluded in preferences.",
                )
            )

        # 4. Metric unit enforcement & grounded source check on fetched recipes
        if resolved.recipe is not None:
            for ing in resolved.recipe.ingredients:
                bad_unit = has_imperial_units(ing.raw_english_text)
                if bad_unit:
                    issues.append(
                        VerificationIssue(
                            day=planned.day,
                            slot=planned.slot,
                            recipe_key=planned.recipe_key,
                            severity="soft",
                            category="unit",
                            detail=(
                                f"Non-metric unit '{bad_unit}' found in ingredient "
                                f"'{ing.raw_english_text}'."
                            ),
                            offending_ingredient=ing.name_english,
                        )
                    )
            for step in resolved.recipe.steps:
                bad_unit = has_imperial_units(step)
                if bad_unit:
                    issues.append(
                        VerificationIssue(
                            day=planned.day,
                            slot=planned.slot,
                            recipe_key=planned.recipe_key,
                            severity="soft",
                            category="unit",
                            detail=f"Non-metric unit '{bad_unit}' found in recipe step.",
                        )
                    )
                    break

            if planned.requires_recipe_search and not resolved.recipe.source_url:
                issues.append(
                    VerificationIssue(
                        day=planned.day,
                        slot=planned.slot,
                        recipe_key=planned.recipe_key,
                        severity="soft",
                        category="missing_source",
                        detail="No verified grounding source URL was returned for this recipe.",
                    )
                )

    return issues


def build_semantic_verifier_agent(model: str) -> LlmAgent:
    """Create an LlmAgent to catch hidden restrictions/allergens and hidden carbs."""
    instruction = """
You are a strict culinary compliance auditor.
Inspect each meal slot against the user's raw `preferences.md` and `parsed_preferences`.

Focus specifically on issues deterministic regex checks can miss:
- Hidden restricted ingredients (e.g., fish sauce, anchovies, lard, dashi, oyster sauce,
  gelatin, mirin/sake/wine alcohol, meat-based stocks for vegetarians).
- Hidden carbs violating a low-carb slot rule (e.g., honey/sugar glazes, cornstarch/flour
  thickeners, rice, noodles, breadcrumbs, sweet sauces).
- Subtle nuanced rules from `preferences.md`.

Rules:
- Report ONLY genuine violations (do NOT duplicate obvious warnings).
- Use `severity="hard"` for allergen, dietary restriction, country exclusion, or clear
  slot macro rule violations.
- Use `severity="soft"` for minor preference mismatches.
- Populate `day`, `slot`, `recipe_key`, `category`, `detail`, and `offending_ingredient`.
- If everything complies, return `{"issues": []}`.
""".strip()

    return LlmAgent(
        name="semantic_verifier_agent",
        description="Audits meal plans for hidden allergens, restrictions, and hidden carbs.",
        model=model,
        instruction=instruction,
        output_schema=VerificationReport,
    )
