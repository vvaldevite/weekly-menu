"""RecipeSearchAgent: isolated LlmAgent using google_search ONLY."""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.tools import google_search

NATIVE_RECIPE_KEYWORDS: dict[str, str] = {
    "it": "ricetta",
    "ja": "レシピ",
    "fr": "recette",
    "es": "receta",
    "pt": "receita",
    "de": "Rezept",
    "th": "สูตร",
    "ko": "레시피",
    "zh": "食谱",
    "el": "συνταγή",
    "vi": "công thức",
    "tr": "tarifi",
    "ar": "وصفة",
    "hi": "रेसिपी",
    "pl": "przepis",
    "nl": "recept",
    "sv": "recept",
    "en": "recipe",
}


def build_recipe_search_agent(model: str) -> LlmAgent:
    """Create an isolated search agent with tools=[google_search] and NO output_schema."""
    instruction = """
You are a native-language culinary researcher with access to Google Search.
Your ONLY job is to find an authentic, reputable, non-paywalled recipe for the
requested dish—searching FIRST in its `origin_language` using its `native_name`
and native recipe keyword (e.g., "ricetta", "レシピ", "recette", "receta", "สูตร").

Search procedure:
1. Perform a native-language Google Search query first.
2. Prefer well-known authentic recipe sites that list exact ingredient quantities
   and clear step-by-step instructions.
3. If the first native-language search yields no complete recipe with quantities
   and steps, retry ONCE with a simpler native-language query.
4. Only if native-language searches still fail to return a usable recipe, perform
   an English search and include the exact marker `ENGLISH_FALLBACK_USED` in your output.

Output format (plain structured text — do NOT invent URLs):
- Original title
- Origin language & country
- Servings, prep time, cook time, and oven temperature (if stated)
- Exact ingredient list WITH original units and quantities verbatim
- Full step-by-step cooking instructions
- Notes on any hidden ingredients (broths, sauces, sugars, starches, alcohols)
- Include `ENGLISH_FALLBACK_USED` only if you fell back to English.
""".strip()

    return LlmAgent(
        name="recipe_search_agent",
        description="Finds authentic native-language recipes using Google Search grounding.",
        model=model,
        instruction=instruction,
        tools=[google_search],
    )


def extract_grounding_urls(event: Any) -> list[str]:
    """Extract deduplicated verified URLs from an ADK event's grounding_metadata."""
    metadata = getattr(event, "grounding_metadata", None)
    if metadata is None:
        return []
    chunks = getattr(metadata, "grounding_chunks", None) or []
    urls: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        uri = getattr(web, "uri", None) if web is not None else None
        if isinstance(uri, str) and uri.startswith(("http://", "https://")) and uri not in seen:
            seen.add(uri)
            urls.append(uri)
    return urls
