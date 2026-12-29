# Weekly Menu Planner — Architecture & Conventions (`GEMINI.md`)

This document defines the architecture, Google ADK rules, domain invariants, and coding conventions for `weekly-menu`.

## System Architecture

```mermaid
flowchart TD
    CLI["CLI (plan / find / swap / prefs)"] --> Coord["Orchestrator (orchestrator.py)"]

    PrefsMD[("Local data/preferences.md\n(human-editable rules)")] -->|"Read raw Markdown + SHA-256"| Coord
    MemJSON[("Local data/memory.json\n(history, recipe cache,\nparsed prefs cache)")] <--> Coord

    Coord -->|"If preferences.md hash changed"| PrefParser["PreferencesParserAgent\noutput_schema=ParsedPreferences"]
    PrefParser --> Coord

    Coord -->|"plan_week / swap_meal\n(raw MD + parsed rules + history)"| Planner["MenuPlannerAgent (LlmAgent)\noutput_schema=WeeklyPlanDraft"]
    Planner -->|"21 slots with origin_country\n& expected macro profile"| FanOut["Bounded Async Fan-Out\n(asyncio.Semaphore)"]

    FanOut --> CacheCheck{"Recipe Cache\nHit?"}
    CacheCheck -->|"Hit"| Verifier["Restriction, Macro & Metric Verifier\n(deterministic + LLM check)"]
    CacheCheck -->|"Miss"| Finder["RecipePipeline (per unique dish)"]

    subgraph Finder ["Native-Language Recipe Pipeline"]
        direction TB
        Search["RecipeSearchAgent (LlmAgent)\ntools=[google_search] ONLY\n(searches in origin_language)"]
        Extract["RecipeTranslateAgent (LlmAgent)\noutput_schema=RecipeResult\n(English + Metric + origin_country + macros)"]
        Search -->|"Raw findings + grounding URLs"| Extract
    end

    Finder --> Verifier
    Verifier -->|"Hard violation (allergen / macro rule)\n(max 2 swaps/slot)"| Planner
    Verifier -->|"All 21 slots verified"| Out["Formatter (Markdown + JSON)\n+ Atomic Save to memory.json"]
```

## Google ADK Rules & Constraints

1. **Isolate `google_search`:** Never mix `google_search` with any other tool in the same `LlmAgent` (triggers `400 INVALID_ARGUMENT`).
2. **Never mix tools with `output_schema`:** `RecipeSearchAgent` has `tools=[google_search]` and NO `output_schema`. `RecipeTranslateAgent`, `PreferencesParserAgent`, `MenuPlannerAgent`, and the semantic verifier have `output_schema=...` and NO tools.
3. **Ephemeral sessions:** Invoke agents through `Runner` with `InMemorySessionService` and a fresh session ID per call so contexts never bleed across dishes or runs.
4. **Grounded URLs only:** Extract verified URLs directly from `event.grounding_metadata.grounding_chunks` on `RecipeSearchAgent` events and pass them to `RecipeTranslateAgent`. Never let the model invent `source_url`.

## Vertex AI Auth Convention

- Uses Vertex AI via Application Default Credentials (ADC).
- Required environment variables in `.env`:
  - `GOOGLE_GENAI_USE_VERTEXAI=TRUE`
  - `GOOGLE_CLOUD_PROJECT=<gcp-project-id>`
  - `GOOGLE_CLOUD_LOCATION=<region>` (e.g., `us-central1`)

## Domain Invariants

- **21 meals/week:** Every `WeeklyPlanDraft` must cover all 7 days (`monday`–`sunday`) × 3 slots (`breakfast`, `lunch`, `dinner`).
- **International Metric System only:** `g`, `kg`, `ml`, `L`, `°C`, `cm` (plus qualitative `unit`, `pinch`, `to_taste`). Reject/flag imperial units (`cup`, `oz`, `lb`, `°F`, `fahrenheit`, `tbsp`/`tsp` if un-converted, etc.) in the deterministic verifier.
- **Dish metadata on all 21 meals:** Every planned dish and fetched recipe carries `DishMetadata` (`origin_country`, `cuisine`, `origin_language`, `MacroProfile`).
- **Two-stage macro validation:** `MenuPlannerAgent` estimates initial macros from the dish name; `RecipeTranslateAgent` recomputes macros from actual metric ingredients (`estimation_source="recipe_ingredients"`). Slot rules (e.g. low-carb dinner) are verified against the refined profile.
- **Native-language search + English translation:** Search using `native_name` and `origin_language` recipe keywords; translate faithfully to English while preserving `original_term` for cultural ingredients.
- **No consolidated grocery list in v1:** Outputs contain only the meal plan overview, origin-country/compliance summary, and full metric recipes.

## Local Storage Contract & Extension Seam

- **Two local files in `WEEKLY_MENU_DATA_DIR` (default `./data`):**
  - `data/preferences.md` — human-owned single source of truth for preferences, allergies, dislikes, and slot-level rules.
  - `data/memory.json` — tool-owned history (pruned to last 12 weeks), recipe cache, and `parsed_preferences` cached by `preferences_sha256`.
- **Atomic writes:** `LocalFileStateStore` writes `memory.json` to a temporary file in the same directory and commits via `os.replace()`.
- **Future GCS seam:** All storage access goes through the `StateStore` Protocol in `src/weekly_menu/storage/base.py`. Adding a GCS backend later only requires implementing `StateStore`.

## Key Modules & CLI Commands

- `src/weekly_menu/config.py` — Pydantic Settings (`WEEKLY_MENU_DATA_DIR`, Vertex AI config, models, concurrency, thresholds, logging & local OTel settings).
- `src/weekly_menu/logging_utils.py` — Structured JSON Lines logging with `run_id` and OpenTelemetry `trace_id`/`span_id` correlation.
- `src/weekly_menu/telemetry.py` — Standalone local OpenTelemetry providers, JSONL span/metric exporters (zero external collector), and span/metric helpers.
- `src/weekly_menu/telemetry_view.py` — Local JSONL trace/metric reader and Rich terminal waterfall/table renderer.
- `src/weekly_menu/schemas.py` — Strict Pydantic models shared by all layers.
- `src/weekly_menu/storage/` — `StateStore` Protocol and `LocalFileStateStore`.
- `src/weekly_menu/agents/` — `prefs_parser`, `planner`, `recipe_search`, `recipe_translate`, `verifier`.
- `src/weekly_menu/orchestrator.py` — ADK `Runner` wrapper, hash-keyed prefs parsing, deduplication, `asyncio.Semaphore` fan-out, bounded swap loop.
- `src/weekly_menu/formatter.py` — Markdown and JSON renderers.
- `src/weekly_menu/cli.py` — Typer CLI:
  - `weekly-menu plan [--week YYYY-MM-DD] [--notes "..."] [--format md|json|both] [--output-dir ./out] [--refresh-cache]`
  - `weekly-menu find "<dish>" --country "Italy" --lang it [--cuisine "Italian"] [--format md|json]`
  - `weekly-menu swap --day tuesday --slot dinner --reason "too heavy" [--format md|json]`
  - `weekly-menu prefs init [--force]`
  - `weekly-menu prefs show`
  - `weekly-menu prefs parse`
  - `weekly-menu telemetry traces [--limit N] [--file PATH] [--format text|json]`
  - `weekly-menu telemetry show [TRACE_ID] [--file PATH] [--format text|json]`
  - `weekly-menu telemetry metrics [--limit N] [--file PATH] [--format text|json]`

## Testing & Verification Conventions

- Use `uv` for dependency management and test execution.
- Unit and integration tests **must not call live Vertex AI / Gemini / Search APIs**. Mock the ADK runner/agent calls and use `tmp_path` for `LocalFileStateStore`.
- Standard checks:
  ```bash
  uv run pytest -v
  uv run ruff check src tests
  ```
