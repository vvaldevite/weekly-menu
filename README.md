# Weekly Menu Planner (`weekly-menu`)

A CLI weekly meal planning agent built with **Google ADK (Agent Development Kit)** and **Gemini on Vertex AI**. It turns a human-editable Markdown preferences file into a verified 21-meal weekly plan with authentic native-language recipe discovery, English translation, International Metric conversion, and ingredient-level macro validation.

## Features

- **Full 21-Meal Weekly Plans:** Covers all 7 days (`monday`–`sunday`) × 3 slots (`breakfast`, `lunch`, `dinner`) with origin-country diversity and recent-history deduplication.
- **Human-Editable Preferences:** Define household servings, allergies, hard dietary restrictions, dislikes, favorite countries, and per-slot macro/time rules in plain Markdown (`data/preferences.md`), cached by SHA-256 hash.
- **Native-Language Recipe Pipeline:** Searches for authentic recipes in each dish's native language via Google Search grounding, then translates them to English while preserving original culinary terms and verified grounding URLs.
- **International Metric Units Only:** Normalizes all quantities and temperatures to metric (`g`, `kg`, `ml`, `L`, `°C`, `cm`) and flags un-converted imperial units.
- **Two-Stage Macro & Compliance Verification:** Combines zero-cost deterministic checks (allergens, restrictions, excluded countries, slot macro caps, metric units) with a semantic LLM audit for hidden ingredients/carbs, automatically swapping slots with hard violations (up to `MAX_SWAP_RETRIES`).
- **Live Progress & Structured JSON Logging:** Streams timestamped intermediate status updates (and a TTY spinner) to `stderr` by default, with optional structured JSON Lines (`--log-format json` on `stderr` and/or `--log-file <path>` `.jsonl`) carrying `run_id`, OpenTelemetry `trace_id`/`span_id` correlation, agent models, latencies (`duration_ms`), cache hits, grounding URL counts, verification issue counts, and swaps—while keeping `stdout` strictly valid Markdown or JSON.
- **Standalone Local OpenTelemetry (Zero External Tools):** Built-in OpenTelemetry tracing and metrics using pure Python SDK local JSONL exporters (`data/telemetry/traces.jsonl` & `data/telemetry/metrics.jsonl`) plus optional stderr export (`--otel-exporter console`), capturing both orchestrator workflow spans/metrics and Google ADK's native `gen_ai.*` spans/metrics automatically. Inspect span waterfalls and metric rollups directly in the terminal via `weekly-menu telemetry` without running Jaeger, Prometheus, Grafana, or an OTel Collector.
- **Local Caching & Atomic Persistence:** Caches parsed preferences, recipes, and the last 12 weeks of history in `data/memory.json` using atomic writes behind a pluggable `StateStore` protocol.

## Architecture

```mermaid
flowchart TD
    CLI["CLI (plan / find / swap / prefs)"] --> Coord["Orchestrator (orchestrator.py)"]

    PrefsMD[("data/preferences.md\n(human-editable rules)")] -->|"Raw Markdown + SHA-256"| Coord
    MemJSON[("data/memory.json\n(history, recipe cache,\nparsed prefs cache)")] <--> Coord

    Coord -->|"If preferences.md hash changed"| PrefParser["PreferencesParserAgent\n(output_schema=ParsedPreferences)"]
    PrefParser --> Coord

    Coord -->|"plan_week / swap_meal"| Planner["MenuPlannerAgent\n(output_schema=WeeklyPlanDraft)"]
    Planner -->|"21 slots with metadata"| FanOut["Bounded Async Fan-Out\n(asyncio.Semaphore)"]

    FanOut --> CacheCheck{"Recipe Cache\nHit?"}
    CacheCheck -->|"Hit"| Verifier["Deterministic + Semantic Verifier"]
    CacheCheck -->|"Miss"| Finder["Native-Language Recipe Pipeline"]

    subgraph Finder ["Native-Language Recipe Pipeline"]
        direction TB
        Search["RecipeSearchAgent\n(tools=[google_search] only)"]
        Extract["RecipeTranslateAgent\n(output_schema=RecipeResult)"]
        Search -->|"Raw findings + grounded URLs"| Extract
    end

    Finder --> Verifier
    Verifier -->|"Hard violation (max 2 swaps/slot)"| Planner
    Verifier -->|"Verified"| Out["Formatter (Markdown / JSON)\n+ Atomic Save"]
```

## Prerequisites

- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/)
- A **Google Cloud project** with the **Vertex AI API** (`aiplatform.googleapis.com`) enabled
- **Application Default Credentials (ADC)** configured locally:

```bash
gcloud auth application-default login
gcloud auth application-default set-quota-project <your-gcp-project-id>
```

## Setup

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Configure environment variables:**
   Copy [.env.example](.env.example) to `.env` and fill in your GCP project and model settings:
   ```bash
   cp .env.example .env
   ```

   | Variable | Default | Description |
   | --- | --- | --- |
   | `WEEKLY_MENU_DATA_DIR` | `./data` | Local directory for `preferences.md` and `memory.json` |
   | `GOOGLE_GENAI_USE_VERTEXAI` | `TRUE` | Required; routes `google-adk` / `google-genai` through Vertex AI |
   | `GOOGLE_CLOUD_PROJECT` | *(required)* | GCP project ID for Vertex AI |
   | `GOOGLE_CLOUD_LOCATION` | `us-central1` | Vertex AI location (e.g. `us-central1` or `global`) |
   | `GEMINI_PLANNER_MODEL` | `gemini-2.5-flash` | Model for preference parsing, meal planning, swaps, and semantic verification |
   | `GEMINI_SEARCH_MODEL` | `gemini-2.5-flash` | Model for native-language Google Search recipe discovery |
   | `GEMINI_TRANSLATE_MODEL` | `gemini-2.5-flash` | Model for English translation, metric conversion, and macro estimation |
   | `MAX_CONCURRENCY` | `5` | Max concurrent recipe search/translate pipelines |
   | `MAX_SWAP_RETRIES` | `2` | Max automatic swap rounds for hard verification violations |
   | `DEFAULT_LOW_CARB_MAX_G` | `25` | Default per-serving carb cap (g) when a low-carb rule omits a number |
   | `MAX_HISTORY_WEEKS` | `12` | Rolling history retention window in `memory.json` |
   | `WEEKLY_MENU_LOG_FORMAT` | `text` | Stderr logging mode: `text` (Rich progress) or `json` (JSON Lines) |
   | `WEEKLY_MENU_LOG_LEVEL` | `INFO` | Structured log level: `DEBUG`, `INFO`, `WARNING`, or `ERROR` (`DEBUG` includes prompts/responses) |
   | `WEEKLY_MENU_LOG_FILE` | *(unset)* | Optional path to append structured JSON Lines (`.jsonl`) logs |
   | `WEEKLY_MENU_OTEL_EXPORTER` | `file` | Local standalone OpenTelemetry exporter: `file`, `console`, `both`, or `none` |
   | `WEEKLY_MENU_OTEL_TRACES_FILE` | `<data_dir>/telemetry/traces.jsonl` | Local JSONL file path for OpenTelemetry trace spans |
   | `WEEKLY_MENU_OTEL_METRICS_FILE` | `<data_dir>/telemetry/metrics.jsonl` | Local JSONL file path for OpenTelemetry metric snapshots |
   | `WEEKLY_MENU_OTEL_SERVICE_NAME` | `weekly-menu` | OpenTelemetry `service.name` resource attribute (also honors `OTEL_SERVICE_NAME`) |
   | `WEEKLY_MENU_OTEL_CAPTURE_CONTENT` | `false` | When `true`, records prompt/completion events on agent spans (also honors `OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`) |

3. **Initialize your preferences file:**
   ```bash
   uv run weekly-menu prefs init
   ```
   Edit `data/preferences.md` to match your household servings, restrictions, allergies, dislikes, favorite cuisines, and per-slot rules.

## Usage

Pass `--env-file .env` to `uv run` (or export `.env` in your shell via `set -a && source .env && set +a`) so `google-adk` receives `GOOGLE_GENAI_USE_VERTEXAI`, `GOOGLE_CLOUD_PROJECT`, and `GOOGLE_CLOUD_LOCATION`.

### Manage preferences

```bash
# Create starter data/preferences.md from templates/preferences.md
uv run weekly-menu prefs init [--force]

# View raw preferences.md and cached ParsedPreferences (offline)
uv run weekly-menu prefs show

# Dry-run PreferencesParserAgent on your current preferences.md
uv run --env-file .env weekly-menu prefs parse [--quiet]
```

### Generate a 21-meal weekly plan

```bash
# Generate Markdown + JSON files in ./out
uv run --env-file .env weekly-menu plan --format both --output-dir ./out

# Print Markdown directly to stdout (progress still streams to stderr)
uv run --env-file .env weekly-menu plan --week 2027-01-04 --notes "extra light lunches"
```

Options for `plan`:
- `--week YYYY-MM-DD` — Target week start date (defaults to upcoming Monday).
- `--notes TEXT` — One-off notes for this week's plan.
- `--format md|json|both` — Output format (default: `md`).
- `--output-dir PATH` — Write `weekly-menu-<week>.{md,json}` files instead of printing to stdout.
- `--refresh-cache` — Ignore cached recipes in `data/memory.json` and re-search.
- `-q, --quiet` — Suppress intermediate status output on `stderr`.

### Search and translate a single recipe

```bash
uv run --env-file .env weekly-menu find "Melanzane alla Parmigiana" \
  --country Italy \
  --lang it \
  --cuisine Italian \
  --format md
```

Options for `find`: `--country` (required), `--lang` (ISO 639-1, required), `--cuisine`, `--native-name`, `--format md|json`, `--refresh-cache`, `-q/--quiet`.

### Swap a single meal in the latest plan

```bash
uv run --env-file .env weekly-menu swap \
  --day tuesday \
  --slot dinner \
  --reason "too heavy, want seafood instead"
```

Options for `swap`: `--day` (required), `--slot` (required), `--reason` (required), `--format md|json`, `-q/--quiet`.

### Structured JSON Logging

All commands accept `--log-format text|json`, `--log-level DEBUG|INFO|WARNING|ERROR`, and `--log-file <path>` (either before or after the subcommand, overriding `.env`):

```bash
# Keep Rich progress on stderr AND write structured JSON Lines to a file
uv run --env-file .env weekly-menu plan --format both --output-dir ./out \
  --log-file ./data/weekly-menu.jsonl

# Stream pure JSON Lines to stderr (suppresses Rich progress on stderr; stdout stays clean)
uv run --env-file .env weekly-menu plan --format json --log-format json > out/menu.json

# Include full prompts and raw LLM responses at DEBUG level
uv run --env-file .env weekly-menu plan --log-file ./data/debug.jsonl --log-level DEBUG
```

Every JSON log line includes `timestamp` (UTC ISO-8601), `severity`, `logger`, `event`, `message`, `run_id`, `command`, OpenTelemetry `trace_id`/`span_id`, and event-specific telemetry such as `agent_name`, `model`, `duration_ms`, `grounding_url_count`, `hard_issues`, `soft_issues`, and structured `error` details on failure.

### Standalone Local OpenTelemetry (No External Tools)

OpenTelemetry tracing and metrics run 100% locally in-process using the OpenTelemetry Python SDK—no Collector, Jaeger, Prometheus, Grafana, or Docker container required. By default (`WEEKLY_MENU_OTEL_EXPORTER=file`), every run exports spans to `data/telemetry/traces.jsonl` and DELTA metric snapshots to `data/telemetry/metrics.jsonl`, automatically capturing both `weekly_menu.*` workflow spans/metrics and Google ADK's native `gcp.vertex.agent` (`invoke_agent`, `generate_content`, token usage) telemetry in the same trace tree.

```bash
# List recent local traces
uv run weekly-menu telemetry traces

# Render the nested span waterfall for the latest trace (or pass a trace_id / run_id prefix)
uv run weekly-menu telemetry show
uv run weekly-menu telemetry show <trace_id_or_run_id_prefix>

# Summarize locally collected OpenTelemetry metrics (latency histograms, calls, cache hits, swaps)
uv run weekly-menu telemetry metrics

# Stream spans & metrics directly to stderr as JSONL (stdout stays clean)
uv run --env-file .env weekly-menu plan --format json --otel-exporter console > out/menu.json

# Disable local OTel export for a run (trace_id/span_id log correlation still works)
uv run --env-file .env weekly-menu plan --otel-exporter none

# Opt in to recording prompt & completion span events
uv run --env-file .env weekly-menu --otel-capture-content plan
```

All `telemetry` subcommands also support `--format json` and `--file <path>`.

## Project Structure

```text
.
├── .env.example                 # Example environment configuration
├── GEMINI.md                    # Architecture, ADK rules & domain invariants
├── pyproject.toml               # Dependencies, CLI entrypoint, pytest & ruff config
├── templates/
│   └── preferences.md           # Starter preferences template for `prefs init`
├── src/weekly_menu/
│   ├── cli.py                   # Typer CLI, stderr progress & telemetry viewer commands
│   ├── config.py                # Pydantic Settings
│   ├── logging_utils.py         # Structured JSON Lines formatter with run & OTel trace correlation
│   ├── telemetry.py             # Standalone local OpenTelemetry exporters, spans & metrics
│   ├── telemetry_view.py        # Local JSONL telemetry reader & Rich waterfall/metrics renderer
│   ├── schemas.py               # Shared strict Pydantic models
│   ├── orchestrator.py          # ADK Runner wrapper, fan-out, caching & swap loop
│   ├── formatter.py             # Markdown and JSON renderers
│   ├── agents/
│   │   ├── prefs_parser.py      # PreferencesParserAgent
│   │   ├── planner.py           # MenuPlannerAgent & SwapAgent
│   │   ├── recipe_search.py     # Isolated google_search RecipeSearchAgent
│   │   ├── recipe_translate.py  # English + metric + macro RecipeTranslateAgent
│   │   └── verifier.py          # Deterministic + SemanticVerifierAgent checks
│   └── storage/
│       ├── base.py              # StateStore protocol (extension seam for GCS/DB)
│       └── local_store.py       # Atomic local file store for data/
└── tests/                       # Offline unit & CLI tests (mocked ADK runner)
```

## Development & Testing

All tests mock the ADK runner and use temporary directories—no live Vertex AI or Google Search calls are made.

```bash
# Run test suite
uv run pytest -v

# Run linter
uv run ruff check src tests
```
