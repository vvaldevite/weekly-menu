"""Application configuration loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the weekly menu planner CLI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Local state directory (contains preferences.md and memory.json)
    weekly_menu_data_dir: Path = Field(default=Path("./data"))

    # Vertex AI configuration (uses Application Default Credentials / ADC)
    google_genai_use_vertexai: bool = Field(default=True)
    google_cloud_project: str | None = Field(default=None)
    google_cloud_location: str = Field(default="us-central1")

    # Gemini models
    gemini_planner_model: str = Field(default="gemini-2.5-flash")
    gemini_search_model: str = Field(default="gemini-2.5-flash")
    gemini_translate_model: str = Field(default="gemini-2.5-flash")

    # Execution & validation defaults
    max_concurrency: int = Field(default=5, ge=1)
    max_swap_retries: int = Field(default=2, ge=0)
    default_low_carb_max_g: float = Field(default=25.0, ge=0.0)
    max_history_weeks: int = Field(default=12, ge=1)

    # Structured logging defaults
    weekly_menu_log_format: Literal["text", "json"] = Field(default="text")
    weekly_menu_log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    weekly_menu_log_file: Path | None = Field(default=None)

    # Local standalone OpenTelemetry defaults (zero external collector required)
    weekly_menu_otel_exporter: Literal["none", "file", "console", "both"] = Field(default="file")
    weekly_menu_otel_traces_file: Path | None = Field(default=None)
    weekly_menu_otel_metrics_file: Path | None = Field(default=None)
    weekly_menu_otel_service_name: str = Field(default="weekly-menu")
    weekly_menu_otel_capture_content: bool = Field(default=False)

    @field_validator("weekly_menu_log_format", mode="before")
    @classmethod
    def _normalize_log_format(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("weekly_menu_log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("weekly_menu_otel_exporter", mode="before")
    @classmethod
    def _normalize_otel_exporter(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator(
        "weekly_menu_log_file",
        "weekly_menu_otel_traces_file",
        "weekly_menu_otel_metrics_file",
        mode="before",
    )
    @classmethod
    def _empty_path_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def data_dir(self) -> Path:
        return self.weekly_menu_data_dir

    @property
    def preferences_path(self) -> Path:
        return self.weekly_menu_data_dir / "preferences.md"

    @property
    def memory_path(self) -> Path:
        return self.weekly_menu_data_dir / "memory.json"

    @property
    def otel_traces_path(self) -> Path:
        return self.weekly_menu_otel_traces_file or (
            self.weekly_menu_data_dir / "telemetry" / "traces.jsonl"
        )

    @property
    def otel_metrics_path(self) -> Path:
        return self.weekly_menu_otel_metrics_file or (
            self.weekly_menu_data_dir / "telemetry" / "metrics.jsonl"
        )

    def validate_vertex_ai(self) -> None:
        """Raise ValueError if Vertex AI credentials are clearly misconfigured."""
        if not self.google_genai_use_vertexai:
            raise ValueError(
                "This project is configured to use Vertex AI. "
                "Set GOOGLE_GENAI_USE_VERTEXAI=TRUE in your environment or .env."
            )
        if not self.google_cloud_project:
            raise ValueError(
                "GOOGLE_CLOUD_PROJECT is not set. "
                "Configure it in .env or your environment before running live agents."
            )


def get_settings() -> Settings:
    """Instantiate Settings from the current environment."""
    return Settings()
