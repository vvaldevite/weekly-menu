"""Shared pytest fixtures ensuring local tests stay isolated from ./data and .env."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_local_data_and_observability_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirect default data & observability paths into tmp_path for every test."""
    monkeypatch.setenv("WEEKLY_MENU_DATA_DIR", str(tmp_path / "_test_data"))
    monkeypatch.setenv("WEEKLY_MENU_LOG_FORMAT", "text")
    monkeypatch.setenv("WEEKLY_MENU_LOG_LEVEL", "INFO")
    monkeypatch.setenv("WEEKLY_MENU_LOG_FILE", "")
    monkeypatch.setenv("WEEKLY_MENU_OTEL_EXPORTER", "file")
    monkeypatch.setenv("WEEKLY_MENU_OTEL_TRACES_FILE", "")
    monkeypatch.setenv("WEEKLY_MENU_OTEL_METRICS_FILE", "")
    monkeypatch.setenv("WEEKLY_MENU_OTEL_CAPTURE_CONTENT", "false")
