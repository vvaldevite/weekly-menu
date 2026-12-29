"""Unit tests for LocalFileStateStore."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from weekly_menu.schemas import MemoryDocument, MenuHistoryEntry
from weekly_menu.storage import LocalFileStateStore, PreferencesNotFoundError


def test_missing_preferences_raises_actionable_error(tmp_path: Path) -> None:
    store = LocalFileStateStore(tmp_path / "data")
    with pytest.raises(PreferencesNotFoundError, match="weekly-menu prefs init"):
        store.load_preferences_md()


def test_save_and_load_preferences_with_sha256(tmp_path: Path) -> None:
    store = LocalFileStateStore(tmp_path / "data")
    digest1 = store.save_preferences_md("# Prefs\n- Dinner: low-carb\n")
    text, digest2 = store.load_preferences_md()
    assert "Dinner: low-carb" in text
    assert digest1 == digest2

    digest3 = store.save_preferences_md("# Prefs\n- Dinner: balanced\n")
    assert digest3 != digest1


def test_load_memory_returns_empty_when_absent(tmp_path: Path) -> None:
    store = LocalFileStateStore(tmp_path / "data")
    doc = store.load_memory()
    assert doc.schema_version == 1
    assert doc.history == []
    assert doc.recipe_cache == {}


def test_save_memory_prunes_history_and_leaves_no_temp_files(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    store = LocalFileStateStore(data_dir, max_history_weeks=3)
    entries = [
        MenuHistoryEntry(
            week_start=f"2026-01-{i + 1:02d}",
            created_at=datetime(2026, 1, i + 1, tzinfo=UTC),
            dish_keys=[f"dish-{i}"],
            meals=[],
        )
        for i in range(5)
    ]
    store.save_memory(MemoryDocument(history=entries))

    loaded = store.load_memory()
    assert len(loaded.history) == 3
    assert [e.week_start for e in loaded.history] == [
        "2026-01-03",
        "2026-01-04",
        "2026-01-05",
    ]
    assert list(data_dir.glob("*.tmp")) == []
