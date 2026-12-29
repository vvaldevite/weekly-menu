"""Local filesystem StateStore with atomic writes for memory.json."""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from weekly_menu.schemas import MemoryDocument
from weekly_menu.storage.base import PreferencesNotFoundError


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest for UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    """Write UTF-8 text via temp file in the same directory + os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class LocalFileStateStore:
    """Stores preferences.md and memory.json inside a local directory."""

    def __init__(
        self,
        data_dir: Path,
        *,
        max_history_weeks: int = 12,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.preferences_path = self.data_dir / "preferences.md"
        self.memory_path = self.data_dir / "memory.json"
        self.max_history_weeks = max_history_weeks

    def load_preferences_md(self) -> tuple[str, str]:
        if not self.preferences_path.exists():
            raise PreferencesNotFoundError(
                f"Preferences file not found at '{self.preferences_path}'. "
                "Run 'weekly-menu prefs init' to create a starter template."
            )
        content = self.preferences_path.read_text(encoding="utf-8")
        return content, sha256_text(content)

    def save_preferences_md(self, content: str) -> str:
        _atomic_write_text(self.preferences_path, content)
        return sha256_text(content)

    def load_memory(self) -> MemoryDocument:
        if not self.memory_path.exists():
            return MemoryDocument()
        raw = self.memory_path.read_text(encoding="utf-8")
        return MemoryDocument.model_validate_json(raw)

    def save_memory(self, doc: MemoryDocument) -> None:
        pruned = doc.model_copy(deep=True)
        if len(pruned.history) > self.max_history_weeks:
            pruned.history = pruned.history[-self.max_history_weeks :]
        _atomic_write_text(self.memory_path, pruned.model_dump_json(indent=2) + "\n")
