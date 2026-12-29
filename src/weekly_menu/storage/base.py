"""Abstract storage protocol (seam for adding a GCS backend later)."""

from __future__ import annotations

from typing import Protocol

from weekly_menu.schemas import MemoryDocument


class PreferencesNotFoundError(FileNotFoundError):
    """Raised when preferences.md does not exist yet."""


class StateStore(Protocol):
    """Storage interface separating human preferences.md and machine memory.json."""

    def load_preferences_md(self) -> tuple[str, str]:
        """Return (raw_markdown, sha256_hex) for preferences.md."""
        ...

    def save_preferences_md(self, content: str) -> str:
        """Persist preferences.md and return its SHA-256 hex digest."""
        ...

    def load_memory(self) -> MemoryDocument:
        """Load memory.json, returning an empty MemoryDocument if absent."""
        ...

    def save_memory(self, doc: MemoryDocument) -> None:
        """Persist memory.json safely."""
        ...
