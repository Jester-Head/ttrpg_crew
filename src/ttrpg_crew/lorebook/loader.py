"""Mtime-cached YAML loader for local lorebook files under knowledge/lorebook/."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import ValidationError

from ttrpg_crew import session_log
from ttrpg_crew.config_loader import load_yaml_config
from ttrpg_crew.lorebook.schema import Lorebook, LoreEntry
from ttrpg_crew.services.knowledge import data_root

# Test hook for overriding the lorebook directory via monkeypatch.
_LOREBOOK_DIR: Path | None = None

_book_cache: dict[tuple[Path, tuple[tuple[str, float], ...]], Lorebook] = {}


def lorebook_dir() -> Path:
    if _LOREBOOK_DIR is not None:
        return _LOREBOOK_DIR
    override = os.getenv("TTRPG_LOREBOOK_DIR")
    if override:
        p = Path(override).expanduser()
        return (p if p.is_absolute() else data_root() / p).resolve()
    return data_root() / "knowledge" / "lorebook"


def load_lorebooks(directory: Path | None = None) -> Lorebook:
    """Load and merge all *.yaml lorebooks in directory, cached by file mtimes."""
    root = directory if directory is not None else lorebook_dir()
    if not root.is_dir():
        return Lorebook(book_id="empty", entries=[])

    paths = sorted(
        p for p in root.iterdir() if p.is_file() and p.suffix.lower() in (".yaml", ".yml")
    )
    if not paths:
        return Lorebook(book_id="empty", entries=[])

    signature: list[tuple[str, float]] = []
    for path in paths:
        try:
            signature.append((path.name, path.stat().st_mtime))
        except OSError:
            continue

    cache_key = (root.resolve(), tuple(signature))
    cached = _book_cache.get(cache_key)
    if cached is not None:
        return cached

    merged_entries: list[LoreEntry] = []
    seen_ids: set[str] = set()
    max_recursion: int | None = None
    default_depth = 4

    for path in paths:
        raw = load_yaml_config(path)
        if not raw:
            continue
        try:
            book = Lorebook.model_validate(raw)
        except ValidationError as exc:
            session_log.diag(f"[lorebook] skipped invalid {path.name}: {exc}")
            continue
        max_recursion = (
            book.max_recursion_steps
            if max_recursion is None
            else max(max_recursion, book.max_recursion_steps)
        )
        default_depth = book.default_scan_depth
        for entry in book.entries:
            if entry.id in seen_ids:
                continue
            seen_ids.add(entry.id)
            if entry.scan_depth is None:
                entry = entry.model_copy(update={"scan_depth": book.default_scan_depth})
            merged_entries.append(entry)

    merged = Lorebook(
        book_id=root.name,
        default_scan_depth=default_depth,
        max_recursion_steps=2 if max_recursion is None else max_recursion,
        entries=merged_entries,
    )
    if len(_book_cache) >= 32:
        _book_cache.clear()
    _book_cache[cache_key] = merged
    return merged
