"""Mtime-cached readers for YAML config files and plain-text word lists."""

from __future__ import annotations

from pathlib import Path
from typing import Any

CONFIG_DIR = Path(__file__).resolve().parent / "config"
_CONFIG_PATH = CONFIG_DIR / "models.yaml"

_caches: dict[Path, tuple[float, dict[str, Any]]] = {}


def load_yaml_config(path: Path) -> dict[str, Any]:
    """Load a YAML mapping, re-reading only when mtime changes; returns {} on error."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return _caches.get(path, (0.0, {}))[1]
    cached = _caches.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        data = None
    parsed = data if isinstance(data, dict) else {}
    _caches[path] = (mtime, parsed)
    return parsed


def load_models_config() -> dict[str, Any]:
    return load_yaml_config(_CONFIG_PATH)


_line_caches: dict[Path, tuple[float, list[str]]] = {}


def load_text_lines(path: Path) -> list[str]:
    """Load non-empty, non-comment lines from a text file, cached by mtime."""
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return _line_caches.get(path, (0.0, []))[1]
    cached = _line_caches.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    lines = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    _line_caches[path] = (mtime, lines)
    return lines


def config_section(name: str) -> dict[str, Any]:
    """Return a top-level mapping from models.yaml, or {} if absent."""
    section = load_models_config().get(name)
    return section if isinstance(section, dict) else {}
