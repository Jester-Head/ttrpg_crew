"""Append-only session transcript, debug, and JSONL roll logs under logs/."""

from __future__ import annotations

import atexit
from datetime import datetime
import json
from pathlib import Path
from typing import Any, Optional

_clean = None
_debug = None
_rolls = None
_clean_path: Optional[Path] = None
_debug_path: Optional[Path] = None
_rolls_path: Optional[Path] = None
_stamp: Optional[str] = None
_beat_n = 0
_meta: dict[str, str] = {}


def set_meta(**fields: str) -> None:
    """Set key-value metadata written to the header when log files open."""
    _meta.update({k: str(v) for k, v in fields.items()})


def _logs_dir() -> Path:
    try:
        from ttrpg_crew.services.knowledge import data_root

        root = data_root()
    except Exception:
        root = Path.cwd()
    logs_dir = root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    return logs_dir


def _session_stamp() -> str:
    global _stamp
    if _stamp is None:
        _stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    return _stamp


def _ensure_open() -> None:
    global _clean, _debug, _clean_path, _debug_path
    if _clean is not None:
        return
    try:
        logs_dir = _logs_dir()
        stamp = _session_stamp()
        _clean_path = logs_dir / f"session_{stamp}.md"
        _debug_path = logs_dir / f"session_{stamp}.debug.log"
        _clean = _clean_path.open("a", encoding="utf-8")
        _debug = _debug_path.open("a", encoding="utf-8")
        header = f"# Session {datetime.now():%Y-%m-%d %H:%M:%S}\n"
        if _meta:
            header += "".join(f"- {key}: {value}\n" for key, value in _meta.items())
        _clean.write(header)
        _clean.flush()
        _debug.write(header)
        _debug.flush()
        print(f"[log] transcript -> {_clean_path}")
    except Exception:
        _clean = None
        _debug = None


def _ensure_rolls_open() -> None:
    global _rolls, _rolls_path
    if _rolls is not None:
        return
    try:
        logs_dir = _logs_dir()
        stamp = _session_stamp()
        _rolls_path = logs_dir / f"session_{stamp}_rolls.jsonl"
        _rolls = _rolls_path.open("a", encoding="utf-8")
    except Exception:
        _rolls = None


def path() -> Optional[Path]:
    return _clean_path


def rolls_path() -> Optional[Path]:
    return _rolls_path


def _emit(handle, text: str) -> None:
    if handle is None:
        return
    try:
        handle.write(text if text.endswith("\n") else text + "\n")
        handle.flush()
    except Exception:
        pass


def diag(line: str) -> None:
    """Append one diagnostic line to the debug log."""
    _ensure_open()
    _emit(_debug, line)


def beat(header: str, text: str) -> None:
    """Append one beat's narration to the transcript log."""
    global _beat_n
    _ensure_open()
    _beat_n += 1
    _emit(_clean, f"\n## Beat {_beat_n} — {header}\n\n{text.strip()}\n")


def log_resolution(record: dict[str, Any]) -> None:
    """Append one structured mechanical resolution entry to the session JSONL log."""
    _ensure_rolls_open()
    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "beat": _beat_n,
        **record,
    }
    try:
        line = json.dumps(entry, ensure_ascii=False)
    except TypeError:
        line = json.dumps(entry, ensure_ascii=False, default=str)
    _emit(_rolls, line)


def _close_all() -> None:
    global _clean, _debug, _rolls
    for handle in (_clean, _debug, _rolls):
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
    _clean = None
    _debug = None
    _rolls = None


atexit.register(_close_all)
