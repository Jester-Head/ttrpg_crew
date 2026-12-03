"""Deterministic keyword, regex, and state-bound lorebook engine."""

from ttrpg_crew.lorebook.loader import load_lorebooks, lorebook_dir
from ttrpg_crew.lorebook.scanner import ScanContext, ScanResult, scan_lorebook
from ttrpg_crew.lorebook.schema import Lorebook, LoreEffectTimer, LoreEntry
from ttrpg_crew.lorebook.state import advance_lore_effects, is_on_cooldown, is_sticky

__all__ = [
    "Lorebook",
    "LoreEffectTimer",
    "LoreEntry",
    "ScanContext",
    "ScanResult",
    "advance_lore_effects",
    "is_on_cooldown",
    "is_sticky",
    "load_lorebooks",
    "lorebook_dir",
    "scan_lorebook",
]
