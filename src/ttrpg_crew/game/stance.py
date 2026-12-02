"""Rule-based companion stance assignment from player approach keywords."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

_APPROACH_KEYWORDS: dict[str, tuple[str, ...]] = {
    "aggressive": ("attack", "fight", "force", "threaten", "draw", "strike", "shove", "demand"),
    "diplomatic": ("talk", "negotiate", "persuade", "reason", "offer", "bargain", "calm"),
    "stealthy": ("sneak", "quiet", "hide", "slip", "shadow", "pick", "steal", "creep"),
    "scholarly": ("study", "research", "examine", "read", "decipher", "analyze"),
    "compassionate": ("help", "save", "protect", "mercy", "comfort", "spare", "heal"),
}

_DISAGREE_AT = -1
_AGREE_AT = 2


@dataclass
class Stance:
    move: str  # "agree" | "disagree"
    approach: str
    strength: int  # 1 = soft, 2 = hard


_APPROACH_RES: dict[str, re.Pattern[str]] = {
    approach: re.compile(
        r"\b(?:" + "|".join(re.escape(kw) for kw in keywords) + r")(?:s|es|d|ed|ing)?\b",
        re.IGNORECASE,
    )
    for approach, keywords in _APPROACH_KEYWORDS.items()
}


def detect_approach(text: str) -> str | None:
    """Return the first approach implied by text, or None."""
    for approach, pattern in _APPROACH_RES.items():
        if pattern.search(text):
            return approach
    return None


def assign_stance(profile: dict[str, Any], player_input: str) -> Stance | None:
    """Return a companion's stance toward the player's action, or None."""
    approach = detect_approach(player_input)
    if not approach:
        return None
    dispositions = (profile.get("selection") or {}).get("approaches") or {}
    try:
        value = int(dispositions.get(approach, 0))
    except (TypeError, ValueError):
        return None
    if value <= _DISAGREE_AT:
        return Stance(move="disagree", approach=approach, strength=min(abs(value), 2))
    if value >= _AGREE_AT:
        return Stance(move="agree", approach=approach, strength=min(abs(value), 2))
    return None


def stance_directive(stance: Stance | None) -> str:
    """Render a stance as a directive line using config/directives.yaml."""
    if stance is None:
        return ""
    from ttrpg_crew.prompts.directives import directive

    key = f"stance_{stance.move}_{'hard' if stance.strength >= 2 else 'soft'}"
    return directive(key, approach=stance.approach)
