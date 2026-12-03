"""Pydantic models for YAML lorebooks and save-safe timed-effect timers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from ttrpg_crew.prompts.assembler import LoreItem

SelectiveLogic = Literal["and_any", "and_all", "not_any", "not_all"]
LorePosition = Literal["prefix", "scene", "at_depth", "outlet"]
LoreRole = Literal["system", "user", "assistant"]
LoreSource = Literal[
    "transcript",
    "player_input",
    "location",
    "party_goal",
    "active_npcs",
    "known_facts",
    "combat",
]

_DEFAULT_SOURCES: tuple[LoreSource, ...] = ("transcript", "player_input", "location")


class LoreEntry(BaseModel):
    """One atomic setting-canon card with activation rules and placement metadata."""

    id: str = Field(min_length=1)
    title: str = ""
    content: str = Field(min_length=1)
    enabled: bool = True
    constant: bool = False

    keys: list[str] = Field(default_factory=list)
    secondary_keys: list[str] = Field(default_factory=list)
    logic: SelectiveLogic = "and_any"
    match_whole_words: bool = True
    case_sensitive: bool = False
    scan_depth: int | None = Field(default=None, ge=0)

    audience: list[str] = Field(default_factory=lambda: ["gm"])
    match_sources: list[LoreSource] = Field(default_factory=lambda: list(_DEFAULT_SOURCES))

    position: LorePosition = "at_depth"
    depth: int = Field(default=1, ge=0)
    role: LoreRole = "system"
    outlet: str = ""
    order: int = 100

    sticky: int = Field(default=0, ge=0)
    cooldown: int = Field(default=0, ge=0)
    delay: int = Field(default=0, ge=0)

    exclude_recursion: bool = False
    prevent_recursion: bool = False
    recursion_only: bool = False

    group: str = ""
    prioritize_inclusion: bool = False
    ignore_budget: bool = False

    def visible_to(self, audience_id: str | None) -> bool:
        """Return True when this entry may be injected for audience_id (e.g. 'gm', 'companion:sirra')."""
        if not audience_id:
            return True
        target = audience_id.strip().casefold()
        allowed = {a.strip().casefold() for a in self.audience if a and a.strip()}
        if not allowed or "all" in allowed or target in allowed:
            return True
        if target.startswith("companion:") and "companion" in allowed:
            return True
        return False

    def to_lore_item(self, *, sticky: bool = False) -> LoreItem:
        priority = 2 if self.constant else (1 if sticky else 0)
        return LoreItem(
            id=self.id,
            content=self.content.strip(),
            position=self.position,
            depth=self.depth,
            role=self.role,
            order=self.order,
            outlet=self.outlet,
            ignore_budget=self.ignore_budget,
            priority=priority,
        )


class Lorebook(BaseModel):
    """Collection of lorebook entries with book-wide scan and recursion defaults."""

    book_id: str = "default"
    default_scan_depth: int = Field(default=4, ge=0)
    max_recursion_steps: int = Field(default=2, ge=0, le=5)
    entries: list[LoreEntry] = Field(default_factory=list)


@dataclass(frozen=True)
class LoreEffectTimer:
    """Per-entry sticky and cooldown counters stored on GameState."""

    sticky_remaining: int = 0
    cooldown_remaining: int = 0
    last_triggered_beat: int = -1

    def to_dict(self) -> dict[str, int]:
        return {
            "sticky_remaining": self.sticky_remaining,
            "cooldown_remaining": self.cooldown_remaining,
            "last_triggered_beat": self.last_triggered_beat,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LoreEffectTimer:
        return cls(
            sticky_remaining=max(0, int(data.get("sticky_remaining", 0))),
            cooldown_remaining=max(0, int(data.get("cooldown_remaining", 0))),
            last_triggered_beat=int(data.get("last_triggered_beat", -1)),
        )
