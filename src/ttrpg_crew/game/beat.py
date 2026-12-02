"""Structured beat output with per-speaker segments and parsed GM tags."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ttrpg_crew.game.roll_request import RollRequest


@dataclass
class BeatSegment:
    speaker_id: str  # "GM" or companion id
    speaker_name: str
    text: str

    @property
    def is_gm(self) -> bool:
        return self.speaker_id == "GM"

    def render(self) -> str:
        return self.text if self.is_gm else f"{self.speaker_name}: {self.text}"


@dataclass
class Beat:
    segments: list[BeatSegment] = field(default_factory=list)
    closing_prompt: str = ""
    # Kept out of __str__ so suggested actions do not enter the transcript.
    suggested_actions: list[str] = field(default_factory=list)
    location_tag: str | None = None
    combat_tag: str | None = None  # "start" | "end" | None
    combat_adversary: str | None = None
    roll_request: RollRequest | None = None

    def __str__(self) -> str:
        lines = [seg.render() for seg in self.segments if seg.text]
        if self.closing_prompt:
            lines.append(self.closing_prompt)
        return "\n\n".join(lines)
