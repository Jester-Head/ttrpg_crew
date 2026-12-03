"""In-memory session transcript with tail truncation for prompt context."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from ttrpg_crew.prompts.assembler import HistoryTurn
from ttrpg_crew.prompts.budget import TokenCounter


@dataclass
class TranscriptEntry:
    speaker: str
    message: str
    kind: str = "visible"
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


@dataclass
class Transcript:
    entries: list[TranscriptEntry] = field(default_factory=list)

    def append(self, speaker: str, message: str, kind: str = "visible") -> None:
        self.entries.append(
            TranscriptEntry(
                speaker=speaker,
                message=message,
                kind=kind,
            )
        )

    def visible_text(self) -> str:
        lines = []
        for entry in self.entries:
            if entry.kind == "visible":
                lines.append(f"{entry.speaker}: {entry.message}")
        return "\n".join(lines)

    def tail(self, max_chars: int) -> str:
        """Return the newest visible entries that fit within max_chars."""
        lines: list[str] = []
        used = 0
        for entry in reversed(self.entries):
            if entry.kind != "visible":
                continue
            line = f"{entry.speaker}: {entry.message}"
            if used + len(line) > max_chars and lines:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(reversed(lines))

    def tail_entries(
        self, max_tokens: int, counter: TokenCounter | None = None
    ) -> list[TranscriptEntry]:
        """Return the newest visible entries that fit within max_tokens."""
        if max_tokens <= 0:
            return []
        tok = counter or TokenCounter()
        kept: list[TranscriptEntry] = []
        used = 0
        for entry in reversed(self.entries):
            if entry.kind != "visible":
                continue
            cost = tok.count_message(f"{entry.speaker}: {entry.message}")
            if used + cost > max_tokens:
                break
            kept.append(entry)
            used += cost
        return list(reversed(kept))

    def tail_tokens(
        self, max_tokens: int, counter: TokenCounter | None = None
    ) -> str:
        """Return the newest visible entries formatted as text within max_tokens."""
        entries = self.tail_entries(max_tokens, counter=counter)
        return "\n".join(f"{e.speaker}: {e.message}" for e in entries)

    def history_turns(self, protagonist_name: str) -> list[HistoryTurn]:
        """Return chronological user/assistant turns for all visible entries."""
        protag = protagonist_name.strip().casefold()
        turns: list[HistoryTurn] = []
        for entry in self.entries:
            if entry.kind != "visible" or not entry.message.strip():
                continue
            is_player = entry.speaker.strip().casefold() == protag
            if is_player:
                turns.append(HistoryTurn(role="user", content=f"{entry.speaker}: {entry.message.strip()}"))
            else:
                turns.append(HistoryTurn(role="assistant", content=entry.message.strip()))
        return turns

    def full_text(self) -> str:
        return "\n".join(
            f"[{entry.kind}] {entry.speaker}: {entry.message}"
            for entry in self.entries
        )
