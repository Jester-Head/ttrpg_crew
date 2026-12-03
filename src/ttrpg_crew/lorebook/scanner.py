"""Deterministic lorebook scanner with regex/logic matching, recursion, and inclusion groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Mapping, Sequence

from ttrpg_crew.lorebook.schema import Lorebook, LoreEffectTimer, LoreEntry
from ttrpg_crew.lorebook.state import is_on_cooldown, is_sticky

_REGEX_KEY_RE = re.compile(r"^/(.+)/([ims]*)$", re.DOTALL)
_MAX_REGEX_LEN = 200


@dataclass(frozen=True)
class ScanContext:
    """Read-only snapshot of conversation and GameState fields used for lore scanning."""

    transcript_turns: Sequence[str] = ()
    player_input: str = ""
    location: str = ""
    party_goal: str = ""
    active_npcs: Sequence[str] = ()
    known_facts: Sequence[str] = ()
    combat_text: str = ""
    beat_number: int = 0


@dataclass(frozen=True)
class ScanResult:
    """Activated lorebook entries for one audience, separated by trigger source."""

    entries: list[LoreEntry] = field(default_factory=list)
    newly_triggered_ids: tuple[str, ...] = ()
    sticky_ids: tuple[str, ...] = ()
    constant_ids: tuple[str, ...] = ()


@lru_cache(maxsize=1024)
def _compile_key(raw_key: str, case_sensitive: bool, match_whole_words: bool) -> re.Pattern[str] | None:
    key = raw_key.strip()
    if not key:
        return None
    regex_match = _REGEX_KEY_RE.match(key)
    if regex_match:
        pattern, flag_str = regex_match.group(1), regex_match.group(2)
        if len(pattern) > _MAX_REGEX_LEN:
            return None
        flags = 0
        if "i" in flag_str:
            flags |= re.IGNORECASE
        if "m" in flag_str:
            flags |= re.MULTILINE
        if "s" in flag_str:
            flags |= re.DOTALL
        try:
            return re.compile(pattern, flags)
        except re.error:
            return None

    escaped = re.escape(key)
    if match_whole_words:
        prefix = r"(?<!\w)" if key[0].isalnum() or key[0] == "_" else ""
        suffix = r"(?!\w)" if key[-1].isalnum() or key[-1] == "_" else ""
        pattern = f"{prefix}{escaped}{suffix}"
    else:
        pattern = escaped
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(pattern, flags)


def _match_keys(
    keys: Sequence[str],
    haystack: str,
    *,
    case_sensitive: bool,
    match_whole_words: bool,
) -> int:
    """Return the count of distinct keys matching haystack."""
    if not keys or not haystack:
        return 0
    hits = 0
    for raw_key in keys:
        compiled = _compile_key(raw_key, case_sensitive, match_whole_words)
        if compiled is not None and compiled.search(haystack) is not None:
            hits += 1
    return hits


def _entry_matches(
    entry: LoreEntry,
    primary_haystack: str,
    *,
    secondary_haystack: str | None = None,
) -> int:
    """Return keyword score (> 0) if entry matches under primary + secondary logic, else 0."""
    primary_hits = _match_keys(
        entry.keys,
        primary_haystack,
        case_sensitive=entry.case_sensitive,
        match_whole_words=entry.match_whole_words,
    )
    if primary_hits == 0:
        return 0

    valid_secondary = [k for k in entry.secondary_keys if k and k.strip()]
    if not valid_secondary:
        return primary_hits

    sec_target = primary_haystack if secondary_haystack is None else secondary_haystack
    sec_hits = _match_keys(
        valid_secondary,
        sec_target,
        case_sensitive=entry.case_sensitive,
        match_whole_words=entry.match_whole_words,
    )
    total_sec = len(valid_secondary)

    if entry.logic == "and_any":
        return (primary_hits + sec_hits) if sec_hits >= 1 else 0
    if entry.logic == "and_all":
        return (primary_hits + sec_hits) if sec_hits == total_sec else 0
    if entry.logic == "not_any":
        return primary_hits if sec_hits == 0 else 0
    if entry.logic == "not_all":
        return primary_hits if sec_hits < total_sec else 0
    return 0


def _build_entry_buffer(entry: LoreEntry, context: ScanContext, default_depth: int) -> str:
    parts: list[str] = []
    sources = set(entry.match_sources)
    if "transcript" in sources and context.transcript_turns:
        depth = default_depth if entry.scan_depth is None else entry.scan_depth
        if depth > 0:
            parts.extend(context.transcript_turns[-depth:])
    if "player_input" in sources and context.player_input:
        parts.append(context.player_input)
    if "location" in sources and context.location:
        parts.append(context.location)
    if "party_goal" in sources and context.party_goal:
        parts.append(context.party_goal)
    if "active_npcs" in sources and context.active_npcs:
        parts.append("\n".join(context.active_npcs))
    if "known_facts" in sources and context.known_facts:
        parts.append("\n".join(context.known_facts))
    if "combat" in sources and context.combat_text:
        parts.append(context.combat_text)
    return "\n".join(p for p in parts if p)


def _resolve_groups(
    active: dict[str, LoreEntry],
    *,
    constant_ids: set[str],
    sticky_ids: set[str],
    scores: dict[str, int],
) -> dict[str, LoreEntry]:
    """Keep one deterministic winner per non-empty inclusion group."""
    grouped: dict[str, list[LoreEntry]] = {}
    ungrouped: dict[str, LoreEntry] = {}
    for entry_id, entry in active.items():
        grp = entry.group.strip()
        if grp:
            grouped.setdefault(grp, []).append(entry)
        else:
            ungrouped[entry_id] = entry

    resolved = dict(ungrouped)
    for contenders in grouped.values():
        if len(contenders) == 1:
            resolved[contenders[0].id] = contenders[0]
            continue
        winner = min(
            contenders,
            key=lambda e: (
                0 if e.id in constant_ids else 1,
                0 if e.id in sticky_ids else 1,
                0 if e.prioritize_inclusion else 1,
                -scores.get(e.id, 0),
                -e.order,
                e.id,
            ),
        )
        resolved[winner.id] = winner
    return resolved


def scan_lorebook(
    book: Lorebook,
    context: ScanContext,
    *,
    effects: Mapping[str, LoreEffectTimer] | None = None,
    audience: str | None = None,
) -> ScanResult:
    """Evaluate book against context in read-only mode, returning activated entries."""
    effects_map: Mapping[str, LoreEffectTimer] = effects or {}
    candidates: list[LoreEntry] = []
    for entry in book.entries:
        if not entry.enabled:
            continue
        if not entry.visible_to(audience):
            continue
        if context.beat_number < entry.delay:
            continue
        if is_on_cooldown(effects_map, entry.id):
            continue
        candidates.append(entry)

    active: dict[str, LoreEntry] = {}
    constant_ids: set[str] = set()
    sticky_ids: set[str] = set()
    newly_triggered: set[str] = set()
    scores: dict[str, int] = {}

    # 1. Force-activate constant and active sticky entries.
    remaining: list[LoreEntry] = []
    for entry in candidates:
        if entry.constant:
            active[entry.id] = entry
            constant_ids.add(entry.id)
        elif is_sticky(effects_map, entry.id):
            active[entry.id] = entry
            sticky_ids.add(entry.id)
        else:
            remaining.append(entry)

    # 2. Pass 0: direct scan against each entry's configured sources.
    wave: list[LoreEntry] = [e for e in active.values() if not e.prevent_recursion]
    still_inactive: list[LoreEntry] = []
    entry_buffers: dict[str, str] = {}
    for entry in remaining:
        buf = _build_entry_buffer(entry, context, book.default_scan_depth)
        entry_buffers[entry.id] = buf
        if entry.recursion_only:
            still_inactive.append(entry)
            continue
        score = _entry_matches(entry, buf)
        if score > 0:
            active[entry.id] = entry
            newly_triggered.add(entry.id)
            scores[entry.id] = score
            if not entry.prevent_recursion:
                wave.append(entry)
        else:
            still_inactive.append(entry)

    # 3. Bounded recursion passes against newly activated entry contents.
    for _ in range(book.max_recursion_steps):
        if not wave or not still_inactive:
            break
        recursion_buf = "\n\n".join(e.content for e in wave if e.content)
        if not recursion_buf:
            break
        next_wave: list[LoreEntry] = []
        next_inactive: list[LoreEntry] = []
        for entry in still_inactive:
            if entry.exclude_recursion:
                next_inactive.append(entry)
                continue
            combined_secondary = (
                f"{entry_buffers.get(entry.id, '')}\n\n{recursion_buf}"
                if entry.secondary_keys
                else None
            )
            score = _entry_matches(entry, recursion_buf, secondary_haystack=combined_secondary)
            if score > 0:
                active[entry.id] = entry
                newly_triggered.add(entry.id)
                scores[entry.id] = score
                if not entry.prevent_recursion:
                    next_wave.append(entry)
            else:
                next_inactive.append(entry)
        wave = next_wave
        still_inactive = next_inactive

    # 4. Resolve inclusion groups deterministically.
    resolved = _resolve_groups(
        active,
        constant_ids=constant_ids,
        sticky_ids=sticky_ids,
        scores=scores,
    )

    surviving_new = tuple(sorted(newly_triggered & set(resolved)))
    surviving_sticky = tuple(sorted(sticky_ids & set(resolved)))
    surviving_const = tuple(sorted(constant_ids & set(resolved)))

    ordered_entries = sorted(
        resolved.values(),
        key=lambda e: (
            0 if e.id in constant_ids else (1 if e.id in sticky_ids else 2),
            -e.order,
            e.id,
        ),
    )
    return ScanResult(
        entries=ordered_entries,
        newly_triggered_ids=surviving_new,
        sticky_ids=surviving_sticky,
        constant_ids=surviving_const,
    )
