"""Pure timed-effect transitions for lorebook sticky and cooldown state."""

from __future__ import annotations

from typing import Mapping, Sequence

from ttrpg_crew.lorebook.schema import LoreEffectTimer, LoreEntry


def is_sticky(effects: Mapping[str, LoreEffectTimer], entry_id: str) -> bool:
    timer = effects.get(entry_id)
    return timer is not None and timer.sticky_remaining > 0


def is_on_cooldown(effects: Mapping[str, LoreEffectTimer], entry_id: str) -> bool:
    timer = effects.get(entry_id)
    return timer is not None and timer.sticky_remaining == 0 and timer.cooldown_remaining > 0


def advance_lore_effects(
    effects: Mapping[str, LoreEffectTimer],
    *,
    entries_by_id: Mapping[str, LoreEntry],
    newly_triggered_ids: Sequence[str],
    beat_number: int,
) -> dict[str, LoreEffectTimer]:
    """Return updated timers after one committed beat without mutating the input mapping.

    Invariants:
    - Re-matching a keyword while sticky is active never extends sticky_remaining.
    - Cooldown begins once sticky expires (or immediately after a non-sticky trigger).
    """
    next_effects: dict[str, LoreEffectTimer] = {}

    # 1. Tick existing active timers from prior beats.
    for entry_id, timer in effects.items():
        entry = entries_by_id.get(entry_id)
        if timer.sticky_remaining > 0:
            rem = timer.sticky_remaining - 1
            if rem > 0:
                next_effects[entry_id] = LoreEffectTimer(
                    sticky_remaining=rem,
                    cooldown_remaining=0,
                    last_triggered_beat=timer.last_triggered_beat,
                )
            elif entry is not None and entry.cooldown > 0:
                next_effects[entry_id] = LoreEffectTimer(
                    sticky_remaining=0,
                    cooldown_remaining=entry.cooldown,
                    last_triggered_beat=timer.last_triggered_beat,
                )
        elif timer.cooldown_remaining > 0:
            rem = timer.cooldown_remaining - 1
            if rem > 0:
                next_effects[entry_id] = LoreEffectTimer(
                    sticky_remaining=0,
                    cooldown_remaining=rem,
                    last_triggered_beat=timer.last_triggered_beat,
                )

    # 2. Start timers for entries newly triggered on this beat (never extending active sticky/cooldown).
    for entry_id in newly_triggered_ids:
        if is_sticky(effects, entry_id) or is_on_cooldown(effects, entry_id):
            continue
        entry = entries_by_id.get(entry_id)
        if entry is None:
            continue
        if entry.sticky > 0:
            next_effects[entry_id] = LoreEffectTimer(
                sticky_remaining=entry.sticky,
                cooldown_remaining=0,
                last_triggered_beat=beat_number,
            )
        elif entry.cooldown > 0:
            next_effects[entry_id] = LoreEffectTimer(
                sticky_remaining=0,
                cooldown_remaining=entry.cooldown,
                last_triggered_beat=beat_number,
            )

    return next_effects
