"""Deterministic enemy AI, constrained AI companion turn picker, and turn batching."""

from __future__ import annotations

import json
import random
import re
from typing import Any, Callable

from ttrpg_crew.game.combat import (
    CombatEncounter,
    CombatEvent,
    Combatant,
    LegalMove,
    check_combat_end,
    format_combat_hud,
    legal_moves_for_combatant,
    resolve_combat_move,
    resolve_downed_turn,
    sync_combatant_from_state,
)
from ttrpg_crew.game.state import GameState

CompletionFn = Callable[[str, str, dict[str, Any], str], str]


def _pick_first_by_kind(moves: list[LegalMove], kind: str) -> LegalMove | None:
    return next((m for m in moves if m.kind == kind), None)


def choose_enemy_move(
    encounter: CombatEncounter,
    actor: Combatant,
    legal_moves: list[LegalMove],
    game_state: GameState,
) -> LegalMove:
    """Deterministically select one legal move for an enemy based on its tactical role."""
    attack_moves = [m for m in legal_moves if m.kind == "attack"]
    role = (actor.role or "bruiser").lower()

    if role in ("caster", "ranged"):
        has_ranged = any(a.range_band != "engaged" for a in actor.attacks)
        engaged_party = any(c.range_band == "engaged" for c in encounter.standing_party())
        move_back = _pick_first_by_kind(legal_moves, "move_back")
        if has_ranged and actor.range_band == "engaged" and engaged_party and move_back is not None:
            return move_back

        if attack_moves:
            # Prefer ranged attacks against the lowest-AC (then lowest-HP) standing target.
            def _ranged_key(m: LegalMove) -> tuple[int, int, int]:
                atk = actor.attacks[m.attack_index]
                target = encounter.by_id(m.target_id)
                ac = target.ac if target is not None else 99
                hp = target.hp if target is not None else 999
                return (0 if atk.range_band != "engaged" else 1, ac, hp)

            return min(attack_moves, key=_ranged_key)

    elif role == "skirmisher":
        if attack_moves:
            def _skirmisher_key(m: LegalMove) -> tuple[int, int]:
                target = encounter.by_id(m.target_id)
                hp = target.hp if target is not None else 999
                ac = target.ac if target is not None else 99
                return (hp, ac)

            return min(attack_moves, key=_skirmisher_key)

    else:
        # Bruiser: prefer engaged targets, then protagonist / highest HP threat.
        if attack_moves:
            def _bruiser_key(m: LegalMove) -> tuple[int, int, int]:
                target = encounter.by_id(m.target_id)
                engaged_pref = 0 if (target is not None and target.range_band == "engaged") else 1
                player_pref = 0 if (target is not None and target.side == "player") else 1
                hp = -(target.hp if target is not None else 0)
                return (engaged_pref, player_pref, hp)

            return min(attack_moves, key=_bruiser_key)

    closer = _pick_first_by_kind(legal_moves, "move_closer")
    if closer is not None:
        return closer
    dodge = _pick_first_by_kind(legal_moves, "dodge")
    return dodge if dodge is not None else legal_moves[0]


def _order_for_companion(encounter: CombatEncounter, actor: Combatant) -> str:
    orders = encounter.tactical_orders
    if not orders:
        return ""
    for key in (actor.id, actor.name, actor.name.split()[0] if actor.name else "", "party", "all"):
        if key:
            for ok, val in orders.items():
                if ok.casefold() == key.casefold() and val.strip():
                    return val.strip()
    return ""


def _default_companion_move(
    encounter: CombatEncounter,
    actor: Combatant,
    legal_moves: list[LegalMove],
    game_state: GameState,
) -> LegalMove:
    """Deterministic fallback when no LLM is available or the LLM returns an invalid move."""
    # Always prioritize stabilizing a downed protagonist or ally.
    stabilize_moves = [m for m in legal_moves if m.kind == "stabilize"]
    if stabilize_moves:
        protagonist = encounter.protagonist_combatant()
        if protagonist is not None:
            pc_stab = next((m for m in stabilize_moves if m.target_id == protagonist.id), None)
            if pc_stab is not None:
                return pc_stab
        return stabilize_moves[0]

    order = _order_for_companion(encounter, actor).lower()
    if order:
        if any(w in order for w in ("dodge", "defend", "defensive", "cover")):
            dodge = _pick_first_by_kind(legal_moves, "dodge")
            if dodge is not None:
                return dodge
        if any(w in order for w in ("back", "retreat", "range", "distance")):
            back = _pick_first_by_kind(legal_moves, "move_back")
            if back is not None:
                return back
        if any(w in order for w in ("help", "assist", "distract", "flank")):
            help_move = _pick_first_by_kind(legal_moves, "help")
            if help_move is not None:
                return help_move
        # Honor focus-target orders if the order names a living enemy.
        for m in legal_moves:
            if m.kind == "attack":
                target = encounter.by_id(m.target_id)
                if target is not None and any(
                    tok in order for tok in target.name.lower().split() if len(tok) >= 3
                ):
                    return m

    attack_moves = [m for m in legal_moves if m.kind == "attack"]
    if actor.role in ("caster", "ranged"):
        has_ranged = any(a.range_band != "engaged" for a in actor.attacks)
        engaged_enemy = any(e.range_band == "engaged" for e in encounter.living_enemies())
        move_back = _pick_first_by_kind(legal_moves, "move_back")
        if has_ranged and actor.range_band == "engaged" and engaged_enemy and move_back is not None:
            return move_back

    if attack_moves:
        def _target_key(m: LegalMove) -> tuple[int, int]:
            target = encounter.by_id(m.target_id)
            hp = target.hp if target is not None else 999
            atk = actor.attacks[m.attack_index]
            return (hp, -atk.attack_bonus)

        return min(attack_moves, key=_target_key)

    closer = _pick_first_by_kind(legal_moves, "move_closer")
    if closer is not None:
        return closer
    help_move = _pick_first_by_kind(legal_moves, "help")
    if help_move is not None:
        return help_move
    dodge = _pick_first_by_kind(legal_moves, "dodge")
    return dodge if dodge is not None else legal_moves[0]


def choose_companion_move(
    encounter: CombatEncounter,
    actor: Combatant,
    legal_moves: list[LegalMove],
    game_state: GameState,
    *,
    profile: dict[str, Any] | None = None,
    llm: Any = None,
    completion_fn: CompletionFn | None = None,
) -> tuple[LegalMove, str]:
    """Pick one legal combat move and brief callout for an AI companion.

    Uses a constrained JSON-schema completion when llm or completion_fn is
    supplied; falls back to deterministic heuristics on invalid output.
    """
    if llm is None and completion_fn is None:
        return _default_companion_move(encounter, actor, legal_moves, game_state), ""

    valid_by_id = {m.id: m for m in legal_moves}
    valid_ids = list(valid_by_id.keys())
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            "move_id": {"type": "string", "enum": valid_ids},
            "callout": {"type": "string"},
        },
        "required": ["move_id", "callout"],
        "additionalProperties": False,
    }

    persona = str((profile or {}).get("persona") or "").strip()
    order = _order_for_companion(encounter, actor)
    system = (
        f"You are {actor.name}, an AI party companion in D&D 5e combat. "
        "Choose EXACTLY ONE move_id from the legal moves list and give a short "
        "in-character combat callout (under 15 words, no dice or game terms). "
        "Return JSON with keys 'move_id' and 'callout'."
    )
    if persona:
        system += f"\nPersona: {persona}"

    moves_text = "\n".join(f"- {m.id}: {m.label}" for m in legal_moves)
    user_parts = [format_combat_hud(encounter, game_state)]
    if order:
        user_parts.append(f"Player tactical order (honor if legal): {order}")
    user_parts.append(f"Legal moves for {actor.name}:\n{moves_text}")
    user = "\n\n".join(user_parts)

    raw = ""
    try:
        if completion_fn is not None:
            raw = completion_fn(system, user, schema, "companion_combat_turn")
        else:
            from ttrpg_crew.services.llm_call import json_completion

            raw = json_completion(
                llm, system, user, schema=schema, name="companion_combat_turn"
            )
    except Exception:
        raw = ""

    if raw:
        match = re.search(r"\{.*\}", raw, re.S)
        if match:
            try:
                data = json.loads(match.group(0))
                move_id = str(data.get("move_id", "")).strip()
                if move_id in valid_by_id:
                    callout = " ".join(str(data.get("callout", "")).split()).strip('" ')
                    return valid_by_id[move_id], callout[:140]
            except (ValueError, TypeError, AttributeError):
                pass

    return _default_companion_move(encounter, actor, legal_moves, game_state), ""


def advance_non_player_turns(
    encounter: CombatEncounter,
    game_state: GameState,
    *,
    character_profiles: dict[str, dict[str, Any]] | None = None,
    llm: Any = None,
    completion_fn: CompletionFn | None = None,
    rng: random.Random | None = None,
    on_event: Callable[[CombatEvent], None] | None = None,
) -> list[CombatEvent]:
    """Resolve sequential companion/enemy turns until a standing player turn or combat end.

    If the player is unconscious at 0 HP on their turn, automatically resolves
    their 5e Death Saving Throw and continues until they wake up (nat 20),
    combat ends (victory/costly defeat), or the safety cap is reached.
    """
    profiles = character_profiles or {}
    gen = rng if rng is not None else random.Random()
    events: list[CombatEvent] = []
    max_steps = max(1, len(encounter.order)) * 4

    for _ in range(max_steps):
        if check_combat_end(encounter, game_state):
            break

        actor = encounter.current_combatant()
        if actor is None:
            break
        sync_combatant_from_state(actor, game_state)

        if actor.dead:
            encounter.advance_turn()
            continue

        if actor.side == "player":
            if actor.is_standing:
                break
            ev = resolve_downed_turn(encounter, actor, game_state, rng=gen)
            if ev is not None:
                events.append(ev)
                if on_event is not None:
                    on_event(ev)
            if check_combat_end(encounter, game_state):
                break
            # Nat 20 wakes the player at 1 HP — let them take their turn now.
            if actor.is_standing:
                break
            encounter.advance_turn()
            continue

        if not actor.is_standing:
            if actor.is_party:
                ev = resolve_downed_turn(encounter, actor, game_state, rng=gen)
                if ev is not None:
                    events.append(ev)
                    if on_event is not None:
                        on_event(ev)
            encounter.advance_turn()
            continue

        moves = legal_moves_for_combatant(encounter, actor, game_state)
        if not moves:
            encounter.advance_turn()
            continue

        callout = ""
        if actor.side == "enemy":
            chosen = choose_enemy_move(encounter, actor, moves, game_state)
        else:
            chosen, callout = choose_companion_move(
                encounter,
                actor,
                moves,
                game_state,
                profile=profiles.get(actor.id),
                llm=llm,
                completion_fn=completion_fn,
            )

        ev = resolve_combat_move(
            encounter, actor, chosen, game_state, rng=gen, callout=callout
        )
        events.append(ev)
        if on_event is not None:
            on_event(ev)

        if check_combat_end(encounter, game_state):
            break
        encounter.advance_turn()

    return events
