"""Tests for D&D 5e combat encounters, range bands, AI turns, death saves, and costly defeat."""

import random

from ttrpg_crew.game.combat import (
    apply_costly_defeat,
    build_adversary_combatant,
    can_reach,
    check_combat_end,
    format_combat_context_for_gm,
    format_combat_hud,
    legal_moves_for_combatant,
    pair_distance,
    parse_adversary_spec,
    resolve_combat_move,
    resolve_downed_turn,
    start_combat,
)
from ttrpg_crew.game.combat_ai import (
    choose_companion_move,
    choose_enemy_move,
)
from ttrpg_crew.game.commands import (
    finish_combat_turn_after_stunt,
    handle_slash_command,
    run_combat_turn,
)
from ttrpg_crew.game.dnd_sheet import build_character_sheet
from ttrpg_crew.game.state import CharacterState, GameState

SAMPLE_CATALOG = {
    "bandit": {
        "name": "Bandit",
        "role": "bruiser",
        "hp": 11,
        "ac": 12,
        "dex_mod": 1,
        "attacks": [
            {
                "name": "Scimitar",
                "attack_bonus": 3,
                "damage_dice": "1d6",
                "damage_bonus": 1,
                "damage_type": "slashing",
                "range_band": "engaged",
            }
        ],
    },
    "cultist": {
        "name": "Cultist",
        "role": "caster",
        "hp": 9,
        "ac": 12,
        "dex_mod": 1,
        "attacks": [
            {
                "name": "Dark Bolt",
                "attack_bonus": 3,
                "damage_dice": "1d6",
                "damage_bonus": 1,
                "damage_type": "necrotic",
                "range_band": "far",
            },
            {
                "name": "Dagger",
                "attack_bonus": 3,
                "damage_dice": "1d4",
                "damage_bonus": 1,
                "damage_type": "piercing",
                "range_band": "engaged",
            },
        ],
    },
    "wolf": {
        "name": "Wolf",
        "role": "skirmisher",
        "hp": 11,
        "ac": 13,
        "dex_mod": 2,
        "attacks": [
            {
                "name": "Bite",
                "attack_bonus": 4,
                "damage_dice": "2d4",
                "damage_bonus": 2,
                "damage_type": "piercing",
                "range_band": "engaged",
            }
        ],
    },
}


def _make_party_state() -> GameState:
    pc_sheet = build_character_sheet(
        {
            "name": "Courier",
            "class_name": "Rogue",
            "sheet": {"level": 1, "ability_scores": {"dex": 16, "con": 12, "wis": 12}},
        }
    )
    ally_sheet = build_character_sheet(
        {
            "name": "Alice Mercer",
            "class_name": "Fighter",
            "sheet": {"level": 1, "ability_scores": {"str": 16, "dex": 12, "con": 14}},
        }
    )
    return GameState(
        campaign_premise="",
        location="Dock",
        scene_type="combat",
        protagonist=CharacterState(id="protagonist", name="Courier", sheet=pc_sheet, heroic_inspiration=True),
        characters={"alice": CharacterState(id="alice", name="Alice Mercer", sheet=ally_sheet)},
        clocks={"The Clade Closes In": {"filled": 1, "segments": 4}},
    )


def test_parse_adversary_spec_and_fallback_scaling():
    assert parse_adversary_spec("bandit") == [("bandit", 1)]
    assert parse_adversary_spec("bandit x2, wolf") == [
        ("bandit", 2),
        ("wolf", 1),
    ]
    assert parse_adversary_spec("2 guard") == [("guard", 2)]
    assert parse_adversary_spec("") == [("hostile", 1)]

    fallback = build_adversary_combatant("canal_stalker", SAMPLE_CATALOG, instance_id="enemy_1", party_level=3)
    assert fallback.name == "Canal Stalker"
    assert fallback.hp == 28
    assert fallback.ac == 12
    assert len(fallback.attacks) == 1


def test_range_bands_and_legal_moves():
    assert pair_distance("engaged", "engaged") == "engaged"
    assert pair_distance("engaged", "near") == "near"
    assert pair_distance("near", "far") == "far"
    assert can_reach("engaged", "engaged") is True
    assert can_reach("engaged", "near") is False
    assert can_reach("near", "engaged") is True
    assert can_reach("far", "far") is True

    state = _make_party_state()
    enc = start_combat(state, "bandit", SAMPLE_CATALOG, rng=random.Random(1))
    pc = enc.protagonist_combatant()
    enemy = enc.living_enemies()[0]
    assert pc is not None
    # Both start at "near": Rogue has Shortbow (far) reachable, Shortsword (engaged) not reachable yet.
    moves = legal_moves_for_combatant(enc, pc, state)
    attack_labels = [m.label for m in moves if m.kind == "attack"]
    assert any("Shortbow" in lbl for lbl in attack_labels)
    assert not any("Shortsword" in lbl for lbl in attack_labels)
    assert any(m.kind == "move_closer" for m in moves)

    # After both engage, Shortsword is reachable and Shortbow flags melee disadvantage.
    pc.range_band = "engaged"
    enemy.range_band = "engaged"
    engaged_moves = legal_moves_for_combatant(enc, pc, state)
    engaged_labels = [m.label for m in engaged_moves if m.kind == "attack"]
    assert any("Shortsword" in lbl for lbl in engaged_labels)
    assert any("Shortbow" in lbl and "disadvantage in melee" in lbl for lbl in engaged_labels)


def test_enemy_role_ai_and_constrained_companion_ai():
    state = _make_party_state()
    enc = start_combat(state, "cultist, wolf", SAMPLE_CATALOG, rng=random.Random(3))

    # Engaged caster with ranged attack prefers falling back.
    cultist = next(e for e in enc.living_enemies() if e.source_key == "cultist")
    pc = enc.protagonist_combatant()
    assert pc is not None
    cultist.range_band = "engaged"
    pc.range_band = "engaged"
    cultist_moves = legal_moves_for_combatant(enc, cultist, state)
    assert choose_enemy_move(enc, cultist, cultist_moves, state).kind == "move_back"

    # Skirmisher picks lowest-HP standing party member when both are engaged.
    wolf = next(e for e in enc.living_enemies() if e.source_key == "wolf")
    ally = next(c for c in enc.order if c.side == "companion")
    wolf.range_band = "engaged"
    ally.range_band = "engaged"
    state.protagonist.apply_damage(5)  # type: ignore[union-attr]
    wolf_moves = legal_moves_for_combatant(enc, wolf, state)
    wolf_choice = choose_enemy_move(enc, wolf, wolf_moves, state)
    assert wolf_choice.kind == "attack"
    assert wolf_choice.target_id == pc.id

    # Constrained companion AI honors valid JSON move_id and falls back on invalid output.
    ally_moves = legal_moves_for_combatant(enc, ally, state)
    dodge_id = next(m.id for m in ally_moves if m.kind == "dodge")
    picked, callout = choose_companion_move(
        enc,
        ally,
        ally_moves,
        state,
        completion_fn=lambda _s, _u, _sc, _n: f'{{"move_id": "{dodge_id}", "callout": "Holding the line!"}}',
    )
    assert picked.id == dodge_id
    assert callout == "Holding the line!"

    # Invalid move_id falls back cleanly to a legal move.
    fallback_move, fallback_callout = choose_companion_move(
        enc,
        ally,
        ally_moves,
        state,
        completion_fn=lambda _s, _u, _sc, _n: '{"move_id": "illegal_teleport", "callout": "nope"}',
    )
    assert fallback_move in ally_moves
    assert fallback_callout == ""


def test_companion_prioritizes_stabilizing_downed_protagonist_and_orders():
    state = _make_party_state()
    enc = start_combat(state, "bandit", SAMPLE_CATALOG, rng=random.Random(2))
    ally = next(c for c in enc.order if c.side == "companion")

    # /order command sets companion tactical order.
    state.combat = enc
    res = handle_slash_command("/order alice dodge", state)
    assert res is not None and "Alice Mercer" in res.text
    moves = legal_moves_for_combatant(enc, ally, state)
    chosen, _ = choose_companion_move(enc, ally, moves, state)
    assert chosen.kind == "dodge"

    # Downed protagonist overrides normal orders -> companion attempts Stabilize.
    state.protagonist.apply_damage(99)  # type: ignore[union-attr]
    moves_down = legal_moves_for_combatant(enc, ally, state)
    chosen_down, _ = choose_companion_move(enc, ally, moves_down, state)
    assert chosen_down.kind == "stabilize"
    assert chosen_down.target_id == "protagonist"


def test_death_saves_and_fail_forward_costly_defeat():
    state = _make_party_state()
    enc = start_combat(state, "bandit", SAMPLE_CATALOG, rng=random.Random(4))
    pc = enc.protagonist_combatant()
    ally = next(c for c in enc.order if c.side == "companion")
    assert pc is not None

    # Drop both protagonist and ally to 0 HP -> defeat triggers costly defeat.
    state.protagonist.apply_damage(99)  # type: ignore[union-attr]
    state.characters["alice"].apply_damage(99)
    assert check_combat_end(enc, state) == "defeat"

    note = apply_costly_defeat(state)
    assert state.protagonist is not None
    assert state.protagonist.dead is False
    assert state.protagonist.current_hp == 1
    assert state.protagonist.exhaustion == 1
    assert state.clocks["The Clade Closes In"]["filled"] == 2
    assert "1 HP" in note

    # Direct death save resolution when protagonist is downed (with standing ally so fight continues).
    state.characters["alice"].apply_healing(10)
    state.protagonist.apply_damage(10)
    ev = resolve_downed_turn(enc, pc, state, rng=random.Random(99))
    assert ev is not None
    assert ev.kind == "death_save"
    assert ev.receipt


def test_combat_turn_batching_serialization_and_victory():
    state = _make_party_state()
    enc = start_combat(state, "bandit", SAMPLE_CATALOG, rng=random.Random(10))
    state.combat = enc

    # Round-trip CombatEncounter through GameState.to_dict / from_dict.
    restored = GameState.from_dict(state.to_dict())
    assert restored.combat is not None
    assert restored.combat.round_num == enc.round_num
    assert len(restored.combat.order) == len(enc.order)

    # Set enemy to 1 HP and force player turn first to test interactive turn + victory.
    enemy = enc.living_enemies()[0]
    enemy.hp = 1
    enemy.ac = 5  # Make hit nearly guaranteed.
    pc = enc.protagonist_combatant()
    assert pc is not None
    enc.turn_index = enc.order.index(pc)

    printed: list[str] = []
    logged: list[dict] = []
    # Peek /status, then pick option 1 (Shortbow attack).
    inputs = iter(["/status", "1", "y"])
    outcome = run_combat_turn(
        enc,
        state,
        input_fn=lambda _p: next(inputs, "n"),
        print_fn=printed.append,
        rng=random.Random(12),
        on_log=logged.append,
    )
    assert outcome.quit_requested is False
    assert len(outcome.events) >= 1
    assert any("Combat — Round" in line for line in printed)
    assert len(logged) >= 1
    assert "Resolved actions this beat" in outcome.combat_context
    assert format_combat_hud(enc, state)
    assert format_combat_context_for_gm(enc, state, list(outcome.events))


def test_one_step_engagement_opportunity_attack_and_costly_defeat_cap():
    state = _make_party_state()
    enc = start_combat(state, "bandit", SAMPLE_CATALOG, rng=random.Random(5))
    pc = enc.protagonist_combatant()
    enemy = enc.living_enemies()[0]
    assert pc is not None

    # Moving closer from near directly engages a near opponent in one step.
    moves = legal_moves_for_combatant(enc, pc, state)
    closer = next(m for m in moves if m.kind == "move_closer")
    ev_close = resolve_combat_move(enc, pc, closer, state, rng=random.Random(1))
    assert pc.range_band == "engaged"
    assert enemy.range_band == "engaged"
    assert "engages" in ev_close.summary

    # Falling back from engaged melee provokes an Opportunity Attack.
    engaged_moves = legal_moves_for_combatant(enc, pc, state)
    back = next(m for m in engaged_moves if m.kind == "move_back")
    assert "Opportunity Attack" in back.label
    ev_back = resolve_combat_move(enc, pc, back, state, rng=random.Random(2))
    assert ev_back.receipt
    assert "opportunity_attack" in ev_back.log_record

    # Costly defeat caps exhaustion at 5 so the protagonist never dies from the defeat penalty.
    assert state.protagonist is not None
    state.protagonist.exhaustion = 5
    state.protagonist.dead = True
    state.protagonist.current_hp = 0
    apply_costly_defeat(state)
    assert state.protagonist.dead is False
    assert state.protagonist.current_hp == 1
    assert state.protagonist.exhaustion == 5


def test_stunt_pauses_before_enemy_turn_and_stable_player_skips_menu():
    state = _make_party_state()
    enc = start_combat(state, "bandit", SAMPLE_CATALOG, rng=random.Random(6))
    pc = enc.protagonist_combatant()
    assert pc is not None
    enc.turn_index = enc.order.index(pc)

    # Free-form stunt returns awaiting_stunt=True without advancing turn_index.
    stunt_outcome = run_combat_turn(
        enc,
        state,
        input_fn=lambda _p: "I kick the brazier into the bandit's path.",
        print_fn=lambda _m: None,
        rng=random.Random(7),
    )
    assert stunt_outcome.awaiting_stunt is True
    assert enc.current_combatant() is pc

    # Finishing the stunt advances turn_index and resolves non-player turns.
    follow_up = finish_combat_turn_after_stunt(
        enc,
        state,
        print_fn=lambda _m: None,
        rng=random.Random(8),
    )
    assert len(follow_up.events) >= 1

    # Stable 0-HP player never gets prompted with an empty action menu.
    assert state.protagonist is not None
    state.protagonist.current_hp = 0
    state.protagonist.stable = True
    enc.turn_index = enc.order.index(pc)
    prompted = False

    def _fail_input(_p: str) -> str:
        nonlocal prompted
        prompted = True
        return "quit"

    stable_outcome = run_combat_turn(
        enc,
        state,
        input_fn=_fail_input,
        print_fn=lambda _m: None,
        rng=random.Random(9),
    )
    assert prompted is False
    assert stable_outcome.quit_requested is False
