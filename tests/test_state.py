"""Tests for game and character state objects, 5e mutators, and serialization."""

import json

from ttrpg_crew.game.dnd_resolver import (
    resolve_long_rest,
    resolve_short_rest,
)
from ttrpg_crew.game.dnd_sheet import build_character_sheet
from ttrpg_crew.game.state import CharacterState, GameState


def _state() -> GameState:
    return GameState(campaign_premise="", location="Harbor", scene_type="narrative")


def test_character_state_damage_healing_and_death_saves():
    sheet = build_character_sheet(
        {"name": "Alice Mercer", "class_name": "Fighter", "sheet": {"max_hp": 12}}
    )
    c = CharacterState(id="ally_a", name="Alice Mercer", sheet=sheet)
    assert c.current_hp == 12
    assert c.hit_dice_remaining == 1

    c.temp_hp = 4
    lost = c.apply_damage(6)
    assert c.temp_hp == 0
    assert lost == 2
    assert c.current_hp == 10

    c.apply_damage(20)
    assert c.current_hp == 0
    assert c.dead is False

    # Temp HP absorbs damage at 0 HP before causing a death save failure.
    c.temp_hp = 4
    c.apply_damage(3)
    assert c.temp_hp == 1
    assert c.death_save_failures == 0

    # Damage at 0 HP adds death save failures (2 on a crit).
    c.apply_damage(5)
    assert c.temp_hp == 0
    assert c.death_save_failures == 1
    c.apply_healing(3)
    assert c.current_hp == 3
    assert c.death_save_failures == 0

    c.apply_damage(10)
    c.apply_damage(5, critical=True)
    assert c.death_save_failures == 2
    c.apply_damage(1)
    assert c.dead is True
    assert c.apply_healing(10) == 0  # healing does not revive dead characters


def test_character_state_spell_slots_conditions_exhaustion_and_rests():
    sheet = build_character_sheet(
        {"name": "Bob Vance", "class_name": "Wizard", "sheet": {"level": 2, "max_hp": 14}}
    )
    c = CharacterState(id="ally_b", name="Bob Vance", sheet=sheet)
    assert c.available_spell_slots() == {1: 2}
    assert c.spend_spell_slot(1) is True
    assert c.spend_spell_slot(1) is True
    assert c.spend_spell_slot(1) is False
    assert c.available_spell_slots() == {1: 0}

    c.add_condition("Poisoned")
    c.add_condition("poisoned")
    assert c.conditions == ["Poisoned"]
    c.remove_condition("POISONED")
    assert c.conditions == []

    c.apply_damage(8)
    c.gain_exhaustion(2)
    sr = resolve_short_rest(
        sheet,
        current_hp=c.current_hp,
        hit_dice_remaining=c.hit_dice_remaining,
        dice_to_spend=1,
        used_spell_slots=c.used_spell_slots,
        seed=4,
    )
    c.apply_short_rest(sr)
    assert c.hit_dice_remaining == 1

    lr = resolve_long_rest(
        sheet,
        current_hp=c.current_hp,
        hit_dice_remaining=c.hit_dice_remaining,
        used_spell_slots=c.used_spell_slots,
        exhaustion=c.exhaustion,
    )
    c.apply_long_rest(lr)
    assert c.current_hp == 14
    assert c.hit_dice_remaining == 2
    assert c.available_spell_slots() == {1: 2}
    assert c.exhaustion == 1

    c.gain_exhaustion(5)
    assert c.exhaustion == 6
    assert c.dead is True


def test_apply_death_save_stabilizes_or_revives_on_nat_20():
    from ttrpg_crew.game.dnd_resolver import DeathSaveResult

    sheet = build_character_sheet({"name": "Clara Stone", "class_name": "Rogue"})
    c = CharacterState(id="pc", name="Clara Stone", sheet=sheet, current_hp=0)
    c.apply_death_save(
        DeathSaveResult(
            die=12,
            exhaustion_penalty=0,
            total=12,
            successes_delta=1,
            failures_delta=0,
            regained_hp=0,
            total_successes=3,
            total_failures=1,
            stabilized=True,
            dead=False,
        )
    )
    assert c.stable is True
    assert c.death_save_successes == 3

    c.apply_death_save(
        DeathSaveResult(
            die=20,
            exhaustion_penalty=0,
            total=20,
            successes_delta=0,
            failures_delta=0,
            regained_hp=1,
            total_successes=0,
            total_failures=0,
            stabilized=False,
            dead=False,
        )
    )
    assert c.current_hp == 1
    assert c.stable is False
    assert c.death_save_successes == 0
    assert c.death_save_failures == 0


def test_game_state_clocks_and_json_round_trip():
    pc_sheet = build_character_sheet({"name": "Clara Stone", "class_name": "Rogue"})
    ally_sheet = build_character_sheet({"name": "Alice Mercer", "class_name": "Cleric"})
    g = _state()
    g.protagonist = CharacterState(id="pc", name="Clara Stone", sheet=pc_sheet, heroic_inspiration=True)
    g.characters["ally_a"] = CharacterState(id="ally_a", name="Alice Mercer", sheet=ally_sheet)
    g.known_facts.append("The gate is locked")
    g.clocks["The Fraying"] = {"filled": 4, "segments": 6}

    assert g.advance_clock("The Fraying", 1) is False
    assert g.advance_clock("The Fraying", 2) is True
    assert g.clocks["The Fraying"] == {"filled": 6, "segments": 6}
    assert g.advance_clock("Missing") is False

    raw = g.to_dict()
    raw["known_facts"].append("mutated")
    assert g.known_facts == ["The gate is locked"]

    restored = GameState.from_dict(json.loads(json.dumps(g.to_dict())))
    assert restored.protagonist is not None
    assert restored.protagonist.heroic_inspiration is True
    assert restored.protagonist.sheet == pc_sheet
    assert restored.characters["ally_a"].sheet == ally_sheet
    assert restored.clocks == {"The Fraying": {"filled": 6, "segments": 6}}
