"""Tests for the deterministic D&D 5e (SRD 5.2.1) resolver and rest mechanics."""

import json
import random

import pytest

from ttrpg_crew.game.dnd_resolver import (
    MarginBand,
    classify_margin,
    parse_dice,
    reroll_attack_with_inspiration,
    reroll_check_with_inspiration,
    resolve_ability_check,
    resolve_attack,
    resolve_check,
    resolve_death_save,
    resolve_initiative,
    resolve_long_rest,
    resolve_saving_throw,
    resolve_sheet_attack,
    resolve_short_rest,
    resolve_skill_check,
    roll_d20,
)
from ttrpg_crew.game.dnd_sheet import build_character_sheet


class _FixedRng(random.Random):
    def __init__(self, values: list[int]):
        super().__init__(0)
        self._values = iter(values)

    def randint(self, a: int, b: int) -> int:
        return next(self._values)


def test_parse_dice_valid_and_invalid():
    assert parse_dice("1d8") == (1, 8, 0)
    assert parse_dice("2D6 + 3") == (2, 6, 3)
    assert parse_dice("1d4 - 1") == (1, 4, -1)

    for bad in ("", "d20", "0d6", "1d0", "101d6", "abc"):
        with pytest.raises(ValueError):
            parse_dice(bad)


def test_roll_d20_advantage_disadvantage_and_cancellation():
    die, dice = roll_d20(advantage=True, rng=_FixedRng([4, 17]))
    assert die == 17 and dice == (4, 17)

    die, dice = roll_d20(disadvantage=True, rng=_FixedRng([4, 17]))
    assert die == 4 and dice == (4, 17)

    die, dice = roll_d20(advantage=True, disadvantage=True, rng=_FixedRng([11]))
    assert die == 11 and dice == (11,)


def test_margin_bands():
    assert classify_margin(20, 15) is MarginBand.DECISIVE_SUCCESS
    assert classify_margin(19, 15) is MarginBand.SUCCESS
    assert classify_margin(15, 15) is MarginBand.SUCCESS
    assert classify_margin(14, 15) is MarginBand.CLOSE_FAILURE
    assert classify_margin(12, 15) is MarginBand.CLOSE_FAILURE
    assert classify_margin(11, 15) is MarginBand.FAILURE
    assert classify_margin(10, 15) is MarginBand.HARD_FAILURE


def test_checks_follow_srd_raw_no_auto_crit_and_apply_exhaustion():
    sheet = build_character_sheet({"name": "Alice Mercer", "class_name": "Rogue"})

    nat20 = resolve_skill_check(sheet, "perception", dc=30, rng=_FixedRng([20]))
    assert nat20.die == 20
    assert nat20.success is False
    assert nat20.margin_band is MarginBand.HARD_FAILURE

    nat1 = resolve_skill_check(sheet, "stealth", dc=5, rng=_FixedRng([1]))
    assert nat1.die == 1
    assert nat1.total == 1 + sheet.skill_modifier("stealth")
    assert nat1.success is True

    exh = resolve_saving_throw(sheet, "dex", dc=15, exhaustion=2, rng=_FixedRng([14]))
    assert exh.exhaustion_penalty == -4
    assert exh.total == 14 + sheet.save_modifier("dex") - 4
    assert "exhaustion" in exh.format_receipt()
    assert json.loads(json.dumps(exh.to_dict()))["total"] == exh.total

    raw_check = resolve_ability_check(sheet, "str", dc=10, rng=_FixedRng([11]))
    assert raw_check.kind == "ability_check"
    assert raw_check.total == 11 + sheet.ability_mod("str")


def test_heroic_inspiration_rerolls_and_uses_new_roll():
    first = resolve_check(modifier=3, dc=15, label="Perception", rng=_FixedRng([5]))
    assert first.success is False

    rerolled = reroll_check_with_inspiration(first, rng=_FixedRng([14]))
    assert rerolled.die == 14
    assert rerolled.success is True
    assert rerolled.rerolled_from == 5
    assert "rerolled from 5" in rerolled.format_receipt()

    worse = reroll_check_with_inspiration(rerolled, rng=_FixedRng([2]))
    assert worse.die == 2
    assert worse.success is False


def test_attack_crits_fumbles_cantrips_and_inspiration():
    crit = resolve_attack(
        attack_bonus=0,
        target_ac=99,
        damage_dice="1d8",
        damage_bonus=3,
        attack_name="Longsword",
        damage_type="slashing",
        rng=_FixedRng([20, 6, 5]),
    )
    assert crit.hit is True
    assert crit.critical is True
    assert crit.damage_rolls == (6, 5)
    assert crit.damage_total == 14
    assert "CRITICAL HIT" in crit.format_receipt()

    fumble = resolve_attack(
        attack_bonus=15,
        target_ac=1,
        damage_dice="1d8",
        damage_bonus=5,
        rng=_FixedRng([1]),
    )
    assert fumble.hit is False
    assert fumble.fumble is True
    assert fumble.damage_total == 0

    wizard = build_character_sheet({"name": "Bob Vance", "class_name": "Wizard"})
    fire_bolt = next(a for a in wizard.attacks if a.name == "Fire Bolt")
    hit = resolve_sheet_attack(wizard, fire_bolt, target_ac=12, rng=_FixedRng([12, 7]))
    assert hit.hit is True
    assert hit.damage_bonus == 0
    assert hit.damage_total == 7

    rerolled = reroll_attack_with_inspiration(fumble, rng=_FixedRng([12, 4]))
    assert rerolled.hit is True
    assert rerolled.rerolled_from == 1
    assert rerolled.damage_total == 9


def test_initiative_applies_dex_and_exhaustion():
    init = resolve_initiative("ally_a", dex_modifier=3, exhaustion=1, rng=_FixedRng([12]))
    assert init.total == 13


def test_death_saving_throws():
    nat20 = resolve_death_save(0, 2, rng=_FixedRng([20]))
    assert nat20.regained_hp == 1
    assert nat20.total_failures == 0

    nat1 = resolve_death_save(1, 1, rng=_FixedRng([1]))
    assert nat1.failures_delta == 2
    assert nat1.total_failures == 3
    assert nat1.dead is True

    stabilize = resolve_death_save(2, 1, rng=_FixedRng([10]))
    assert stabilize.total_successes == 3
    assert stabilize.stabilized is True
    assert stabilize.dead is False

    exh_fail = resolve_death_save(0, 0, exhaustion=1, rng=_FixedRng([10]))
    assert exh_fail.total == 8
    assert exh_fail.failures_delta == 1


def test_short_and_long_rests_follow_srd_521():
    fragile = build_character_sheet(
        {
            "name": "Warlock",
            "class_name": "Warlock",
            "sheet": {"level": 3, "ability_scores": {"con": 6}, "max_hp": 15},
        }
    )
    sr = resolve_short_rest(
        fragile,
        current_hp=5,
        hit_dice_remaining=3,
        dice_to_spend=2,
        used_spell_slots={1: 1},
        rng=_FixedRng([1, 2]),
    )
    assert sr.dice_spent == 2
    assert sr.hp_restored == 2
    assert sr.slots_restored == {1: 1}

    blocked = resolve_short_rest(fragile, current_hp=0, hit_dice_remaining=3, dice_to_spend=1)
    assert blocked.dice_spent == 0 and blocked.hp_restored == 0

    wizard = build_character_sheet(
        {"name": "Wizard", "class_name": "Wizard", "sheet": {"level": 3, "max_hp": 18}}
    )
    wiz_sr = resolve_short_rest(
        wizard,
        current_hp=17,
        hit_dice_remaining=3,
        dice_to_spend=3,
        used_spell_slots={1: 2},
        rng=_FixedRng([4]),
    )
    assert wiz_sr.dice_spent == 1
    assert wiz_sr.hp_restored == 1
    assert wiz_sr.slots_restored == {}

    lr = resolve_long_rest(
        wizard,
        current_hp=4,
        hit_dice_remaining=0,
        used_spell_slots={1: 2},
        exhaustion=2,
    )
    assert lr.hp_restored == 14
    assert lr.hit_dice_restored == 3
    assert lr.slots_restored == {1: 2}
    assert lr.exhaustion_removed == 1
