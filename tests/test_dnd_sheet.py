"""Tests for D&D 5e (SRD 5.2.1) character sheets and class defaults."""

import json

import pytest

from ttrpg_crew.game.dnd_sheet import (
    ABILITIES,
    CLASS_DEFAULTS,
    SKILLS,
    AttackProfile,
    CharacterSheet,
    ability_modifier,
    build_character_sheet,
    normalize_ability,
    normalize_skill,
    proficiency_bonus,
)


def test_normalize_ability_and_skill():
    assert normalize_ability("Strength") == "str"
    assert normalize_ability("DEX") == "dex"
    assert normalize_skill("Sleight of Hand") == "sleight_of_hand"
    assert normalize_skill("animal-handling") == "animal_handling"
    assert len(SKILLS) == 18

    with pytest.raises(ValueError):
        normalize_ability("luck")
    with pytest.raises(ValueError):
        normalize_skill("alchemy")


def test_ability_modifier_and_proficiency_bonus():
    assert ability_modifier(8) == -1
    assert ability_modifier(9) == -1
    assert ability_modifier(10) == 0
    assert ability_modifier(11) == 0
    assert ability_modifier(15) == 2
    assert ability_modifier(20) == 5

    assert proficiency_bonus(1) == 2
    assert proficiency_bonus(4) == 2
    assert proficiency_bonus(5) == 3
    assert proficiency_bonus(9) == 4
    assert proficiency_bonus(13) == 5
    assert proficiency_bonus(17) == 6


def test_all_twelve_srd_class_defaults_build_valid_sheets():
    expected_classes = {
        "barbarian",
        "bard",
        "cleric",
        "druid",
        "fighter",
        "monk",
        "paladin",
        "ranger",
        "rogue",
        "sorcerer",
        "warlock",
        "wizard",
    }
    assert set(CLASS_DEFAULTS) == expected_classes

    for cls_name in expected_classes:
        sheet = build_character_sheet({"name": "Test Hero", "class_name": cls_name})
        assert set(sheet.ability_scores) == set(ABILITIES)
        assert sheet.max_hp >= 1
        assert sheet.ac >= 10
        assert sheet.hit_die in (6, 8, 10, 12)
        assert len(sheet.save_proficiencies) == 2
        assert len(sheet.attacks) >= 1

    # SRD 5.2.1 level-1 spellcasting slots for half-casters and Warlock Pact Magic.
    assert build_character_sheet({"class_name": "Paladin"}).spell_slots == {1: 2}
    assert build_character_sheet({"class_name": "Ranger"}).spell_slots == {1: 2}
    warlock = build_character_sheet({"class_name": "Warlock"})
    assert warlock.spell_slots == {1: 1}
    assert warlock.pact_magic is True


def test_generic_fallback_when_class_is_missing_or_unknown():
    sheet = build_character_sheet({"name": "Courier"})
    assert sheet.name == "Courier"
    assert sheet.max_hp >= 1
    assert len(sheet.attacks) >= 1


def test_sheet_overrides_and_modifier_calculations():
    sheet = build_character_sheet(
        {
            "name": "Alice Mercer",
            "class_name": "Rogue",
            "sheet": {
                "level": 5,
                "ability_scores": {"dex": 18, "wis": 12},
                "ac": 16,
                "skill_proficiencies": ["perception", "stealth"],
                "skill_expertise": ["stealth"],
            },
        }
    )
    assert sheet.proficiency_bonus == 3
    assert sheet.initiative_bonus == 4
    assert sheet.skill_modifier("perception") == 4  # +1 wis + 3 prof
    assert sheet.skill_modifier("stealth") == 10  # +4 dex + 6 expertise
    assert sheet.skill_modifier("arcana") == 2  # +2 int (untrained)
    assert sheet.passive_perception == 14
    assert sheet.save_modifier("dex") == 7
    assert sheet.save_modifier("str") == -1

    shortsword = sheet.attacks[0]
    assert sheet.attack_bonus(shortsword) == 7
    assert sheet.damage_bonus(shortsword) == 4

    cantrip = AttackProfile("Fire Bolt", "int", "1d10", "fire", "far", add_ability_to_damage=False)
    assert sheet.attack_bonus(cantrip) == 5
    assert sheet.damage_bonus(cantrip) == 0


def test_sheet_json_round_trip():
    sheet = build_character_sheet({"name": "Bob Vance", "class_name": "Wizard"})
    encoded = json.dumps(sheet.to_dict())
    restored = CharacterSheet.from_dict(json.loads(encoded))
    assert restored == sheet
