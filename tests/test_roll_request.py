"""Tests for [ROLL: ...] tag parsing, sheet resolution, and GM formatting."""

from ttrpg_crew.game.dnd_sheet import build_character_sheet
from ttrpg_crew.game.roll_request import (
    RollRequest,
    format_roll_resolution_for_gm,
    parse_roll_tag,
    resolve_roll_request,
)
from ttrpg_crew.game.state import CharacterState


def test_parse_roll_tag_structured_syntax():
    req = parse_roll_tag('skill=Sleight of Hand dc=15 adv=true stakes="spotted by the clerk"')
    assert req == RollRequest(
        kind="skill",
        target="sleight_of_hand",
        dc=15,
        advantage=True,
        disadvantage=False,
        stakes="spotted by the clerk",
    )
    assert req.label == "Sleight Of Hand check"
    assert "DC 15" in req.format_prompt()
    assert "Advantage" in req.format_prompt()

    save_req = parse_roll_tag("save=DEX dc=13 dis=true")
    assert save_req == RollRequest(
        kind="save",
        target="dex",
        dc=13,
        advantage=False,
        disadvantage=True,
    )

    ability_req = parse_roll_tag("ability=STR dc=12")
    assert ability_req == RollRequest(kind="ability", target="str", dc=12)


def test_parse_roll_tag_shorthand_and_invalid():
    assert parse_roll_tag("Stealth DC 14") == RollRequest(
        kind="skill", target="stealth", dc=14
    )
    assert parse_roll_tag("Wisdom saving throw DC 16 (disadvantage)") == RollRequest(
        kind="save", target="wis", dc=16, disadvantage=True
    )
    assert parse_roll_tag("Athletics check DC 12 (advantage)") == RollRequest(
        kind="skill", target="athletics", dc=12, advantage=True
    )
    assert parse_roll_tag("CON save DC 13") == RollRequest(
        kind="save", target="con", dc=13
    )
    assert parse_roll_tag("Persuasion dc=14") == RollRequest(
        kind="skill", target="persuasion", dc=14
    )
    assert parse_roll_tag('DEX save dc=13 adv=true stakes="avoid debris"') == RollRequest(
        kind="save", target="dex", dc=13, advantage=True, stakes="avoid debris"
    )
    assert parse_roll_tag("Wisdom (Perception) DC 15") == RollRequest(
        kind="skill", target="perception", dc=15
    )
    assert parse_roll_tag("skill=Dexterity (Stealth) dc=14") == RollRequest(
        kind="skill", target="stealth", dc=14
    )
    assert parse_roll_tag("") is None
    assert parse_roll_tag("skill=nonexistent dc=12") is None
    assert parse_roll_tag("nonsense words") is None


def test_resolve_roll_request_applies_sheet_exhaustion_and_formatting():
    sheet = build_character_sheet(
        {
            "name": "Courier",
            "class_name": "Rogue",
            "sheet": {
                "level": 1,
                "ability_scores": {"dex": 16},
                "skill_proficiencies": ["stealth"],
                "skill_expertise": ["stealth"],
            },
        }
    )
    state = CharacterState(id="pc", name="Courier", sheet=sheet, exhaustion=1)
    req = RollRequest(kind="skill", target="stealth", dc=15, stakes="alert the watch")
    res = resolve_roll_request(req, sheet, state=state, advantage=True, seed=7)

    # DEX +3, expertise +4 -> +7 modifier; exhaustion 1 -> -2 penalty.
    assert res.modifier == 7
    assert res.exhaustion_penalty == -2
    assert res.advantage is True
    assert len(res.dice) == 2
    assert res.total == res.die + 5

    gm_text = format_roll_resolution_for_gm(req, res, helped_by="Ally")
    assert res.format_receipt() in gm_text
    assert res.margin_band.value in gm_text
    assert "alert the watch" in gm_text
    assert "Ally" in gm_text
