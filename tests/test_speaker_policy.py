"""Tests for deterministic speaker selection and companion stance matching."""

from ttrpg_crew.game.speaker_policy import (
    calculate_soft_speaker_weights,
    detect_situations,
    select_speakers,
)
from ttrpg_crew.game.stance import assign_stance, detect_approach
from ttrpg_crew.game.state import CharacterState, GameState


def _profiles():
    return {
        "ally_a": {
            "name": "Alice Mercer",
            "selection": {
                "talkativeness": 0.5,
                "expertise": ["investigation"],
                "triggers": ["deal", "lock"],
                "approaches": {"scholarly": 2, "aggressive": -2},
            },
        },
        "ally_b": {
            "name": "Bob Vance",
            "selection": {
                "talkativeness": 0.5,
                "expertise": ["combat"],
                "triggers": ["guard"],
                "approaches": {"aggressive": 2, "diplomatic": -1},
            },
        },
    }


def _state():
    return GameState(
        campaign_premise="",
        location="Dock",
        scene_type="narrative",
        characters={
            "ally_a": CharacterState(id="ally_a", name="Alice Mercer"),
            "ally_b": CharacterState(id="ally_b", name="Bob Vance"),
        },
    )


def test_detect_situations_uses_word_boundaries():
    # Common substring traps must not trigger unrelated situations.
    assert detect_situations("They followed the lower road past the tower.") == set()
    assert detect_situations("I believe she began to write near the clock tower.") == set()
    assert detect_situations("Block the doorway.") == set()

    # Whole words and regular inflections still match.
    assert "negotiation" in detect_situations("He owed me two coins.")
    assert "social" in detect_situations("She lied to the nobles.")
    assert "combat" in detect_situations("Two guards blocked the stairs.")
    assert "supernatural" in detect_situations("Old rites linger by the veil.")
    assert "memory" in detect_situations("The vials are fraying at the seal.")


def test_select_speakers_opening_and_direct_address():
    profiles = _profiles()
    state = _state()

    opening = select_speakers(
        character_profiles=profiles,
        game_state=state,
        player_input="",
        recent_story="",
        available_speakers=["ally_a", "ally_b"],
        scene_type="opening",
    )
    assert opening.selected_speakers == []
    assert opening.gm_should_frame_first is True

    direct = select_speakers(
        character_profiles=profiles,
        game_state=state,
        player_input="Alice, is that lock jammed?",
        recent_story="",
        available_speakers=["ally_a", "ally_b"],
        scene_type="narrative",
    )
    assert direct.selected_speakers == ["ally_a"]
    assert direct.gm_should_frame_first is False

    banter = select_speakers(
        character_profiles=profiles,
        game_state=state,
        player_input="Quiet night, isn't it?",
        recent_story="",
        available_speakers=["ally_a", "ally_b"],
        scene_type="banter",
    )
    assert banter.gm_should_frame_first is False
    assert len(banter.selected_speakers) == 2


def test_select_speakers_triggers_use_word_boundaries():
    profiles = _profiles()
    state = _state()
    state.characters["ally_a"].recent_turns = 1
    state.characters["ally_b"].recent_turns = 0

    # "ideal" contains "deal" as a substring and must not boost ally_a above ally_b.
    sel_false = select_speakers(
        character_profiles=profiles,
        game_state=state,
        player_input="That seems ideal.",
        recent_story="",
        available_speakers=["ally_a", "ally_b"],
        scene_type="narrative",
    )
    assert sel_false.selected_speakers == ["ally_b"]

    sel_real = select_speakers(
        character_profiles=profiles,
        game_state=state,
        player_input="I check the deals in the ledger.",
        recent_story="",
        available_speakers=["ally_a", "ally_b"],
        scene_type="narrative",
    )
    assert sel_real.selected_speakers == ["ally_a"]


def test_calculate_soft_speaker_weights_handles_missing_character_state():
    state = _state()
    weights = calculate_soft_speaker_weights(state, "", ["ally_a", "missing_ally"])
    assert set(weights) == {"ally_a", "missing_ally"}
    assert weights["missing_ally"]["recent_turns"] == 0


def test_stance_detect_approach_uses_word_boundaries():
    assert detect_approach("I'm ready to leave.") is None
    assert detect_approach("I already told him.") is None
    assert detect_approach("A wave of dread passes.") is None
    assert detect_approach("They called it treason.") is None

    assert detect_approach("I start reading the ledger.") == "scholarly"
    assert detect_approach("I threaten the watchman.") == "aggressive"

    profile = _profiles()["ally_a"]
    agree = assign_stance(profile, "I examine the papers carefully.")
    assert agree is not None and agree.move == "agree" and agree.strength == 2
    disagree = assign_stance(profile, "I draw steel and strike.")
    assert disagree is not None and disagree.move == "disagree" and disagree.strength == 2
