"""Tests for game and character state objects."""

from ttrpg_crew.game.state import CharacterState, GameState


def _state() -> GameState:
    return GameState(campaign_premise="", location="Harbor", scene_type="narrative")


def test_character_state_to_dict_copies_lists():
    c = CharacterState(
        id="ally_a",
        name="Alice Mercer",
        recent_turns=1,
        total_turns=3,
        conditions=["poisoned"],
        unresolved_hooks=["owed a favor"],
    )
    d = c.to_dict()
    assert d == {
        "id": "ally_a",
        "name": "Alice Mercer",
        "recent_turns": 1,
        "total_turns": 3,
        "conditions": ["poisoned"],
        "unresolved_hooks": ["owed a favor"],
    }
    d["conditions"].append("prone")
    assert c.conditions == ["poisoned"]


def test_game_state_to_dict_serializes_and_copies():
    g = _state()
    g.known_facts.append("The gate is locked")
    g.active_npcs.append("Bram: watchman")
    g.characters["ally_a"] = CharacterState(id="ally_a", name="Alice Mercer")

    d = g.to_dict()
    assert d["location"] == "Harbor"
    assert d["scene_type"] == "narrative"
    assert d["known_facts"] == ["The gate is locked"]
    assert d["active_npcs"] == ["Bram: watchman"]
    assert d["characters"]["ally_a"]["name"] == "Alice Mercer"
    assert "fear" not in d
    assert "hope" not in d["characters"]["ally_a"]

    d["known_facts"].append("mutated")
    assert g.known_facts == ["The gate is locked"]
