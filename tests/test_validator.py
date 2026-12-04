"""Tests for rule-based output auditing, name aliases, and tag extraction."""

from ttrpg_crew.game.validator import (
    audit_companion,
    audit_gm,
    extract_combat_spec,
    extract_roll_tag,
    extract_scene_tags,
    strip_speaker_label,
)


def _rules(violations) -> list[str]:
    return [v.rule for v in violations]


def test_audit_gm_catches_companion_voicing_by_full_or_first_name():
    companions = ("Alice Mercer", "Bob Vance")

    assert "gm_speaks_for_companion" in _rules(
        audit_gm("Alice Mercer mutters under her breath. What do you do?", companions=companions)
    )
    assert "gm_speaks_for_companion" in _rules(
        audit_gm("Alice mutters under her breath. What do you do?", companions=companions)
    )
    assert "gm_speaks_for_companion" in _rules(
        audit_gm("Bob's eyes dart to the exit. What do you do?", companions=companions)
    )
    assert "gm_speaks_for_companion" in _rules(
        audit_gm("alice: 'Keep moving.' What do you do?", companions=companions)
    )
    assert "gm_speaks_for_companion" not in _rules(
        audit_gm("Alice stands by the door while the rain falls. What do you do?", companions=companions)
    )


def test_audit_gm_missing_prompt_ignores_trailing_scene_tag():
    text = "The dockmaster holds out a brass key. What do you do? [LOCATION: North Wharf]"
    assert "missing_prompt" not in _rules(audit_gm(text))


def test_audit_companion_catches_third_person_self_narration_by_first_name():
    assert "companion_narrator" in _rules(
        audit_companion("Alice steps forward and checks the bolt.", character_name="Alice Mercer")
    )
    assert "companion_narrator" in _rules(
        audit_companion("alice's hand tightens on the hilt.", character_name="Alice Mercer")
    )
    assert "companion_narrator" in _rules(
        audit_companion("Alice Mercer steps forward.", character_name="Alice Mercer")
    )
    # Self-introductions in dialogue are allowed.
    assert "companion_narrator" not in _rules(
        audit_companion('"I\'m Alice Mercer. Keep your voice down."', character_name="Alice Mercer")
    )
    assert "companion_narrator" not in _rules(
        audit_companion('"Call me Alice."', character_name="Alice Mercer")
    )


def test_audit_companion_catches_player_narration_by_full_or_first_name():
    assert "speaks_for_player" in _rules(
        audit_companion("Clara grabs the lantern.", protagonist_name="Clara Stone")
    )
    assert "speaks_for_player" in _rules(
        audit_companion("Clara Stone decides to stay.", protagonist_name="Clara Stone")
    )


def test_audit_companion_flags_dnd_mechanics_only():
    assert "mechanics_leak" in _rules(audit_companion("I roll 1d20 against DC 15."))
    assert "mechanics_leak" in _rules(audit_companion("My AC 14 won't hold and I'm out of spell slots."))
    assert "mechanics_leak" in _rules(audit_companion("I have 4 HP left."))
    assert "mechanics_leak" not in _rules(audit_companion("I hope we don't spend our luck here."))
    assert "mechanics_leak" not in _rules(audit_companion("Don't mark my words, I fear the worst."))


def test_strip_speaker_label_handles_full_first_and_chained_labels():
    assert strip_speaker_label("GM: The door opens.", "GM") == "The door opens."
    assert strip_speaker_label("gm: The door opens.", "GM") == "The door opens."
    assert strip_speaker_label("Alice: 'Watch out.'", "Alice Mercer") == "'Watch out.'"
    assert strip_speaker_label("Alice Mercer: 'Watch out.'", "Alice Mercer") == "'Watch out.'"
    assert strip_speaker_label("GM: Alice: 'Watch out.'", "GM", "Alice Mercer") == "'Watch out.'"


def test_extract_scene_tags_strips_tags_and_tracks_location_and_combat():
    cleaned, loc, combat = extract_scene_tags(
        "[LOCATION: Old Cistern] Guards block the arch. [COMBAT: watchman] What do you do?"
    )
    assert cleaned == "Guards block the arch. What do you do?"
    assert loc == "Old Cistern"
    assert combat == "start"

    cleaned_end, loc_end, combat_end = extract_scene_tags(
        "The last guard drops his pike and flees. [COMBAT_END] What do you do?"
    )
    assert cleaned_end == "The last guard drops his pike and flees. What do you do?"
    assert loc_end is None
    assert combat_end == "end"

    _, _, combat_order = extract_scene_tags("[COMBAT: guard] Quick scuffle. [COMBAT_END]")
    assert combat_order == "end"
    assert extract_combat_spec("[COMBAT: bandit x2] Steel flashes.") == "bandit x2"
    assert extract_combat_spec("[COMBAT: guard] Quick scuffle. [COMBAT_END]") is None


def test_extract_roll_tag_strips_and_parses():
    cleaned, req = extract_roll_tag(
        "The lantern beam sweeps the arch. [ROLL: skill=Stealth dc=14]"
    )
    assert cleaned == "The lantern beam sweeps the arch."
    assert req is not None
    assert req.kind == "skill"
    assert req.target == "stealth"
    assert req.dc == 14

    cleaned_bad, req_bad = extract_roll_tag("Rain falls. [ROLL: invalid stuff]")
    assert cleaned_bad == "Rain falls."
    assert req_bad is None


def test_audit_gm_flags_fabricated_rolls_and_allows_roll_tags():
    assert "gm_fabricated_roll" in _rules(
        audit_gm("You roll a 17 and slip past the guard. What do you do?")
    )
    assert "gm_fabricated_roll" in _rules(
        audit_gm("The blow lands: 14 + 3 = 17, you take 6 damage. What do you do?")
    )
    assert "gm_fabricated_roll" in _rules(
        audit_gm("Roll 1d20+4 to keep your footing. What do you do?")
    )
    assert "gm_fabricated_roll" in _rules(
        audit_gm("A natural 20 splits the lock wide open. What do you do?")
    )

    # Valid [ROLL: ...] tags are stripped before auditing and satisfy the turn handoff.
    tagged = "The watchman's lantern sweeps the alley. [ROLL: skill=Stealth dc=14]"
    rules = _rules(audit_gm(tagged))
    assert "gm_fabricated_roll" not in rules
    assert "missing_prompt" not in rules


def test_audit_gm_flags_companion_voicing_across_appositive_clause():
    voiced = (
        "Alice Mercer, the quiet locksmith who knows every alley by the wharf, "
        'whispers, "Keep clear of the gate." What do you do?'
    )
    assert "gm_speaks_for_companion" in _rules(
        audit_gm(voiced, companions=("Alice Mercer",))
    )

    allowed = (
        "The clerk glances at Alice Mercer, his old neighbour, and sighs heavily. "
        "Alice Mercer stands by the door. What do you do?"
    )
    assert "gm_speaks_for_companion" not in _rules(
        audit_gm(allowed, companions=("Alice Mercer",))
    )
