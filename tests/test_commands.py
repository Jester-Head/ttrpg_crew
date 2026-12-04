"""Tests for player slash commands, roll-pause UX, and JSONL roll logging."""

import json
import random

from ttrpg_crew import session_log
from ttrpg_crew.game.commands import handle_slash_command, run_roll_pause
from ttrpg_crew.game.dnd_sheet import build_character_sheet
from ttrpg_crew.game.roll_request import RollRequest
from ttrpg_crew.game.state import CharacterState, GameState


def _make_state() -> GameState:
    pc_sheet = build_character_sheet(
        {
            "name": "Test Courier",
            "class_name": "Rogue",
            "sheet": {
                "level": 1,
                "ability_scores": {"str": 10, "dex": 16, "con": 12, "int": 14, "wis": 12, "cha": 10},
                "skill_proficiencies": ["stealth", "perception"],
                "skill_expertise": ["stealth"],
            },
        }
    )
    ally_sheet = build_character_sheet(
        {
            "name": "Alice Mercer",
            "class_name": "Warlock",
            "sheet": {"level": 1},
        }
    )
    pc = CharacterState(
        id="protagonist",
        name="Test Courier",
        sheet=pc_sheet,
        heroic_inspiration=True,
        dreg_stage=1,
    )
    ally = CharacterState(id="alice", name="Alice Mercer", sheet=ally_sheet)
    return GameState(
        campaign_premise="",
        location="Dock",
        scene_type="narrative",
        protagonist=pc,
        characters={"alice": ally},
        clocks={"The Clade Closes In": {"filled": 2, "segments": 4}},
    )


def test_slash_status_sheet_and_help():
    state = _make_state()
    assert handle_slash_command("I look around.", state) is None

    help_res = handle_slash_command("/help", state)
    assert help_res is not None
    assert "/roll" in help_res.text and "/rest" in help_res.text

    status_res = handle_slash_command("/status", state)
    assert status_res is not None
    assert "Test Courier" in status_res.text
    assert "Inspiration" in status_res.text
    assert "Slope: Faded" in status_res.text
    assert "The Clade Closes In [2/4]" in status_res.text

    banter_res = handle_slash_command("/banter", state)
    assert banter_res is not None
    assert state.scene_type == "banter"

    resume_res = handle_slash_command("/resume", state)
    assert resume_res is not None
    assert state.scene_type == "session_resume"

    pc_sheet_res = handle_slash_command("/sheet", state)
    assert pc_sheet_res is not None
    assert "Stealth +7**" in pc_sheet_res.text

    ally_sheet_res = handle_slash_command("/sheet alice", state)
    assert ally_sheet_res is not None
    assert "Alice Mercer" in ally_sheet_res.text
    assert "Pact Magic" in ally_sheet_res.text


def test_slash_roll_dice_skill_and_save():
    state = _make_state()

    dice_res = handle_slash_command("/roll 2d6+3", state, rng=random.Random(1))
    assert dice_res is not None
    assert "[Roll] 2d6+3:" in dice_res.text
    assert dice_res.log_records[0]["kind"] == "dice"

    skill_dc = handle_slash_command("/roll stealth dc 14 adv", state, rng=random.Random(2))
    assert skill_dc is not None
    assert "vs DC 14" in skill_dc.text
    assert skill_dc.log_records[0]["advantage"] is True

    open_save = handle_slash_command("/roll dex save", state, rng=random.Random(3))
    assert open_save is not None
    assert "DEX save:" in open_save.text
    assert "vs DC" not in open_save.text


def test_slash_rest_short_and_long_mutate_state():
    state = _make_state()
    pc = state.protagonist
    ally = state.characters["alice"]
    assert pc is not None and pc.sheet is not None
    assert ally.sheet is not None

    pc.apply_damage(5)
    pc.gain_exhaustion(1)
    ally.apply_damage(4)
    assert ally.spend_spell_slot(1) is True

    short_res = handle_slash_command("/rest short 1", state, rng=random.Random(5))
    assert short_res is not None
    assert "Short Rest:" in short_res.text
    assert ally.available_spell_slots()[1] == 1  # Warlock Pact Magic recovers on Short Rest.
    assert len(short_res.log_records) == 2

    pc.apply_damage(3)
    long_res = handle_slash_command("/rest long", state)
    assert long_res is not None
    assert pc.current_hp == pc.sheet.max_hp
    assert pc.hit_dice_remaining == pc.sheet.level
    assert pc.exhaustion == 0


def test_roll_pause_help_inspiration_and_slash_peek():
    state = _make_state()
    req = RollRequest(kind="skill", target="stealth", dc=15, stakes="guard hears you")

    # Peek at /status, pick Help from Alice (option 2), then spend Heroic Inspiration ('y').
    answers = iter(["/status", "2", "y"])
    printed: list[str] = []
    logged: list[dict] = []

    outcome = run_roll_pause(
        req,
        state,
        input_fn=lambda _prompt: next(answers),
        print_fn=printed.append,
        rng=random.Random(42),
        on_log=logged.append,
    )

    assert outcome.status == "resolved"
    assert outcome.helped_by == "Alice Mercer"
    assert outcome.used_inspiration is True
    assert outcome.result is not None
    assert outcome.result.advantage is True
    assert outcome.result.rerolled_from is not None
    assert state.protagonist is not None and state.protagonist.heroic_inspiration is False
    assert any("The Clade Closes In" in line for line in printed)
    assert len(logged) == 1
    assert logged[0]["source"] == "roll_pause"
    assert logged[0]["used_inspiration"] is True


def test_roll_pause_back_off_and_freeform_replacement():
    state = _make_state()
    req = RollRequest(kind="skill", target="stealth", dc=14)

    cancel = run_roll_pause(
        req,
        state,
        input_fn=lambda _prompt: "3",
        print_fn=lambda _msg: None,
    )
    assert cancel.status == "cancelled"
    assert cancel.replacement_input == ""

    replace = run_roll_pause(
        req,
        state,
        input_fn=lambda _prompt: "I knock on the front door instead.",
        print_fn=lambda _msg: None,
    )
    assert replace.status == "cancelled"
    assert replace.replacement_input == "I knock on the front door instead."


def test_rest_blocked_in_combat_roll_pause_and_skips_exhaustion_dead():
    from ttrpg_crew.game.combat import start_combat

    state = _make_state()
    pc = state.protagonist
    ally = state.characters["alice"]
    assert pc is not None and pc.sheet is not None

    pc.apply_damage(5)
    pc.gain_exhaustion(1)

    # Blocked during active combat.
    state.combat = start_combat(state, "bandit", {}, rng=random.Random(1))
    blocked = handle_slash_command("/rest long", state)
    assert blocked is not None and "combat" in blocked.text.lower()
    assert pc.current_hp == pc.sheet.max_hp - 5
    state.combat = None

    # Blocked during a pending roll pause.
    req = RollRequest(kind="skill", target="stealth", dc=14)
    answers = iter(["/rest long", "1", "n"])
    printed: list[str] = []
    outcome = run_roll_pause(
        req,
        state,
        input_fn=lambda _p: next(answers),
        print_fn=printed.append,
        rng=random.Random(7),
    )
    assert outcome.status == "resolved"
    assert any("cannot take a rest" in line.lower() for line in printed)
    assert pc.exhaustion == 1

    # Exhaustion-6 dead character cannot benefit from a rest.
    ally.gain_exhaustion(6)
    assert ally.dead is True and (ally.current_hp or 0) > 0
    rest_res = handle_slash_command("/rest long", state)
    assert rest_res is not None and "dead" in rest_res.text.lower()
    assert ally.dead is True and ally.exhaustion == 6


def test_roll_pause_help_excludes_downed_companions_and_saving_throws():
    state = _make_state()
    ally = state.characters["alice"]

    # Saving throws do not offer companion Help.
    save_req = RollRequest(kind="save", target="dex", dc=13)
    save_printed: list[str] = []
    save_cancel = run_roll_pause(
        save_req,
        state,
        input_fn=lambda _p: "2",
        print_fn=save_printed.append,
    )
    assert save_cancel.status == "cancelled"
    assert not any("Help" in line for line in save_printed)

    # Downed (0 HP, not dead) companion cannot Help on a skill check.
    ally.apply_damage(99)
    assert ally.current_hp == 0 and ally.dead is False
    skill_req = RollRequest(kind="skill", target="stealth", dc=14)
    skill_printed: list[str] = []
    skill_cancel = run_roll_pause(
        skill_req,
        state,
        input_fn=lambda _p: "2",
        print_fn=skill_printed.append,
    )
    assert skill_cancel.status == "cancelled"
    assert not any("Help" in line for line in skill_printed)


def test_session_log_resolution_writes_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(session_log, "_logs_dir", lambda: tmp_path)
    monkeypatch.setattr(session_log, "_rolls", None)
    monkeypatch.setattr(session_log, "_rolls_path", None)
    monkeypatch.setattr(session_log, "_stamp", "teststamp")
    monkeypatch.setattr(session_log, "_beat_n", 4)

    session_log.log_resolution({"source": "roll_pause", "total": 17, "dc": 14, "success": True})

    rolls_file = session_log.rolls_path()
    assert rolls_file == tmp_path / "session_teststamp_rolls.jsonl"
    if session_log._rolls is not None:
        session_log._rolls.close()
        monkeypatch.setattr(session_log, "_rolls", None)

    lines = rolls_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["beat"] == 4
    assert payload["total"] == 17
    assert payload["success"] is True
    assert "timestamp" in payload
