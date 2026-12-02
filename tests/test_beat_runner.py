"""Tests for beat runner re-audit, tag stripping, party rosters, and scene transitions."""

from ttrpg_crew import session_log
from ttrpg_crew.flow import TTRPGFlow
from ttrpg_crew.game.beat import Beat
from ttrpg_crew.game.state import CharacterState, GameState
from ttrpg_crew.services import beat_runner, direct_companions
from ttrpg_crew.services.character_registry import build_all_character_prompt_vars


class _StubAgent:
    role = "Companion"
    goal = "React in character."
    backstory = "An ally."


def _prompt_vars():
    return {
        "ally_a": {"character_name": "Alice Mercer"},
        "ally_b": {"character_name": "Bob Vance"},
    }


def _make_runner(monkeypatch, *, calls: list[str], edits: list[str]):
    call_iter = iter(calls)
    edit_iter = iter(edits)

    monkeypatch.setattr(session_log, "beat", lambda *args, **kwargs: None)
    monkeypatch.setattr(session_log, "diag", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        direct_companions,
        "companion_messages",
        lambda **kwargs: ("sys", "usr", kwargs["merged_vars"]["character_name"]),
    )
    monkeypatch.setattr(
        direct_companions,
        "companion_call",
        lambda *args, **kwargs: (next(call_iter), 0.1, 10, 5),
    )

    runner = beat_runner.PromptBackedBeatRunner(
        gm_agent=_StubAgent(),
        companion_agents={"ally_a": _StubAgent(), "ally_b": _StubAgent()},
        companion_prompt_vars=_prompt_vars(),
        direct_companions=True,
        auto_retry=True,
    )
    monkeypatch.setattr(runner, "_edit_output", lambda *args, **kwargs: next(edit_iter))
    return runner


def _run_companions(runner, speakers: list[str]) -> Beat:
    return runner.run_beat(
        game_state_name="narrative",
        campaign_premise="",
        scene_context="Dock",
        recent_story="",
        player_input="I check the crate.",
        campaign_notes="",
        session_recap="",
        combat_state="",
        party_members="Alice Mercer, Bob Vance",
        protagonist_name="Clara Stone",
        selected_speakers=speakers,
        gm_intent="",
        gm_should_frame_first=False,
    )


def test_reaudit_rejects_third_person_self_narration_in_edit(monkeypatch):
    bad = "Alice steps back from the crate."
    still_bad = "Alice leans against the wall."
    runner = _make_runner(monkeypatch, calls=[bad], edits=[still_bad])
    beat = _run_companions(runner, ["ally_a"])
    assert beat.segments[0].text == bad

    fixed = 'I step back. "Watch the lid."'
    runner_fixed = _make_runner(monkeypatch, calls=[bad], edits=[fixed])
    beat_fixed = _run_companions(runner_fixed, ["ally_a"])
    assert beat_fixed.segments[0].text == fixed


def test_reaudit_rejects_still_duplicate_companion_edit(monkeypatch):
    line = 'I check the lock. "Quiet now."'
    still_dup = 'I check the lock. "Quiet now!"'
    runner = _make_runner(monkeypatch, calls=[line, line], edits=[still_dup])
    beat = _run_companions(runner, ["ally_a", "ally_b"])
    assert beat.segments[1].text == line

    distinct = 'I watch the stairs. "We have company."'
    runner_fixed = _make_runner(monkeypatch, calls=[line, line], edits=[distinct])
    beat_fixed = _run_companions(runner_fixed, ["ally_a", "ally_b"])
    assert beat_fixed.segments[1].text == distinct


def test_reaudit_rejects_empty_editor_output(monkeypatch):
    bad = "Alice steps back from the crate."
    runner = _make_runner(monkeypatch, calls=[bad], edits=["   "])
    beat = _run_companions(runner, ["ally_a"])
    assert beat.segments[0].text == bad


def test_build_segment_strips_gm_tags_and_ignores_companion_tags():
    runner = beat_runner.PromptBackedBeatRunner(
        gm_agent=_StubAgent(),
        companion_agents={},
        companion_prompt_vars=_prompt_vars(),
    )
    beat = Beat()
    gm_seg = runner._build_segment(
        "GM",
        "GM: [LOCATION: Salt Arch] Steel flashes. [COMBAT: guard] What do you do?",
        beat,
    )
    assert gm_seg is not None
    assert gm_seg.text == "Steel flashes."
    assert beat.closing_prompt == "What do you do?"
    assert beat.location_tag == "Salt Arch"
    assert beat.combat_tag == "start"
    assert beat.combat_adversary == "guard"
    assert "[LOCATION:" not in str(beat)
    assert "[COMBAT:" not in str(beat)

    comp_seg = runner._build_segment("ally_a", "Alice: 'Behind you!'", beat)
    assert comp_seg is not None
    assert comp_seg.text == "'Behind you!'"


def test_build_segment_extracts_and_strips_roll_tag():
    runner = beat_runner.PromptBackedBeatRunner(
        gm_agent=_StubAgent(),
        companion_agents={},
        companion_prompt_vars=_prompt_vars(),
    )
    beat = Beat()
    gm_seg = runner._build_segment(
        "GM",
        "The iron latch screeches if you rush. [ROLL: skill=Sleight of Hand dc=15]",
        beat,
    )
    assert gm_seg is not None
    assert gm_seg.text == "The iron latch screeches if you rush."
    assert beat.roll_request is not None
    assert beat.roll_request.target == "sleight_of_hand"
    assert beat.roll_request.dc == 15
    assert "[ROLL:" not in str(beat)


def test_character_prompt_vars_exclude_self_from_party_members():
    profiles = {
        "ally_a": {"name": "Alice Mercer"},
        "ally_b": {"name": "Bob Vance"},
    }
    state = GameState(
        campaign_premise="",
        location="Dock",
        scene_type="narrative",
        characters={
            "ally_a": CharacterState(id="ally_a", name="Alice Mercer"),
            "ally_b": CharacterState(id="ally_b", name="Bob Vance"),
        },
    )
    common = {"protagonist_name": "Clara Stone", "party_members": "Alice Mercer, Bob Vance"}
    all_vars = build_all_character_prompt_vars(
        character_profiles=profiles, common_vars=common, game_state=state
    )
    assert all_vars["ally_a"]["party_members"] == "Clara Stone, Bob Vance"
    assert all_vars["ally_b"]["party_members"] == "Clara Stone, Alice Mercer"


def test_advance_scene_enters_and_exits_combat():
    flow = object.__new__(TTRPGFlow)
    flow.game_state = GameState(campaign_premise="", location="Dock", scene_type="opening")

    assert flow._advance_scene(Beat(location_tag=None, combat_tag=None)) is False
    assert flow.game_state.scene_type == "narrative"

    assert flow._advance_scene(Beat(location_tag="Cistern", combat_tag="start", combat_adversary="bandit")) is True
    assert flow.game_state.location == "Cistern"
    assert flow.game_state.scene_type == "combat"
    assert flow.game_state.combat is not None
    assert flow.game_state.combat.active is True

    assert flow._advance_scene(Beat(location_tag=None, combat_tag="end")) is False
    assert flow.game_state.scene_type == "narrative"
    assert flow.game_state.combat is None


def test_editor_cannot_drop_roll_or_combat_tags(monkeypatch):
    monkeypatch.setattr(session_log, "beat", lambda *args, **kwargs: None)
    monkeypatch.setattr(session_log, "diag", lambda *args, **kwargs: None)

    class _FakeCrew:
        usage_metrics = None

        def __init__(self, *, agents, tasks, process, verbose):
            self._tasks = tasks

        def kickoff(self):
            for t in self._tasks:
                t.callback(
                    "Rain — cold — sharp — hits the latch. [ROLL: skill=Stealth dc=14] [COMBAT: bandit]"
                )

    from types import SimpleNamespace

    monkeypatch.setattr(beat_runner, "Crew", _FakeCrew)
    monkeypatch.setattr(beat_runner, "Task", lambda **kw: SimpleNamespace(**kw))
    monkeypatch.setattr(
        beat_runner,
        "load_task_for_game_state",
        lambda *args, **kwargs: {"description": "d", "expected_output": "e"},
    )

    runner = beat_runner.PromptBackedBeatRunner(
        gm_agent=_StubAgent(),
        companion_agents={},
        companion_prompt_vars=_prompt_vars(),
        direct_companions=True,
        auto_retry=True,
    )
    # Editor removes em-dashes but drops both mechanical tags -> must keep original.
    monkeypatch.setattr(
        runner, "_edit_output", lambda *args, **kwargs: "Rain hits the latch. What do you do?"
    )
    beat = runner.run_beat(
        game_state_name="narrative",
        campaign_premise="",
        scene_context="Dock",
        recent_story="",
        player_input="I slip past.",
        campaign_notes="",
        session_recap="",
        combat_state="",
        party_members="Alice Mercer, Bob Vance",
        protagonist_name="Clara Stone",
        selected_speakers=[],
        gm_intent="",
        gm_should_frame_first=True,
    )
    assert beat.roll_request is not None
    assert beat.roll_request.target == "stealth"
    assert beat.combat_tag == "start"
    assert beat.combat_adversary == "bandit"


def test_grounding_lore_skips_srd_only_retrieval(monkeypatch):
    from ttrpg_crew import flow as flow_mod

    called = False

    def _boom(*args, **kwargs):
        nonlocal called
        called = True
        return "SRD chunk"

    monkeypatch.setattr(flow_mod, "config_section", lambda name: {"sources": ["rules/srd/*.md"]})
    monkeypatch.setattr(flow_mod, "search_knowledge", _boom)

    flow = object.__new__(TTRPGFlow)
    flow.tier = "medium"
    flow.knowledge_ready = True
    flow.game_state = GameState(campaign_premise="", location="Dock", scene_type="narrative")

    assert flow._grounding_lore(player_input="I check the alley.") == ""
    assert called is False
