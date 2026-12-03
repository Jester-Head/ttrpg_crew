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
    from ttrpg_crew.prompts.assembler import AssembledPrompt
    from ttrpg_crew.prompts.budget import PromptItemization

    call_iter = iter(calls)
    edit_iter = iter(edits)

    monkeypatch.setattr(session_log, "beat", lambda *args, **kwargs: None)
    monkeypatch.setattr(session_log, "diag", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        direct_companions,
        "companion_prompt",
        lambda **kwargs: (
            AssembledPrompt(
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
                itemization=PromptItemization(role_label="ally", total=20, available=1000, reserve=128),
            ),
            kwargs["merged_vars"]["character_name"],
        ),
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
        auto_retry=True,
    )
    monkeypatch.setattr(runner, "_edit_output", lambda *args, **kwargs: next(edit_iter))
    return runner


def _run_companions(runner, speakers: list[str]) -> Beat:
    return runner.run_beat(
        game_state_name="narrative",
        common_vars={
            "campaign_premise": "",
            "scene_context": "Dock",
            "recent_story": "",
            "player_input": "I check the crate.",
            "campaign_notes": "",
            "session_recap": "",
            "combat_state": "",
            "party_members": "Alice Mercer, Bob Vance",
            "protagonist_name": "Clara Stone",
        },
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
    from ttrpg_crew.services.llm_call import CompletionResult

    monkeypatch.setattr(session_log, "beat", lambda *args, **kwargs: None)
    monkeypatch.setattr(session_log, "diag", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        beat_runner,
        "load_task_sections_for_game_state",
        lambda *args, **kwargs: {"static_rules": "r", "task_body": "d", "expected_output": "e"},
    )
    monkeypatch.setattr(
        beat_runner,
        "run_completion",
        lambda *args, **kwargs: CompletionResult(
            text="Rain — cold — sharp — hits the latch. [ROLL: skill=Stealth dc=14] [COMBAT: bandit]",
            secs=0.1,
            prompt_tokens=20,
            completion_tokens=10,
        ),
    )

    runner = beat_runner.PromptBackedBeatRunner(
        gm_agent=_StubAgent(),
        companion_agents={},
        companion_prompt_vars=_prompt_vars(),
        auto_retry=True,
    )
    # Editor removes em-dashes but drops both mechanical tags -> must keep original.
    monkeypatch.setattr(
        runner, "_edit_output", lambda *args, **kwargs: "Rain hits the latch. What do you do?"
    )
    beat = runner.run_beat(
        game_state_name="narrative",
        common_vars={
            "campaign_premise": "",
            "scene_context": "Dock",
            "recent_story": "",
            "player_input": "I slip past.",
            "campaign_notes": "",
            "session_recap": "",
            "combat_state": "",
            "party_members": "Alice Mercer, Bob Vance",
            "protagonist_name": "Clara Stone",
        },
        selected_speakers=[],
        gm_intent="",
        gm_should_frame_first=True,
    )
    assert beat.roll_request is not None
    assert beat.roll_request.target == "stealth"
    assert beat.combat_tag == "start"
    assert beat.combat_adversary == "bandit"


def test_companion_prompt_places_said_so_far_and_directives_at_end_for_recency():
    assembled, name = direct_companions.companion_prompt(
        agent=_StubAgent(),
        merged_vars={
            "character_name": "Alice Mercer",
            "party_members": "Clara Stone, Bob Vance",
            "protagonist_name": "Clara Stone",
            "scene_context": "Dock",
            "recent_story": "Earlier on the quay, a bell tolled.",
            "examples": [],
            "beat_directives": 'THIS BEAT:\n- The player is asking YOU (Alice Mercer) a direct question: "Are the canals safe?"',
        },
        game_state_name="narrative",
        tier="medium",
        said_so_far=["GM: A lantern swings out of the fog.", 'Bob Vance: "Keep low."'],
    )
    assert name == "Alice Mercer"
    system = assembled.messages[0]["content"]
    user = assembled.messages[-1]["content"]
    assert "Companion" in system
    assert user.index("Earlier on the quay") < user.index("So far this beat:")
    assert user.index("Bob Vance") < user.index("THIS BEAT:")
    assert user.index("Are the canals safe?") < user.index("Respond now as Alice Mercer")


def test_run_completion_executes_native_tool_calls_and_falls_back(monkeypatch):
    from types import SimpleNamespace
    from ttrpg_crew.services import llm_call

    calls = 0

    def _fake_chat(llm, messages, **extra):
        nonlocal calls
        calls += 1
        if calls == 1:
            assert "tools" in extra
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(
                    name="search_world_knowledge",
                    arguments='{"query": "grappling"}',
                ),
            )
            msg = SimpleNamespace(content="", tool_calls=[tc])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=msg)],
                usage=SimpleNamespace(prompt_tokens=30, completion_tokens=8),
            )
        assert any(m.get("role") == "tool" and "Grappled" in m.get("content", "") for m in messages)
        msg = SimpleNamespace(content="The guard lunges for your collar. What do you do?", tool_calls=[])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg)],
            usage=SimpleNamespace(prompt_tokens=50, completion_tokens=12),
        )

    monkeypatch.setattr(llm_call, "chat_completion", _fake_chat)
    res = llm_call.run_completion(
        llm_call.LLMConfig(model="openai/test"),
        "sys",
        "usr",
        tools=[{"type": "function", "function": {"name": "search_world_knowledge"}}],
        tool_handlers={"search_world_knowledge": lambda query: f"SRD: Grappled ({query})"},
    )
    assert res.tool_calls == 1
    assert "guard lunges" in res.text
    assert res.prompt_tokens == 80
    assert res.completion_tokens == 20

    # Unsupported tool calling falls back cleanly to a plain call without tools.
    def _reject_tools(llm, messages, **extra):
        if "tools" in extra:
            raise RuntimeError("tools not supported")
        msg = SimpleNamespace(content="Plain reply.", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    monkeypatch.setattr(llm_call, "chat_completion", _reject_tools)
    fallback = llm_call.run_completion(
        llm_call.LLMConfig(model="openai/test"),
        "sys",
        "usr",
        tools=[{"type": "function", "function": {"name": "search_world_knowledge"}}],
        tool_handlers={"search_world_knowledge": lambda query: "ignored"},
    )
    assert fallback.text == "Plain reply."
    assert fallback.tool_calls == 0


def test_chat_completion_drops_unsupported_reasoning_effort(monkeypatch):
    import sys
    from types import SimpleNamespace
    from ttrpg_crew.services import llm_call

    seen_kwargs: list[dict] = []

    def _reject_reasoning(**kw):
        seen_kwargs.append(kw)
        if "reasoning_effort" in kw:
            raise RuntimeError("unsupported param: reasoning_effort")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="OK", tool_calls=[]))],
            usage=None,
        )

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=_reject_reasoning))
    resp = llm_call.chat_completion(
        llm_call.LLMConfig(model="openai/test", reasoning_effort="none"),
        [{"role": "user", "content": "hi"}],
    )
    assert resp.choices[0].message.content == "OK"
    assert len(seen_kwargs) == 2
    assert seen_kwargs[0]["reasoning_effort"] == "none"
    assert "reasoning_effort" not in seen_kwargs[1]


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


def test_chat_and_run_completion_do_not_retry_transient_errors(monkeypatch):
    import sys
    from types import SimpleNamespace
    import pytest
    from ttrpg_crew.services import llm_call

    chat_calls = 0

    def _timeout(**kw):
        nonlocal chat_calls
        chat_calls += 1
        raise TimeoutError("request timed out")

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(completion=_timeout))
    with pytest.raises(TimeoutError):
        llm_call.chat_completion(
            llm_call.LLMConfig(model="openai/test", reasoning_effort="none"),
            [{"role": "user", "content": "hi"}],
        )
    assert chat_calls == 1

    run_calls = 0

    def _conn_refused(llm, messages, **extra):
        nonlocal run_calls
        run_calls += 1
        raise ConnectionError("connection refused")

    monkeypatch.setattr(llm_call, "chat_completion", _conn_refused)
    with pytest.raises(ConnectionError):
        llm_call.run_completion(
            llm_call.LLMConfig(model="openai/test"),
            "sys",
            "usr",
            tools=[{"type": "function", "function": {"name": "search_world_knowledge"}}],
            tool_handlers={"search_world_knowledge": lambda query="": "ok"},
        )
    assert run_calls == 1


def test_run_completion_tool_ids_non_dict_args_cap_and_truncation(monkeypatch):
    from types import SimpleNamespace
    from ttrpg_crew.services import llm_call

    captured_messages: list[dict] = []
    call_n = 0

    def _fake_chat(llm, messages, **extra):
        nonlocal call_n
        call_n += 1
        if call_n == 1:
            tcs = [
                SimpleNamespace(id="", function=SimpleNamespace(name="big", arguments="[1, 2]")),
                SimpleNamespace(id="", function=SimpleNamespace(name="big", arguments="null")),
                SimpleNamespace(id="", function=SimpleNamespace(name="big", arguments="{}")),
                SimpleNamespace(id="", function=SimpleNamespace(name="big", arguments="{}")),
                SimpleNamespace(id="", function=SimpleNamespace(name="big", arguments="{}")),
            ]
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=tcs))],
                usage=None,
            )
        captured_messages.extend(messages)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done.", tool_calls=[]))],
            usage=None,
        )

    monkeypatch.setattr(llm_call, "chat_completion", _fake_chat)
    res = llm_call.run_completion(
        llm_call.LLMConfig(model="openai/test"),
        "sys",
        "usr",
        tools=[{"type": "function", "function": {"name": "big"}}],
        tool_handlers={"big": lambda: "x" * 5000},
    )
    assert res.text == "Done."
    assert res.tool_calls == llm_call.MAX_TOOL_CALLS_PER_ROUND

    assistant_msg = next(m for m in captured_messages if m.get("role") == "assistant")
    tool_msgs = [m for m in captured_messages if m.get("role") == "tool"]
    expected_ids = [tc["id"] for tc in assistant_msg["tool_calls"]]
    assert expected_ids == ["call_0", "call_1", "call_2"]
    assert [m["tool_call_id"] for m in tool_msgs] == expected_ids
    assert all(m["content"].endswith("... [truncated]") for m in tool_msgs)
    assert all(len(m["content"]) == llm_call.MAX_TOOL_OUTPUT_CHARS + len("... [truncated]") for m in tool_msgs)


def test_directives_falls_back_on_malformed_template(monkeypatch):
    from ttrpg_crew.prompts import directives

    monkeypatch.setattr(directives, "load_yaml_config", lambda path: {"respond_now": "Broken {name"})
    rendered = directives.directive("respond_now", name="Alice")
    assert "Alice" in rendered
    assert "Respond now as Alice" in rendered


def test_main_get_json_rejects_non_http_schemes(monkeypatch):
    import urllib.request
    from ttrpg_crew import main

    opened = False

    def _fail_open(*args, **kwargs):
        nonlocal opened
        opened = True
        raise AssertionError("urlopen must not be called for non-http schemes")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_open)
    assert main._get_json("file:///etc/passwd") is None
    assert main._get_json("ftp://example.com/models") is None
    assert main._get_json("http://") is None
    assert opened is False


def test_prompt_loader_raises_explicit_errors():
    import pytest
    from ttrpg_crew.prompts import prompt_loader

    with pytest.raises(FileNotFoundError):
        prompt_loader.load_agent_config("does_not_exist.yaml", {})

    with pytest.raises(ValueError):
        prompt_loader.load_task_config("gm_tasks.yaml", {}, task_key="no_such_key")
