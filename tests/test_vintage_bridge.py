"""Tests for the vintage prose bridge, guardrails, beat runner, and CLI wiring."""

from __future__ import annotations

from ttrpg_crew import main as cli_main
from ttrpg_crew import session_log
from ttrpg_crew.game.validator import Violation
from ttrpg_crew.prompts.assembler import AssembledPrompt
from ttrpg_crew.prompts.budget import PromptItemization
from ttrpg_crew.services import beat_runner, direct_companions, vintage_bridge
from ttrpg_crew.services.llm_call import CompletionResult, LLMConfig
from ttrpg_crew.services.vintage_bridge import (
    VintageBridge,
    VintageConfig,
    load_vintage_config,
)


def _fake_completion(monkeypatch, replies: list[str | Exception]) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    it = iter(replies)

    def _run(llm, system="", user="", **kwargs):
        calls.append((system, user))
        nxt = next(it)
        if isinstance(nxt, Exception):
            raise nxt
        return CompletionResult(
            text=nxt,
            secs=0.25,
            prompt_tokens=60,
            completion_tokens=30,
        )

    monkeypatch.setattr(vintage_bridge, "run_completion", _run)
    return calls


def test_render_gm_preserves_mechanical_tags_and_closing_prompt(monkeypatch):
    calls = _fake_completion(
        monkeypatch,
        [
            "GM: Fog settles along the quay beside the iron bollards, and the watchman "
            "raises his lantern against the drizzle. [LOCATION: Wrong Place] What do you do?"
        ],
    )
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))
    draft = (
        "[LOCATION: North Wharf]\n"
        "Fog rolls over the dock as a watchman lifts his lantern in the rain.\n"
        "[COMBAT: 2 dock thugs]\n"
        "[ROLL: skill=Perception dc=13]\n"
        "What do you do?"
    )

    res = bridge.render_gm(
        draft,
        protagonist_name="Clara Stone",
        companion_names=("Alice Mercer", "Bob Vance"),
    )

    assert res.applied is True
    assert len(calls) == 1
    _, user_prompt = calls[0]
    assert "[LOCATION:" not in user_prompt
    assert "[COMBAT:" not in user_prompt
    assert "[ROLL:" not in user_prompt
    assert "What do you do?" not in user_prompt

    assert "Fog settles along the quay" in res.text
    assert "[LOCATION: North Wharf]" in res.text
    assert "[LOCATION: Wrong Place]" not in res.text
    assert "[COMBAT: 2 dock thugs]" in res.text
    assert "[ROLL: skill=Perception dc=13]" in res.text
    assert res.text.count("What do you do?") == 1


def test_render_gm_bypasses_empty_body_without_llm_call(monkeypatch):
    calls = _fake_completion(monkeypatch, [])
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))

    res = bridge.render_gm("[LOCATION: Cellar] What do you do?", protagonist_name="Clara")

    assert res.applied is False
    assert res.fallback_reason == "empty_body"
    assert calls == []


def test_render_companion_bypasses_observes_without_llm_call(monkeypatch):
    calls = _fake_completion(monkeypatch, [])
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))

    res = bridge.render_companion(
        "[observes quietly]",
        label="ally_a",
        character_name="Alice Mercer",
        protagonist_name="Clara Stone",
    )

    assert res.applied is False
    assert res.fallback_reason == "observes"
    assert res.text == "[observes quietly]"
    assert calls == []


def test_render_companion_styles_observes_prefix_when_followed_by_speech(monkeypatch):
    calls = _fake_completion(
        monkeypatch,
        ['I lift my eyes over the ledger. "Keep your reckoning clear."'],
    )
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))

    res = bridge.render_companion(
        '[Observes] I look up over the ledger. "Keep your books clean."',
        label="ally_a",
        character_name="Alice Mercer",
        protagonist_name="Clara Stone",
    )

    assert res.applied is True
    assert len(calls) == 1
    assert "[Observes]" not in calls[0][1]
    assert res.text == 'I lift my eyes over the ledger. "Keep your reckoning clear."'


def test_render_companion_strips_speaker_label_and_prompt_and_passes_profile(monkeypatch):
    calls = _fake_completion(
        monkeypatch,
        ['Alice Mercer: "Keep your hand clear of the latch until the watch has passed." What do you do?'],
    )
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))

    res = bridge.render_companion(
        '"Wait until the guard passes before touching the latch."',
        label="ally_a",
        character_name="Alice Mercer",
        profile={
            "persona": "Dry, cautious locksmith.",
            "speech_patterns": ["clipped sentences", "dry understatement"],
            "examples": ['"Two turns left, not three."'],
        },
        protagonist_name="Clara Stone",
    )

    assert res.applied is True
    assert res.text == '"Keep your hand clear of the latch until the watch has passed."'
    assert len(calls) == 1
    _, user_prompt = calls[0]
    assert "Dry, cautious locksmith." in user_prompt
    assert "clipped sentences; dry understatement" in user_prompt
    assert '"Two turns left, not three."' in user_prompt


def test_fallbacks_on_error_empty_blowup_and_truncation(monkeypatch):
    bridge = VintageBridge(
        LLMConfig(model="openai/vintage-test"),
        config=VintageConfig(
            scope="all",
            max_length_ratio=1.5,
            max_length_pad=20,
            min_length_ratio=0.4,
            min_length_floor=60,
        ),
    )
    gm_draft = (
        "Lantern light pools across the damp cobbles outside the customs house as a clerk "
        "bolts the shutters from within. What do you do?"
    )

    _fake_completion(monkeypatch, [RuntimeError("server disconnected")])
    r_err = bridge.render_gm(gm_draft, protagonist_name="Clara Stone")
    assert r_err.applied is False
    assert r_err.text == gm_draft
    assert "llm_error" in r_err.fallback_reason

    _fake_completion(monkeypatch, ["   "])
    r_empty = bridge.render_gm(gm_draft, protagonist_name="Clara Stone")
    assert r_empty.applied is False
    assert r_empty.text == gm_draft
    assert r_empty.fallback_reason == "empty_output"

    _fake_completion(monkeypatch, ["word " * 120])
    r_long = bridge.render_gm(gm_draft, protagonist_name="Clara Stone")
    assert r_long.applied is False
    assert r_long.text == gm_draft
    assert r_long.fallback_reason.startswith("length_blowup")

    _fake_completion(monkeypatch, ["Rain falls."])
    r_short = bridge.render_gm(gm_draft, protagonist_name="Clara Stone")
    assert r_short.applied is False
    assert r_short.text == gm_draft
    assert r_short.fallback_reason.startswith("length_truncation")


def test_audit_regression_blocks_puppeteering_and_structural_trade(monkeypatch):
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))
    draft = "The clerk slides the ledger across the oak counter and waits. What do you do?"

    # Even if prior_violations had one style nit, introducing player_puppeteering must be rejected.
    _fake_completion(
        monkeypatch,
        ["The clerk slides the ledger forth; you feel a cold dread and decide to seize it."],
    )
    prior_style = [Violation("em_dash_overuse", "4 em-dashes in one beat")]

    res = bridge.render_gm(
        draft,
        protagonist_name="Clara Stone",
        prior_violations=prior_style,
    )

    assert res.applied is False
    assert res.text == draft
    assert "player_puppeteering" in res.fallback_reason


def test_audit_regression_blocks_companion_third_person_and_duplicate(monkeypatch):
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))

    _fake_completion(monkeypatch, ["Alice Mercer glances at the door and mutters a warning."])
    r_third = bridge.render_companion(
        '"Mind the door."',
        label="ally_a",
        character_name="Alice Mercer",
        protagonist_name="Clara Stone",
    )
    assert r_third.applied is False
    assert "companion_narrator" in r_third.fallback_reason

    prior_line = '"Leave the seal unbroken until we reach a dry room."'
    _fake_completion(monkeypatch, [prior_line])
    r_dup = bridge.render_companion(
        '"Do not crack the wax out here in the rain."',
        label="ally_b",
        character_name="Bob Vance",
        protagonist_name="Clara Stone",
        prior_companion_lines=[prior_line],
    )
    assert r_dup.applied is False
    assert "duplicate_companion_line" in r_dup.fallback_reason


def test_scope_filtering_and_config_loading(monkeypatch):
    monkeypatch.setenv("TTRPG_VINTAGE_SCOPE", "gm")
    assert load_vintage_config().scope == "gm"
    assert load_vintage_config(scope_override="companions").scope == "companions"
    assert load_vintage_config(scope_override="invalid").scope == "all"

    calls = _fake_completion(monkeypatch, [])
    gm_only = VintageBridge(
        LLMConfig(model="openai/vintage-test"),
        config=VintageConfig(scope="gm"),
    )
    res_comp = gm_only.render_companion(
        '"Watch the step."', label="ally_a", character_name="Alice Mercer"
    )
    assert res_comp.applied is False
    assert res_comp.fallback_reason == "out_of_scope"
    assert calls == []

    comp_only = VintageBridge(
        LLMConfig(model="openai/vintage-test"),
        config=VintageConfig(scope="companions"),
    )
    res_gm = comp_only.render_gm("Rain falls on the alley. What do you do?", protagonist_name="Clara")
    assert res_gm.applied is False
    assert res_gm.fallback_reason == "out_of_scope"
    assert calls == []


class _StubAgent:
    role = "Game Master"
    goal = "Run the scene."
    backstory = "Impartial narrator."


def test_beat_runner_batches_vintage_after_all_modern_calls_and_keeps_tags(monkeypatch):
    monkeypatch.setattr(session_log, "beat", lambda *args, **kwargs: None)
    monkeypatch.setattr(session_log, "diag", lambda *args, **kwargs: None)

    order: list[str] = []
    gm_raw = (
        "[LOCATION: Custom House Steps]\n"
        "A pale clerk locks the iron grille and eyes the wet street.\n"
        "[COMBAT: 1 hired bailiff]\n"
        "[ROLL: skill=Stealth dc=14]\n"
        "What do you do?"
    )

    def _modern_gm(*args, **kwargs):
        order.append("modern:GM")
        return CompletionResult(text=gm_raw, secs=0.4, prompt_tokens=100, completion_tokens=40)

    monkeypatch.setattr(beat_runner, "run_completion", _modern_gm)

    seen_said: list[list[str]] = []

    def _fake_comp_prompt(**kwargs):
        seen_said.append(list(kwargs.get("said_so_far") or []))
        return (
            AssembledPrompt(
                messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
                itemization=PromptItemization(role_label="ally_a", total=10, available=1000, reserve=128),
            ),
            kwargs["merged_vars"]["character_name"],
        )

    def _modern_comp(*args, **kwargs):
        order.append("modern:ally_a")
        return ('"Step back into the doorway."', 0.2, 50, 12)

    monkeypatch.setattr(direct_companions, "companion_prompt", _fake_comp_prompt)
    monkeypatch.setattr(direct_companions, "companion_call", _modern_comp)

    vintage_replies = iter(
        [
            "A sallow clerk turns the key in the iron grille and casts a wary look down the glistening lane.",
            '"Draw back beneath the lintel, if you please."',
        ]
    )

    def _vintage_run(llm, system="", user="", **kwargs):
        order.append("vintage:GM" if "Game Master" in system else "vintage:ally_a")
        return CompletionResult(
            text=next(vintage_replies), secs=0.25, prompt_tokens=60, completion_tokens=30
        )

    monkeypatch.setattr(vintage_bridge, "run_completion", _vintage_run)

    runner = beat_runner.PromptBackedBeatRunner(
        gm_agent=_StubAgent(),
        companion_agents={"ally_a": _StubAgent()},
        companion_prompt_vars={
            "ally_a": {
                "character_name": "Alice Mercer",
                "persona": "Guarded locksmith.",
                "examples": [],
            }
        },
        vintage_bridge=VintageBridge(LLMConfig(model="openai/vintage-test")),
    )
    monkeypatch.setattr(
        runner,
        "_assemble_gm_prompt",
        lambda **kwargs: AssembledPrompt(
            messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
            itemization=PromptItemization(role_label="GM", total=20, available=1000, reserve=128),
        ),
    )

    emitted: list[tuple[str, str]] = []
    beat = runner.run_beat(
        game_state_name="narrative",
        common_vars={
            "campaign_premise": "",
            "scene_context": "Lane",
            "recent_story": "",
            "player_input": "I watch the clerk.",
            "campaign_notes": "",
            "session_recap": "",
            "combat_state": "",
            "party_members": "Alice Mercer",
            "protagonist_name": "Clara Stone",
        },
        selected_speakers=["ally_a"],
        gm_intent="",
        gm_should_frame_first=True,
        on_segment=lambda seg: emitted.append((seg.speaker_id, seg.text)),
    )

    assert order == ["modern:GM", "modern:ally_a", "vintage:GM", "vintage:ally_a"]
    assert beat.location_tag == "Custom House Steps"
    assert beat.combat_tag == "start"
    assert beat.combat_adversary == "1 hired bailiff"
    assert beat.roll_request is not None
    assert beat.roll_request.kind == "skill"
    assert beat.roll_request.target == "stealth"
    assert beat.roll_request.dc == 14
    assert beat.closing_prompt == "What do you do?"
    assert len(beat.segments) == 2
    assert "sallow clerk turns the key" in beat.segments[0].text
    assert beat.segments[1].text == '"Draw back beneath the lintel, if you please."'
    assert emitted == [(s.speaker_id, s.text) for s in beat.segments]
    assert seen_said and "pale clerk locks the iron grille" in seen_said[0][0]


def test_build_flow_wires_vintage_llm_only_when_configured(monkeypatch):
    monkeypatch.setattr(session_log, "set_meta", lambda **kwargs: None)
    seen_excludes: list[str | None] = []

    def _fake_detect(_url, *, exclude=None):
        seen_excludes.append(exclude)
        return "modern-model"

    monkeypatch.setattr(cli_main, "detect_loaded_model", _fake_detect)
    monkeypatch.setattr("ttrpg_crew.flow.ensure_indexed", lambda verbose=False: None)
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_VINTAGE_MODEL", raising=False)
    monkeypatch.delenv("LOCAL_VINTAGE_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_VINTAGE_API_KEY", raising=False)
    monkeypatch.delenv("TTRPG_VINTAGE_SCOPE", raising=False)

    flow_off = cli_main._build_flow()
    assert flow_off.vintage_llm is None
    assert flow_off.vintage_bridge is None
    assert seen_excludes[-1] is None

    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("LOCAL_LLM_API_KEY", "main-key")
    monkeypatch.setenv("LOCAL_VINTAGE_MODEL", "chronicle-1890-chat")
    monkeypatch.setenv("TTRPG_VINTAGE_SCOPE", "gm")

    flow_same_server = cli_main._build_flow()
    assert flow_same_server.vintage_llm is not None
    assert flow_same_server.vintage_llm.model == "openai/chronicle-1890-chat"
    assert flow_same_server.vintage_llm.base_url == "http://localhost:1234/v1"
    assert flow_same_server.vintage_llm.api_key == "main-key"
    assert flow_same_server.vintage_bridge is not None
    assert flow_same_server.vintage_bridge.config.scope == "gm"
    assert seen_excludes[-1] == "chronicle-1890-chat"

    monkeypatch.setenv("LOCAL_VINTAGE_BASE_URL", "http://localhost:5678/v1")
    monkeypatch.setenv("LOCAL_VINTAGE_API_KEY", "vintage-key")
    flow_split = cli_main._build_flow()
    assert flow_split.vintage_llm.base_url == "http://localhost:5678/v1"
    assert flow_split.vintage_llm.api_key == "vintage-key"
    assert seen_excludes[-1] is None


def test_detect_loaded_model_skips_excluded_vintage_model(monkeypatch):
    monkeypatch.setattr(
        cli_main,
        "_get_json",
        lambda url: {
            "data": [
                {"id": "chronicle-1890-chat", "state": "loaded", "type": "llm"},
                {"id": "modern-chat-24b", "state": "loaded", "type": "llm"},
            ]
        },
    )
    assert (
        cli_main.detect_loaded_model("http://localhost:1234/v1", exclude="chronicle-1890-chat")
        == "modern-chat-24b"
    )


def test_build_flow_preserves_openai_namespaced_model_ids(monkeypatch):
    monkeypatch.setattr(session_log, "set_meta", lambda **kwargs: None)
    monkeypatch.setattr("ttrpg_crew.flow.ensure_indexed", lambda verbose=False: None)
    monkeypatch.setenv("LOCAL_LLM_MODEL", "openai/gpt-oss-20b")
    monkeypatch.delenv("LOCAL_VINTAGE_MODEL", raising=False)

    flow = cli_main._build_flow()
    assert flow.llm.model == "openai/openai/gpt-oss-20b"


def test_strip_thinking_removes_full_and_unopened_think_blocks():
    from ttrpg_crew.services.llm_call import strip_thinking

    assert strip_thinking("Plain reply.") == "Plain reply."
    assert strip_thinking("<think>internal plan</think>\n\nFinal answer.") == "Final answer."
    assert strip_thinking("Draft line.\n</think>\n\nFinal line.") == "Final line."
    assert strip_thinking("Only before close.\n</think>\n") == "Only before close."


def test_flow_kickoff_runs_tracker_before_deferred_vintage_batch(monkeypatch):
    from ttrpg_crew.flow import TTRPGFlow
    from ttrpg_crew.game.schemas import ModeratorSelection

    monkeypatch.setattr(session_log, "beat", lambda *args, **kwargs: None)
    monkeypatch.setattr(session_log, "diag", lambda *args, **kwargs: None)
    monkeypatch.setattr("ttrpg_crew.flow.ensure_indexed", lambda verbose=False: None)

    order: list[str] = []
    tracker_seen: list[str] = []

    flow = TTRPGFlow(
        llm=LLMConfig(model="openai/modern-test"),
        vintage_llm=LLMConfig(model="openai/vintage-test"),
        tier="large",
    )
    first_comp_id = next(iter(flow.character_profiles))
    monkeypatch.setattr(
        flow,
        "_select_speakers",
        lambda _vars: ModeratorSelection(selected_speakers=[first_comp_id], gm_should_frame_first=True),
    )

    def _modern_gm(*args, **kwargs):
        order.append("modern:GM")
        return CompletionResult(
            text="A lantern swings above the damp alley gate. What do you do?",
            secs=0.3,
            prompt_tokens=80,
            completion_tokens=20,
        )

    def _modern_comp(*args, **kwargs):
        order.append("modern:comp")
        return ('"Keep your coat buttoned."', 0.2, 40, 10)

    def _fake_tracker(beat_text, player_input, *, tagged_location):
        order.append("modern:tracker")
        tracker_seen.append(beat_text)
        return ["Inspect the gate"]

    vintage_replies = iter(
        [
            "An oil-lamp sways above the rain-slick wicket gate.",
            '"Keep your collar fastened against the damp."',
        ]
    )

    def _vintage_run(llm, system="", user="", **kwargs):
        order.append("vintage:GM" if "Game Master" in system else "vintage:comp")
        return CompletionResult(
            text=next(vintage_replies), secs=0.15, prompt_tokens=50, completion_tokens=20
        )

    monkeypatch.setattr(beat_runner, "run_completion", _modern_gm)
    monkeypatch.setattr(direct_companions, "companion_call", _modern_comp)
    monkeypatch.setattr(flow, "_track_scene", _fake_tracker)
    monkeypatch.setattr(vintage_bridge, "run_completion", _vintage_run)

    emitted: list[str] = []
    beat = flow.kickoff(
        player_input="I step into the alley.",
        on_segment=lambda seg: emitted.append(seg.text),
    )

    assert order == ["modern:GM", "modern:comp", "modern:tracker", "vintage:GM", "vintage:comp"]
    assert tracker_seen and "lantern swings above the damp alley gate" in tracker_seen[0]
    assert "oil-lamp sways above the rain-slick wicket gate" in beat.segments[0].text
    assert beat.segments[1].text == '"Keep your collar fastened against the damp."'
    assert emitted == [s.text for s in beat.segments]
    assert "oil-lamp sways above the rain-slick wicket gate" in flow.transcript.visible_text()


def test_liaison_directives_locked_terms_and_phase_guidance(monkeypatch):
    calls = _fake_completion(
        monkeypatch,
        [
            "Resonant Hester Lund sets the stalk-sheet down before Ledger Silas demands Council marks at the Veil turn."
        ],
    )
    bridge = VintageBridge(LLMConfig(model="openai/vintage-test"))

    assert "DUAL-MODEL LIAISON MODE" in bridge.liaison_directive("GM")
    assert "DUAL-MODEL LIAISON MODE" in bridge.liaison_directive("ally_a")

    gm_only = VintageBridge(
        LLMConfig(model="openai/vintage-test"),
        config=VintageConfig(scope="gm"),
    )
    assert gm_only.liaison_directive("GM") != ""
    assert gm_only.liaison_directive("ally_a") == ""

    draft = (
        "Resonant Hester Lund places the stalk-sheet beside the keeping box while "
        "Ledger Silas waits for Council marks before the next Veil turn. What do you do?"
    )
    terms = vintage_bridge.extract_locked_terms(draft)
    assert "Council marks" in terms
    assert "Veil turn" in terms
    assert "stalk-sheet" in terms

    res = bridge.render_gm(
        draft,
        protagonist_name="Abel Rowe",
        game_state_name="opening_scene",
    )
    assert res.applied is True
    _, user_prompt = calls[0]
    assert "Scene phase (opening_scene):" in user_prompt
    assert "Locked canon terms" in user_prompt
    assert "Council marks" in user_prompt


def test_format_cast_includes_state_and_gm_secret_and_opening_prompt_renders_situation():
    from ttrpg_crew.prompts.prompt_loader import load_task_for_game_state
    from ttrpg_crew.services.knowledge import format_cast

    brief = format_cast(
        [
            {
                "name": "Fellow Clara Moree",
                "faction": "Sideric Clade",
                "role": "patron",
                "goal": "trace housed moments",
                "state": "sent a stalk-sheet note",
                "voice": "formal, exact",
                "secret": "pursues private reassembly work",
            }
        ]
    )
    assert "current state: sent a stalk-sheet note" in brief
    assert "[GM SECRET" in brief
    assert "pursues private reassembly work" in brief

    base_vars = {
        "protagonist": "Abel Rowe",
        "protagonist_name": "Abel Rowe",
        "campaign_premise": "Gloamvere premise.",
        "opening_situation": "Mary sits across from you with two untouched drinks.",
        "cast": brief,
        "party_members": "Agnes, Tom, Bera",
        "scene_context": "The Residuum",
        "session_recap": "",
        "campaign_notes": "",
    }
    for tier in ("large", "medium", "small"):
        rendered = load_task_for_game_state("gm", base_vars, "opening", tier=tier)
        assert "Mary sits across from you with two untouched drinks." in rendered["description"]
        banter = load_task_for_game_state(
            "companion",
            {
                **base_vars,
                "character_name": "Agnes",
                "recent_story": "",
                "player_input": "What do you think?",
                "examples": [],
                "beat_directives": "",
            },
            "banter",
            tier=tier,
        )
        assert "banter" in banter["description"].lower()


def test_load_vintage_config_reads_mode_and_api_toggles(monkeypatch):
    monkeypatch.setenv("TTRPG_VINTAGE_MODE", "liaison")
    monkeypatch.setenv("TTRPG_VINTAGE_API", "completion")
    cfg = load_vintage_config()
    assert cfg.mode == "liaison"
    assert cfg.stylist_api == "completion"

    overridden = load_vintage_config(mode_override="direct", api_override="chat")
    assert overridden.mode == "direct"
    assert overridden.stylist_api == "chat"

    bad = load_vintage_config(mode_override="bogus", api_override="bogus")
    assert bad.mode == "direct"
    assert bad.stylist_api == "chat"


def test_liaison_round_trip_with_completion_stylist_and_tag_preservation(monkeypatch):
    brain = LLMConfig(model="openai/brain-test")
    stylist = LLMConfig(model="openai/timecapsule-1.2b")
    events: list[tuple[str, str]] = []

    def _fake_json(llm, system, user, *, schema, name):
        assert llm is brain
        events.append(("in", user))
        return (
            '{"period_draft": "Mary sits across from you with two untouched drinks. '
            'The pawnbroker Silas holds her iron keepsake box and wants stamped coin '
            'before the next bell-turn.", '
            '"term_map": [{"kavath": "Council marks", "period": "stamped coin"}, '
            '{"kavath": "Veil turn", "period": "bell-turn"}]}'
        )

    def _fake_text(llm, prompt, *, max_tokens=None, stop=None):
        assert llm is stylist
        events.append(("stylist_completion", prompt))
        return CompletionResult(
            text=(
                "Mary sits opposite at the damp table, two untouched glasses between you; "
                "Silas the pawnbroker keeps her iron box and demands stamped coin ere the bell-turn."
            ),
            secs=0.2,
            prompt_tokens=40,
            completion_tokens=28,
        )

    def _fake_fit_back(llm, system="", user="", **kwargs):
        assert llm is brain
        events.append(("out", user))
        return CompletionResult(
            text=(
                "Mary sits opposite at the damp table, two untouched glasses between you; "
                "Ledger Silas holds her keeping box and demands Council marks before the next Veil turn."
            ),
            secs=0.3,
            prompt_tokens=80,
            completion_tokens=30,
        )

    monkeypatch.setattr(vintage_bridge, "json_completion", _fake_json)
    monkeypatch.setattr(vintage_bridge, "text_completion", _fake_text)
    monkeypatch.setattr(vintage_bridge, "run_completion", _fake_fit_back)

    bridge = VintageBridge(
        stylist,
        brain_llm=brain,
        config=VintageConfig(scope="all", mode="liaison", stylist_api="completion"),
    )
    res = bridge.render_gm(
        "[LOCATION: The Residuum]\n"
        "Mary sits across from you with two untouched drinks. Ledger Silas holds "
        "her keeping box and wants Council marks before the next Veil turn.\n"
        "What do you do?",
        protagonist_name="Abel Rowe",
        game_state_name="opening_scene",
    )

    assert res.applied is True
    assert [tag for tag, _ in events] == ["in", "stylist_completion", "out"]
    assert "Council marks -> stamped coin" in events[2][1]
    assert "[LOCATION: The Residuum]" in res.text
    assert "Council marks" in res.text
    assert res.text.count("What do you do?") == 1


def test_beat_runner_batches_liaison_phases_to_minimize_swaps(monkeypatch):
    monkeypatch.setattr(session_log, "beat", lambda *args, **kwargs: None)
    monkeypatch.setattr(session_log, "diag", lambda *args, **kwargs: None)

    brain = LLMConfig(model="openai/brain-test")
    stylist = LLMConfig(model="openai/gutenberg-12b")
    order: list[str] = []

    monkeypatch.setattr(
        beat_runner,
        "run_completion",
        lambda *a, **kw: (
            order.append("modern:GM"),
            CompletionResult(
                text="Mary waits by the wet boards for your answer. What do you do?",
                secs=0.2,
                prompt_tokens=50,
                completion_tokens=15,
            ),
        )[1],
    )
    monkeypatch.setattr(
        direct_companions,
        "companion_prompt",
        lambda **kw: (
            AssembledPrompt(
                messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                itemization=PromptItemization(role_label="ally_a", total=10, available=1000, reserve=128),
            ),
            kw["merged_vars"]["character_name"],
        ),
    )
    monkeypatch.setattr(
        direct_companions,
        "companion_call",
        lambda *a, **kw: (
            order.append("modern:ally_a"),
            ('I eye the door. "Silas wants Council marks."', 0.1, 30, 10),
        )[1],
    )

    def _fake_json(llm, system, user, *, schema, name):
        label = "GM" if "Speaker: Game Master" in user else "ally_a"
        order.append(f"brain:in:{label}")
        return '{"period_draft": "Translated period draft.", "term_map": []}'

    def _fake_run(llm, system="", user="", **kwargs):
        if llm is stylist:
            label = "GM" if "named NPC in third person" in user else "ally_a"
            order.append(f"stylist:{label}")
            styled = (
                "Mary waits beside the damp boards for your reply."
                if label == "GM"
                else 'I glance toward the door. "Silas demands stamped coin."'
            )
            return CompletionResult(text=styled, secs=0.1, prompt_tokens=30, completion_tokens=15)
        label = "GM" if "Output the edited, Kavath-accurate GM prose" in user else "ally_a"
        order.append(f"brain:out:{label}")
        fitted = (
            "Mary waits beside the damp boards for your reply."
            if label == "GM"
            else 'I glance toward the door. "Silas demands Council marks."'
        )
        return CompletionResult(text=fitted, secs=0.1, prompt_tokens=30, completion_tokens=15)

    monkeypatch.setattr(vintage_bridge, "json_completion", _fake_json)
    monkeypatch.setattr(vintage_bridge, "run_completion", _fake_run)

    bridge = VintageBridge(
        stylist,
        brain_llm=brain,
        config=VintageConfig(scope="all", mode="liaison", stylist_api="chat"),
    )
    runner = beat_runner.PromptBackedBeatRunner(
        gm_agent=_StubAgent(),
        companion_agents={"ally_a": _StubAgent()},
        companion_prompt_vars={"ally_a": {"character_name": "Agnes Osgood"}},
        vintage_bridge=bridge,
    )
    monkeypatch.setattr(
        runner,
        "_assemble_gm_prompt",
        lambda **kw: AssembledPrompt(
            messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
            itemization=PromptItemization(role_label="GM", total=10, available=1000, reserve=128),
        ),
    )

    beat = runner.run_beat(
        game_state_name="narrative",
        common_vars={
            "campaign_premise": "",
            "scene_context": "The Residuum",
            "recent_story": "",
            "player_input": "I ask Agnes.",
            "campaign_notes": "",
            "session_recap": "",
            "combat_state": "",
            "party_members": "Agnes Osgood",
            "protagonist_name": "Abel Rowe",
        },
        selected_speakers=["ally_a"],
        gm_intent="",
        gm_should_frame_first=True,
    )

    assert order == [
        "modern:GM",
        "modern:ally_a",
        "brain:in:GM",
        "brain:in:ally_a",
        "stylist:GM",
        "stylist:ally_a",
        "brain:out:GM",
        "brain:out:ally_a",
    ]
    assert "damp boards" in beat.segments[0].text
    assert "Council marks" in beat.segments[1].text


def test_liaison_restores_mapped_terms_and_rejects_unmapped_placeholders(monkeypatch):
    brain = LLMConfig(model="openai/brain-test")
    stylist = LLMConfig(model="openai/gutenberg-12b")

    monkeypatch.setattr(
        vintage_bridge,
        "json_completion",
        lambda *a, **kw: (
            '{"period_draft": "Silas refuses foundry coin.", '
            '"term_map": [{"kavath": "Clade coin", "period": "foundry coin"}]}'
        ),
    )

    replies = iter(
        [
            'I eye the door. "Silas will not touch foundry coins."',
            'I eye the door. "Silas will not touch foundry coins — on my fire."',
            'I eye the door. "Silas burns cinder-fuel all night."',
            'I eye the door. "Silas burns cinder-fuel all night — on my fire."',
        ]
    )

    monkeypatch.setattr(
        vintage_bridge,
        "run_completion",
        lambda *a, **kw: CompletionResult(
            text=next(replies), secs=0.1, prompt_tokens=20, completion_tokens=12
        ),
    )

    bridge = VintageBridge(
        stylist,
        brain_llm=brain,
        config=VintageConfig(scope="all", mode="liaison", stylist_api="chat"),
    )
    raw = 'I eye the door. "Silas will not touch Clade coin — on my fire."'
    restored = bridge.render_companion(
        raw,
        label="agnes",
        character_name="Agnes Osgood",
        protagonist_name="Abel Rowe",
    )
    assert restored.applied is True
    assert "Clade coin" in restored.text
    assert "foundry" not in restored.text.lower()

    leaked = bridge.render_companion(
        raw,
        label="agnes",
        character_name="Agnes Osgood",
        protagonist_name="Abel Rowe",
    )
    assert leaked.applied is False
    assert "liaison_placeholder_leak" in leaked.fallback_reason
    assert leaked.text == raw


def test_public_cast_omits_secrets_and_validator_catches_npc_turned_into_you():
    from ttrpg_crew.game.validator import audit
    from ttrpg_crew.services.knowledge import format_cast

    pub = format_cast(
        [
            {
                "name": "Fellow Clara Moree",
                "faction": "Sideric Clade",
                "role": "patron",
                "goal": "trace housed moments",
                "state": "sent a stalk-sheet",
                "voice": "formal",
                "secret": "private reassembly work",
            }
        ],
        include_secrets=False,
    )
    assert "sent a stalk-sheet" in pub
    assert "GM SECRET" not in pub
    assert "private reassembly" not in pub
    assert "voice:" not in pub

    violations = audit(
        "GM",
        'You stare at the stalk-sheet and let out a shaky breath. "The Conclave." What do you do?',
        protagonist_name="Abel Rowe",
    )
    assert any(v.rule == "player_puppeteering" for v in violations)
