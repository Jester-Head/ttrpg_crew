"""Tests for token budgeting, four-zone prompt assembly, @D splicing, and role normalization."""

from ttrpg_crew.flow import TTRPGFlow
from ttrpg_crew.game.state import GameState
from ttrpg_crew.game.transcript import Transcript
from ttrpg_crew.prompts.assembler import (
    HistoryTurn,
    LoreItem,
    PromptBlock,
    assemble_prompt,
)
from ttrpg_crew.prompts.budget import (
    ContextBudgetConfig,
    TokenCounter,
)
from ttrpg_crew.prompts.postprocess import postprocess_messages
from ttrpg_crew.services.beat_runner import PromptBackedBeatRunner


class _StubGM:
    role = "Game Master"
    goal = "Run the table."
    backstory = "Impartial referee."


def test_postprocess_modes_and_strict_alternation():
    raw = [
        {"role": "system", "content": "Rule A"},
        {"role": "system", "content": "Rule B"},
        {"role": "assistant", "content": "Opening beat"},
        {"role": "system", "content": "[Scene memory]"},
        {"role": "user", "content": "I check the latch."},
    ]

    assert len(postprocess_messages(raw, mode="none")) == 5

    merged = postprocess_messages(raw, mode="merge")
    assert [m["role"] for m in merged] == ["system", "assistant", "system", "user"]
    assert "Rule A\n\nRule B" == merged[0]["content"]

    semi = postprocess_messages(raw, mode="semi_strict")
    assert [m["role"] for m in semi] == ["system", "assistant", "user"]
    assert "[Scene memory]\n\nI check the latch." == semi[2]["content"]

    strict = postprocess_messages(raw, mode="strict")
    assert [m["role"] for m in strict] == ["system", "user", "assistant", "user"]
    assert strict[1]["content"] == "[Scene begins]"

    # System-only and assistant-ending sequences still end on user in strict mode.
    sys_only = postprocess_messages([{"role": "system", "content": "Only sys"}], mode="strict")
    assert [m["role"] for m in sys_only] == ["system", "user"]
    asst_end = postprocess_messages(
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
        mode="strict",
    )
    assert [m["role"] for m in asst_end] == ["user", "assistant", "user"]

    import pytest

    with pytest.raises(ValueError):
        postprocess_messages(raw, mode="bogus")


def test_budget_allocator_and_sliding_history_truncation():
    counter = TokenCounter(count_fn=lambda text: len(text.split()))
    cfg = ContextBudgetConfig(
        max_context_tokens=100,
        response_reserve_tokens=20,
        safety_pad_tokens=0,
        lore_budget_pct=0.25,
        lore_budget_cap_tokens=25,
        min_history_tokens=20,
        post_processing="none",
    )
    # available = 80; prefix=6 (2+4), tail=6 (2+4) -> pinned=12 -> lore_cap=25, history_budget=68
    history = [
        HistoryTurn(role="user", content="turn one " + "a " * 10),
        HistoryTurn(role="assistant", content="turn two " + "b " * 10),
        HistoryTurn(role="user", content="turn three " + "c " * 10),
        HistoryTurn(role="assistant", content="turn four " + "d " * 10),
        HistoryTurn(role="user", content="turn five " + "e " * 10),
    ]
    assembled = assemble_prompt(
        prefix_blocks=[PromptBlock(role="system", content="sys prompt", bucket="prefix")],
        history=history,
        tail_blocks=[PromptBlock(role="user", content="now act", bucket="tail")],
        budget_config=cfg,
        counter=counter,
        role_label="GM",
    )
    contents = [m["content"] for m in assembled.messages]
    assert any("turn five" in c for c in contents)
    assert any("turn four" in c for c in contents)
    assert not any("turn one" in c for c in contents)
    assert assembled.itemization.history_turns < len(history)
    assert assembled.itemization.total <= assembled.itemization.available
    assert "[budget] GM total=" in assembled.itemization.format_log()


def test_assemble_prompt_at_depth_and_lore_budget_and_outlets():
    counter = TokenCounter(count_fn=lambda text: len(text.split()))
    cfg = ContextBudgetConfig(
        max_context_tokens=200,
        response_reserve_tokens=20,
        safety_pad_tokens=0,
        lore_budget_pct=0.10,  # 20 tokens max for lore
        lore_budget_cap_tokens=20,
        min_history_tokens=20,
        post_processing="none",
    )
    history = [
        HistoryTurn(role="user", content="first turn"),
        HistoryTurn(role="assistant", content="second turn"),
        HistoryTurn(role="user", content="third turn"),
    ]
    lore = [
        LoreItem(id="pinned", content="always keep", position="prefix", order=1, ignore_budget=True),
        LoreItem(id="high", content="high priority canon", position="at_depth", depth=1, order=200),
        LoreItem(
            id="overflow",
            content="word " * 30,
            position="at_depth",
            depth=1,
            order=100,
        ),
        LoreItem(id="out", content="outlet card", position="outlet", outlet="factions", order=150),
    ]
    inj = [PromptBlock(role="system", content="mem at d1", bucket="injection", depth=1, order=10)]

    assembled = assemble_prompt(
        prefix_blocks=[PromptBlock(role="system", content="sys {{outlet::factions}} {{outlet::empty}}", bucket="prefix")],
        history=history,
        tail_blocks=[PromptBlock(role="user", content="tail", bucket="tail")],
        injections=inj,
        lore_items=lore,
        budget_config=cfg,
        counter=counter,
        role_label="GM",
    )
    contents = [m["content"] for m in assembled.messages]
    assert "sys outlet card" == contents[0]
    assert "{{outlet::" not in contents[0]
    assert "always keep" in contents
    assert "high priority canon" in contents
    assert not any("word word word" in c for c in contents)
    assert assembled.outlets == {"factions": "outlet card"}
    assert assembled.itemization.lore_included == 3
    assert assembled.itemization.lore_total == 4
    # depth=1 inserts right before the newest history turn ("third turn")
    assert contents.index("second turn") < contents.index("mem at d1") < contents.index("third turn")
    assert contents.index("mem at d1") < contents.index("high priority canon") < contents.index("third turn")


def test_transcript_tail_tokens_and_history_turns():
    t = Transcript()
    t.append("GM", "Opening hook.")
    t.append("Clara Stone", "I check the lock.")
    t.append("GM", "The bolt clicks.")
    t.append("GM", "hidden", kind="internal")

    turns = t.history_turns("Clara Stone")
    assert [(h.role, h.content) for h in turns] == [
        ("assistant", "Opening hook."),
        ("user", "Clara Stone: I check the lock."),
        ("assistant", "The bolt clicks."),
    ]

    counter = TokenCounter(count_fn=lambda text: len(text.split()))
    sliced = t.tail_tokens(12, counter=counter)
    assert "The bolt clicks." in sliced
    assert "Opening hook." not in sliced


def test_gm_static_prefix_stays_identical_across_beats_for_all_tiers():
    base = {
        "campaign_premise": "A gothic port city.",
        "protagonist": "Clara Stone (she/her)",
        "cast": "- Jessa: nervous clerk",
        "party_members": "Alice Mercer, Bob Vance",
        "protagonist_name": "Clara Stone",
        "session_recap": "",
        "combat_state": "",
        "recent_story": "",
        "roll_resolution": "",
        "selected_speakers": [],
        "gm_intent": "",
    }
    for tier in ("large", "medium", "small"):
        runner = PromptBackedBeatRunner(
            gm_agent=_StubGM(),
            companion_agents={},
            companion_prompt_vars={},
            tier=tier,
        )
        p1 = runner._assemble_gm_prompt(
            beat_vars={
                **base,
                "scene_context": "Dock 4",
                "scene_memory": "Objective: Find the vial.",
                "player_input": "I look around.",
                "campaign_notes": "Faction A owns Dock 4.",
                "companions_speaking": "Alice Mercer",
                "name_pool": "Human [Maren, Tov]",
                "style_cues": "sound: rattle",
            },
            game_state_name="narrative",
            history_turns=[HistoryTurn(role="assistant", content="Rain falls.")],
            lore_items=(),
            budget_config=None,
            token_counter=None,
        )
        p2 = runner._assemble_gm_prompt(
            beat_vars={
                **base,
                "scene_context": "Salt Arch",
                "scene_memory": "Objective: Escape the watch.",
                "player_input": "I vault the railing.",
                "campaign_notes": "Watch patrols Salt Arch.",
                "companions_speaking": "Bob Vance",
                "name_pool": "Elf [Sera, Orin]",
                "style_cues": "verb: lunge",
            },
            game_state_name="narrative",
            history_turns=[
                HistoryTurn(role="assistant", content="Rain falls."),
                HistoryTurn(role="user", content="Clara Stone: I look around."),
                HistoryTurn(role="assistant", content="A lantern swings."),
            ],
            lore_items=(),
            budget_config=None,
            token_counter=None,
        )
        assert p1.messages[0]["role"] == "system"
        # Same location keeps Zone 1 + Zone 2 byte-for-byte identical.
        p1_same_loc = runner._assemble_gm_prompt(
            beat_vars={
                **base,
                "scene_context": "Dock 4",
                "scene_memory": "Objective: Grab the vial.",
                "player_input": "I step closer.",
                "campaign_notes": "New canon note.",
                "companions_speaking": "Bob Vance",
                "name_pool": "Human [Maren, Tov]",
                "style_cues": "sound: rattle",
            },
            game_state_name="narrative",
            history_turns=[
                HistoryTurn(role="assistant", content="Rain falls."),
                HistoryTurn(role="user", content="Clara Stone: I look around."),
            ],
            lore_items=(),
            budget_config=None,
            token_counter=None,
        )
        assert p1.messages[0]["content"] == p1_same_loc.messages[0]["content"]
        # Across location changes, Zone 1 static prefix still matches up to the Zone 2 scene samples.
        zone1_p1 = p1.messages[0]["content"].split("Available names —")[0]
        zone1_p2 = p2.messages[0]["content"].split("Available names —")[0]
        assert zone1_p1 == zone1_p2
        assert "Available names — Human [Maren, Tov]" in p1.messages[0]["content"]
        assert "Available names — Elf [Sera, Orin]" in p2.messages[0]["content"]
        assert "Alice Mercer" in p1.messages[-1]["content"]
        assert "Bob Vance" in p2.messages[-1]["content"]
        assert "Available names —" not in p1.messages[-1]["content"]


def test_oversized_single_history_turn_is_trimmed_to_fit_budget():
    counter = TokenCounter(count_fn=lambda text: len(text.split()))
    cfg = ContextBudgetConfig(
        max_context_tokens=40,
        response_reserve_tokens=10,
        safety_pad_tokens=0,
        lore_budget_pct=0.0,
        lore_budget_cap_tokens=0,
        min_history_tokens=0,
        post_processing="none",
    )
    # available = 30; prefix=5 (1+4), tail=5 (1+4) -> history_cap=20
    huge = " ".join(f"w{i}" for i in range(60))
    assembled = assemble_prompt(
        prefix_blocks=[PromptBlock(role="system", content="sys", bucket="prefix")],
        history=[HistoryTurn(role="user", content=huge)],
        tail_blocks=[PromptBlock(role="user", content="act", bucket="tail")],
        budget_config=cfg,
        counter=counter,
        role_label="GM",
    )
    assert assembled.itemization.total <= assembled.itemization.available
    assert assembled.itemization.history_turns == 1
    assert "w59" in assembled.messages[1]["content"]
    assert "w0 " not in assembled.messages[1]["content"]


def test_flow_scene_samples_cache_per_location(monkeypatch):
    from ttrpg_crew import flow as flow_mod

    n_names = 0
    n_cues = 0

    def _names():
        nonlocal n_names
        n_names += 1
        return f"names_{n_names}"

    def _cues():
        nonlocal n_cues
        n_cues += 1
        return f"cues_{n_cues}"

    monkeypatch.setattr(flow_mod, "sample_name_pool", _names)
    monkeypatch.setattr(flow_mod, "sample_style_cues", _cues)

    flow = object.__new__(TTRPGFlow)
    flow.game_state = GameState(campaign_premise="", location="Dock 4", scene_type="narrative")
    flow._sampled_location = None
    flow._cached_name_pool = ""
    flow._cached_style_cues = ""

    assert flow._scene_samples() == ("names_1", "cues_1")
    assert flow._scene_samples() == ("names_1", "cues_1")
    flow.game_state.location = "Salt Arch"
    assert flow._scene_samples() == ("names_2", "cues_2")
