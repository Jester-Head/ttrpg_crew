"""Tests for deterministic lorebook matching, recursion, groups, timed effects, and loader."""

from __future__ import annotations

from pathlib import Path

from ttrpg_crew.flow import TTRPGFlow
from ttrpg_crew.game.state import GameState
from ttrpg_crew.game.transcript import Transcript
from ttrpg_crew.lorebook import (
    Lorebook,
    LoreEffectTimer,
    LoreEntry,
    ScanContext,
    advance_lore_effects,
    load_lorebooks,
    scan_lorebook,
)
from ttrpg_crew.lorebook import loader as lorebook_loader
from ttrpg_crew.prompts.assembler import PromptBlock, assemble_prompt
from ttrpg_crew.prompts.budget import ContextBudgetConfig, TokenCounter


def test_keyword_whole_word_case_and_regex_matching():
    book = Lorebook(
        entries=[
            LoreEntry(id="whole", keys=["ring"], content="The Brass Ring.", match_whole_words=True),
            LoreEntry(id="sub", keys=["ring"], content="Substring hit.", match_whole_words=False),
            LoreEntry(id="cased", keys=["Siphon"], content="Case hit.", case_sensitive=True),
            LoreEntry(
                id="regex",
                keys=[r"/\b(Thread|Lamp)wright\b/i"],
                content="Artisan rank.",
            ),
            LoreEntry(id="bad_regex", keys=["/[unclosed/i"], content="Never crashes."),
        ]
    )

    res = scan_lorebook(book, ScanContext(player_input="I bring a siphon to the lampwright."))
    ids = [e.id for e in res.entries]
    assert "whole" not in ids  # "bring" must not match whole-word "ring"
    assert "sub" in ids
    assert "cased" not in ids  # lowercase "siphon" must not match case-sensitive "Siphon"
    assert "regex" in ids
    assert "bad_regex" not in ids

    res2 = scan_lorebook(book, ScanContext(player_input="A silver ring on the Siphon."))
    ids2 = [e.id for e in res2.entries]
    assert "whole" in ids2
    assert "cased" in ids2


def test_secondary_key_logic_modes():
    book = Lorebook(
        entries=[
            LoreEntry(
                id="and_any",
                keys=["house"],
                secondary_keys=["council", "ledger"],
                logic="and_any",
                content="AND_ANY",
            ),
            LoreEntry(
                id="and_all",
                keys=["ritual"],
                secondary_keys=["breach", "siphon"],
                logic="and_all",
                content="AND_ALL",
            ),
            LoreEntry(
                id="not_any",
                keys=["dock"],
                secondary_keys=["cleared", "secured"],
                logic="not_any",
                content="NOT_ANY",
            ),
            LoreEntry(
                id="not_all",
                keys=["vault"],
                secondary_keys=["key", "code"],
                logic="not_all",
                content="NOT_ALL",
            ),
        ]
    )

    res1 = scan_lorebook(
        book,
        ScanContext(player_input="house ledger; ritual breach; dock patrol; vault key"),
    )
    assert set(e.id for e in res1.entries) == {"and_any", "not_any", "not_all"}

    res2 = scan_lorebook(
        book,
        ScanContext(player_input="ritual breach siphon; dock cleared; vault key code"),
    )
    assert set(e.id for e in res2.entries) == {"and_all"}


def test_match_sources_bound_to_game_state_and_scan_depth():
    book = Lorebook(
        default_scan_depth=1,
        entries=[
            LoreEntry(
                id="loc_card",
                keys=["Salt Arch"],
                match_sources=["location"],
                content="District canon.",
            ),
            LoreEntry(
                id="npc_card",
                keys=["Jessa"],
                match_sources=["active_npcs"],
                content="Jessa canon.",
            ),
            LoreEntry(
                id="old_turn_shallow",
                keys=["lantern"],
                match_sources=["transcript"],
                content="Shallow.",
            ),
            LoreEntry(
                id="old_turn_deep",
                keys=["lantern"],
                match_sources=["transcript"],
                scan_depth=3,
                content="Deep.",
            ),
        ],
    )
    ctx = ScanContext(
        transcript_turns=["Turn 1: lantern flickers.", "Turn 2: footsteps.", "Turn 3: silence."],
        location="Salt Arch",
        active_npcs=["Jessa Tamae"],
    )
    res = scan_lorebook(book, ctx)
    assert set(e.id for e in res.entries) == {"loc_card", "npc_card", "old_turn_deep"}


def test_audience_isolation_prevents_companion_metagaming():
    book = Lorebook(
        entries=[
            LoreEntry(id="gm_secret", keys=["guild"], audience=["gm"], content="Secret plot."),
            LoreEntry(
                id="sirra_lore",
                keys=["guild"],
                audience=["gm", "companion:sirra"],
                content="Rogue contact.",
            ),
            LoreEntry(
                id="party_common",
                keys=["guild"],
                audience=["gm", "companion"],
                content="Common knowledge.",
            ),
        ]
    )
    ctx = ScanContext(player_input="What about the guild?")

    gm_ids = {e.id for e in scan_lorebook(book, ctx, audience="gm").entries}
    sirra_ids = {e.id for e in scan_lorebook(book, ctx, audience="companion:sirra").entries}
    nizin_ids = {e.id for e in scan_lorebook(book, ctx, audience="companion:nizin").entries}

    assert gm_ids == {"gm_secret", "sirra_lore", "party_common"}
    assert sirra_ids == {"sirra_lore", "party_common"}
    assert nizin_ids == {"party_common"}


def test_bounded_recursion_and_guards():
    book = Lorebook(
        max_recursion_steps=2,
        entries=[
            LoreEntry(id="guild", keys=["Conclave"], content="Uses refined Tinctura vials."),
            LoreEntry(
                id="glossary_tinctura",
                keys=["Tinctura"],
                content="Tinctura is volatile; triggers Consonance.",
                recursion_only=True,
                prevent_recursion=True,
            ),
            LoreEntry(
                id="blocked_by_prevent",
                keys=["Consonance"],
                content="Should not fire because glossary has prevent_recursion.",
            ),
            LoreEntry(
                id="excluded",
                keys=["Tinctura"],
                content="Excluded from recursion.",
                exclude_recursion=True,
            ),
        ],
    )

    # Direct mention of Tinctura must not trigger recursion_only card, but triggers excluded.
    direct = scan_lorebook(book, ScanContext(player_input="Tinctura"))
    assert {e.id for e in direct.entries} == {"excluded"}

    # Mention of Conclave chains into glossary_tinctura, stops at prevent_recursion, skips excluded.
    chained = scan_lorebook(book, ScanContext(player_input="Conclave"))
    assert {e.id for e in chained.entries} == {"guild", "glossary_tinctura"}


def test_recursion_secondary_not_any_respects_scene_context():
    book = Lorebook(
        max_recursion_steps=2,
        entries=[
            LoreEntry(id="guild", keys=["Conclave"], content="Uses Tinctura."),
            LoreEntry(
                id="intro_tinctura",
                keys=["Tinctura"],
                secondary_keys=["secured"],
                logic="not_any",
                match_sources=["known_facts"],
                recursion_only=True,
                content="Intro card suppressed once secured.",
            ),
        ],
    )
    active_when_unsecured = scan_lorebook(book, ScanContext(player_input="Conclave"))
    assert {e.id for e in active_when_unsecured.entries} == {"guild", "intro_tinctura"}

    suppressed_when_secured = scan_lorebook(
        book, ScanContext(player_input="Conclave", known_facts=["Vial is secured."])
    )
    assert {e.id for e in suppressed_when_secured.entries} == {"guild"}


def test_deterministic_inclusion_group_resolution():
    book = Lorebook(
        entries=[
            LoreEntry(id="a_low", keys=["market"], group="market_state", order=100, content="A"),
            LoreEntry(
                id="b_high_score",
                keys=["market", "curfew"],
                group="market_state",
                order=50,
                content="B",
            ),
            LoreEntry(
                id="c_priority",
                keys=["market"],
                group="market_state",
                order=10,
                prioritize_inclusion=True,
                content="C",
            ),
        ]
    )
    # prioritize_inclusion beats score/order
    r1 = scan_lorebook(book, ScanContext(player_input="market curfew"))
    assert [e.id for e in r1.entries] == ["c_priority"]

    # Without prioritize_inclusion, higher match score wins deterministically
    book2 = Lorebook(entries=book.entries[:2])
    r2 = scan_lorebook(book2, ScanContext(player_input="market curfew"))
    assert [e.id for e in r2.entries] == ["b_high_score"]


def test_timed_effects_delay_sticky_no_extend_cooldown_and_save_roundtrip():
    entry = LoreEntry(
        id="faction",
        keys=["Clade"],
        content="Clade canon.",
        delay=1,
        sticky=2,
        cooldown=2,
    )
    book = Lorebook(entries=[entry])
    entries_by_id = {entry.id: entry}
    effects: dict[str, LoreEffectTimer] = {}

    # Beat 0: blocked by delay=1
    s0 = scan_lorebook(book, ScanContext(player_input="Clade", beat_number=0), effects=effects)
    assert s0.entries == []

    # Beat 1: triggers! Read-only scan must not mutate effects.
    s1 = scan_lorebook(book, ScanContext(player_input="Clade", beat_number=1), effects=effects)
    assert [e.id for e in s1.entries] == ["faction"]
    assert s1.newly_triggered_ids == ("faction",)
    assert effects == {}

    effects = advance_lore_effects(
        effects, entries_by_id=entries_by_id, newly_triggered_ids=s1.newly_triggered_ids, beat_number=1
    )
    assert effects["faction"].sticky_remaining == 2

    # Beat 2: active via sticky even without keyword; re-mentioning keyword must not extend sticky.
    s2 = scan_lorebook(book, ScanContext(player_input="Clade again", beat_number=2), effects=effects)
    assert s2.sticky_ids == ("faction",)
    assert s2.newly_triggered_ids == ()
    effects = advance_lore_effects(
        effects, entries_by_id=entries_by_id, newly_triggered_ids=("faction",), beat_number=2
    )
    assert effects["faction"].sticky_remaining == 1

    # Beat 3: last sticky beat; advancing transitions into cooldown=2.
    s3 = scan_lorebook(book, ScanContext(player_input="quiet", beat_number=3), effects=effects)
    assert s3.sticky_ids == ("faction",)
    effects = advance_lore_effects(
        effects, entries_by_id=entries_by_id, newly_triggered_ids=(), beat_number=3
    )
    assert effects["faction"].sticky_remaining == 0
    assert effects["faction"].cooldown_remaining == 2

    # Save / load round-trip on GameState preserves beat_count and lore_effects.
    gs = GameState(
        campaign_premise="",
        location="Dock",
        scene_type="narrative",
        beat_count=4,
        lore_effects=effects,
    )
    restored = GameState.from_dict(gs.to_dict())
    assert restored.beat_count == 4
    assert restored.lore_effects["faction"] == effects["faction"]

    # Beat 4: blocked by cooldown
    s4 = scan_lorebook(
        book, ScanContext(player_input="Clade", beat_number=4), effects=restored.lore_effects
    )
    assert s4.entries == []

    # Advance 2 beats -> cooldown expires -> ready again on beat 6
    effects = advance_lore_effects(effects, entries_by_id=entries_by_id, newly_triggered_ids=(), beat_number=4)
    effects = advance_lore_effects(effects, entries_by_id=entries_by_id, newly_triggered_ids=(), beat_number=5)
    assert "faction" not in effects
    s6 = scan_lorebook(book, ScanContext(player_input="Clade", beat_number=6), effects=effects)
    assert [e.id for e in s6.entries] == ["faction"]


def test_loader_mtime_cache_merge_and_malformed_skip(tmp_path: Path):
    (tmp_path / "a_factions.yaml").write_text(
        "book_id: factions\ndefault_scan_depth: 3\nmax_recursion_steps: 0\nentries:\n"
        "  - id: f1\n    keys: [Alpha]\n    content: Alpha guild.\n",
        encoding="utf-8",
    )
    (tmp_path / "b_bad.yaml").write_text("::: not valid yaml ::: [", encoding="utf-8")
    (tmp_path / "c_extra.yml").write_text(
        "book_id: extra\nmax_recursion_steps: 0\nentries:\n"
        "  - id: f1\n    keys: [Dup]\n    content: Duplicate id ignored.\n"
        "  - id: f2\n    keys: [Beta]\n    content: Beta district.\n",
        encoding="utf-8",
    )

    book = load_lorebooks(tmp_path)
    assert [e.id for e in book.entries] == ["f1", "f2"]
    assert book.entries[0].scan_depth == 3
    assert book.max_recursion_steps == 0
    # Same mtime hits cache
    assert load_lorebooks(tmp_path) is book


def test_constant_and_sticky_lore_outrank_higher_order_under_budget_cap():
    counter = TokenCounter(count_fn=lambda text: len(text.split()))
    cfg = ContextBudgetConfig(
        max_context_tokens=100,
        response_reserve_tokens=10,
        safety_pad_tokens=0,
        lore_budget_pct=0.20,  # 20 tokens max
        lore_budget_cap_tokens=20,
        min_history_tokens=10,
        post_processing="none",
    )
    const_entry = LoreEntry(id="c", constant=True, order=10, content="const card text")
    sticky_entry = LoreEntry(id="s", order=20, content="sticky card text")
    normal_entry = LoreEntry(id="n", order=500, content="normal card text here")

    items = [
        const_entry.to_lore_item(),
        sticky_entry.to_lore_item(sticky=True),
        normal_entry.to_lore_item(),
    ]
    # Each item is 3+4=7 or 4+4=8 tokens; lore_cap=20 fits 2 items -> const + sticky beat order=500 normal.
    assembled = assemble_prompt(
        prefix_blocks=[PromptBlock(role="system", content="sys", bucket="prefix")],
        tail_blocks=[PromptBlock(role="user", content="tail", bucket="tail")],
        lore_items=items,
        budget_config=cfg,
        counter=counter,
        role_label="GM",
    )
    joined = "\n".join(m["content"] for m in assembled.messages)
    assert "const card text" in joined
    assert "sticky card text" in joined
    assert "normal card text here" not in joined


def test_flow_scan_lorebook_isolates_audiences(tmp_path: Path, monkeypatch):
    (tmp_path / "world.yaml").write_text(
        "book_id: test\nentries:\n"
        "  - id: gm_only\n    keys: [Dock]\n    audience: [gm]\n    content: GM secret.\n"
        "  - id: sirra_only\n    keys: [Dock]\n    audience: [companion:sirra]\n    content: Sirra tip.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(lorebook_loader, "_LOREBOOK_DIR", tmp_path)

    flow = object.__new__(TTRPGFlow)
    flow.debug = False
    flow.transcript = Transcript()
    flow.game_state = GameState(campaign_premise="", location="Dock", scene_type="narrative")

    book, gm_items, comp_items, triggered = flow._scan_lorebook(
        player_input="We look around.",
        combat_state="",
        selected_speakers=["sirra", "nizin"],
        gm_should_frame_first=True,
    )
    assert len(book.entries) == 2
    assert [i.id for i in gm_items] == ["gm_only"]
    assert [i.id for i in comp_items["sirra"]] == ["sirra_only"]
    assert comp_items["nizin"] == []
    assert triggered == {"gm_only", "sirra_only"}


def test_env_overrides_for_lorebook_and_campaign_dirs(tmp_path: Path, monkeypatch):
    from ttrpg_crew.services import knowledge

    lore_dir = tmp_path / "private_lore"
    lore_dir.mkdir()
    (lore_dir / "cards.yaml").write_text(
        "book_id: priv\nentries:\n  - id: p1\n    keys: [Veil]\n    content: Private card.\n",
        encoding="utf-8",
    )
    camp_dir = tmp_path / "private_campaign"
    camp_dir.mkdir()
    (camp_dir / "frame.yaml").write_text(
        "premise: Private premise.\nopening:\n  location: Private Hub\n",
        encoding="utf-8",
    )
    (camp_dir / "cast.yaml").write_text(
        "cast:\n  - name: Private NPC\n    role: patron\n",
        encoding="utf-8",
    )
    (camp_dir / "player_character.yaml").write_text(
        "name: Abel Rowe\nancestry: Human\n",
        encoding="utf-8",
    )
    (camp_dir / "characters.yaml").write_text(
        "characters:\n  agnes:\n    enabled: true\n    name: Agnes Osgood\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(lorebook_loader, "_LOREBOOK_DIR", None)
    monkeypatch.setenv("TTRPG_LOREBOOK_DIR", str(lore_dir))
    monkeypatch.setenv("TTRPG_CAMPAIGN_DIR", str(camp_dir))

    from ttrpg_crew.services.character_registry import load_character_profiles

    assert lorebook_loader.lorebook_dir() == lore_dir.resolve()
    assert [e.id for e in load_lorebooks().entries] == ["p1"]
    assert knowledge.load_premise() == "Private premise."
    assert knowledge.load_campaign_cast()[0]["name"] == "Private NPC"
    assert knowledge.load_player_character()["name"] == "Abel Rowe"
    assert list(load_character_profiles().keys()) == ["agnes"]
    # adversaries.yaml not in override dir -> falls back to default knowledge/campaign/
    assert isinstance(knowledge.load_adversaries(), dict)
