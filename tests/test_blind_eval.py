"""Tests for blind_eval transcript anonymization and answer-key generation."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


def _load_blind_eval():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "blind_eval.py"
    spec = importlib.util.spec_from_file_location("blind_eval", script_path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_anonymize_session_log_strips_metadata_and_inline_model_mentions():
    mod = _load_blind_eval()
    raw = (
        "# Session 2026-12-03 13:21:30\n"
        "- model: alpha-chat-30b\n"
        "- tier: large\n"
        "- manager_model: alpha-chat-30b\n"
        "- editor_model: alpha-chat-30b\n"
        "- vintage_model: period-stylist-12b\n"
        "- vintage_scope: all\n"
        "- runner: direct\n\n"
        "## Beat 1 — Opening\n\n"
        "Rain drums on the slate roof. (debug slip: alpha-chat-30b)\n\n"
        "What do you do?\n"
    )

    cleaned, meta = mod.anonymize_transcript(raw)

    assert meta == {
        "model": "alpha-chat-30b",
        "vintage_model": "period-stylist-12b",
        "vintage_scope": "all",
        "tier": "large",
    }
    assert "alpha-chat-30b" not in cleaned
    assert "period-stylist-12b" not in cleaned
    assert "2026-12-03" not in cleaned
    assert "- tier:" not in cleaned
    assert "Rain drums on the slate roof." in cleaned
    assert "[REDACTED_MODEL]" in cleaned


def test_anonymize_combo_report_strips_timings_and_diagnostics():
    mod = _load_blind_eval()
    raw = (
        "# Combo Playtest: `beta-27b` + `stylist-12b` (scope=all)\n"
        "- tier: `medium`\n\n"
        "## Beat 1 — Opening (14.5s)\n"
        "A clerk locks the iron gate.\n\n"
        "*What do you do?*\n\n"
        "- Tags: `location=North Wharf` `combat=None` `roll=None`\n"
        "- Vintage applied: 1 | fallbacks: 0\n"
        "  - `[vintage] GM  prompt=400  completion=90  1.8s  50.0 tok/s`\n"
        "  - `[audit] GM: em_dash_overuse — 4 em-dashes`\n"
        "  - `[timing] moderator=0.0s  beat=14.5s`\n\n"
        "**Total wall time:** 42.1s\n"
    )

    cleaned, meta = mod.anonymize_transcript(raw)

    assert meta["model"] == "beta-27b"
    assert meta["vintage_model"] == "stylist-12b"
    assert meta["vintage_scope"] == "all"
    assert meta["tier"] == "medium"
    assert "beta-27b" not in cleaned
    assert "stylist-12b" not in cleaned
    assert "(14.5s)" not in cleaned
    assert "[timing]" not in cleaned
    assert "[audit]" not in cleaned
    assert "Total wall time" not in cleaned
    assert "## Beat 1 — Opening" in cleaned
    assert "A clerk locks the iron gate." in cleaned


def test_build_blind_eval_embeds_rubric_and_context_without_repo_paths(tmp_path):
    mod = _load_blind_eval()
    ctx_dir = tmp_path / "lore"
    ctx_dir.mkdir()
    (ctx_dir / "01_rules.yaml").write_text("currency: stamped marks\n", encoding="utf-8")

    f1 = tmp_path / "session_alpha.md"
    f2 = tmp_path / "session_beta.md"
    f1.write_text(
        "# Session 2026-12-03 10:00:00\n"
        "- model: model-one-12b\n"
        "- tier: medium\n\n"
        "## Beat 1 — Opening\n\n"
        "Fog rolls over the wharf.\n",
        encoding="utf-8",
    )
    f2.write_text(
        "# Session 2026-12-03 11:00:00\n"
        "- model: model-two-27b\n"
        "- tier: large\n\n"
        "## Beat 1 — Opening\n\n"
        "Rain rattles the shutter.\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "blind_out"
    packet_path, key_path, records = mod.build_blind_eval(
        [f1, f2], out_dir=out_dir, context_paths=[ctx_dir], seed=42, shuffle=True
    )

    packet = packet_path.read_text(encoding="utf-8")
    key = json.loads(key_path.read_text(encoding="utf-8"))

    assert "model-one-12b" not in packet
    assert "model-two-27b" not in packet
    assert "session_alpha" not in packet
    assert "session_beta" not in packet
    assert str(tmp_path) not in packet
    assert "answer_key.json" not in packet
    assert "docs/evaluation_rubric.md" not in packet
    assert "## 2. Hard Gates" in packet
    assert "currency: stamped marks" in packet
    assert "# Candidate A" in packet
    assert "# Candidate B" in packet
    assert "Fog rolls over the wharf." in packet
    assert "Rain rattles the shutter." in packet
    assert len(records) == 2
    assert {r["model"] for r in key} == {"model-one-12b", "model-two-27b"}
    assert [r["candidate"] for r in key] == ["Candidate A", "Candidate B"]


def test_cli_returns_nonzero_on_missing_file(tmp_path):
    mod = _load_blind_eval()
    assert mod.main([str(tmp_path / "missing.md")]) == 2
