"""Tests for model evaluation debug-log parsing."""

import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import eval_models


def test_parse_debug_counts_violations_containing_editor_substring(tmp_path):
    log = tmp_path / "session_test.debug.log"
    log.write_text(
        "\n".join(
            [
                "[audit] GM: cliche_diction — …the creditor demands payment…",
                "[audit] GM: editor fixed 1/1 issue(s)",
                "[audit] ally_a: companion_narrator — narrates themselves",
                "[audit] ally_a: editor no better, kept original",
                "[timing] moderator=0.0s  beat=4.5s (1 GM + 1 companions)  tracker=1.0s  total=5.5s",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    metrics = eval_models.parse_debug(log)
    assert metrics["total_violations"] == 2
    assert metrics["violations"] == {"cliche_diction": 1, "companion_narrator": 1}
    assert metrics["editor_fixed"] == 1
    assert metrics["beats"] == [4.5]
