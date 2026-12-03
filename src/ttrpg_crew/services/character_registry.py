"""Load companion profiles from YAML and build per-character prompt variables."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ttrpg_crew.services.knowledge import _campaign_override_dir


CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def load_character_profiles(path: Path | None = None) -> dict[str, dict[str, Any]]:
    if path is None:
        override_dir = _campaign_override_dir()
        candidate = override_dir / "characters.yaml" if override_dir is not None else None
        path = candidate if (candidate is not None and candidate.is_file()) else CONFIG_DIR / "characters.yaml"

    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")

    characters = data.get("characters", {})

    if not isinstance(characters, dict):
        raise ValueError(f"Expected 'characters' mapping in {path}")

    return {
        character_id: profile
        for character_id, profile in characters.items()
        if isinstance(profile, dict) and profile.get("enabled", True)
    }


def build_character_prompt_vars(
    *,
    character_id: str,
    character_profile: dict[str, Any],
    common_vars: dict[str, Any],
    character_state: Any | None = None,
) -> dict[str, Any]:
    """Merge static profile, shared beat vars, and live character state for prompt templates."""
    state_vars: dict[str, Any] = {}

    if character_state is not None:
        state_vars = {
            "recent_turns": getattr(character_state, "recent_turns", 0),
            "total_turns": getattr(character_state, "total_turns", 0),
            "conditions": getattr(character_state, "conditions", []),
            "unresolved_hooks": getattr(character_state, "unresolved_hooks", []),
        }

    character_name = (
        getattr(character_state, "name", None)
        or character_profile.get("name")
        or character_id
    )

    return {
        **common_vars,
        **character_profile,
        **state_vars,
        "character_id": character_id,
        "character_name": character_name,
        # Required by StrictUndefined templates even when a character defines no examples.
        "examples": character_profile.get("examples", []),
    }


def build_all_character_prompt_vars(
    *,
    character_profiles: dict[str, dict[str, Any]],
    common_vars: dict[str, Any],
    game_state: Any,
) -> dict[str, dict[str, Any]]:
    result = {}
    protagonist_name = str(common_vars.get("protagonist_name") or "").strip()

    for character_id, profile in character_profiles.items():
        character_state = game_state.characters.get(character_id)

        result[character_id] = build_character_prompt_vars(
            character_id=character_id,
            character_profile=profile,
            common_vars=common_vars,
            character_state=character_state,
        )

    # Exclude each companion from its own party_members list to avoid third-person self-references.
    for character_id, prompt_vars in result.items():
        others = [
            str(other_vars["character_name"])
            for other_id, other_vars in result.items()
            if other_id != character_id
        ]
        roster = ([protagonist_name] if protagonist_name else []) + others
        prompt_vars["party_members"] = ", ".join(roster)

    return result
