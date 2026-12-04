"""Deterministic companion speaker selection and advisory moderator weights."""

from __future__ import annotations

from functools import lru_cache
import re
from typing import Any

from ttrpg_crew.config_loader import config_section
from ttrpg_crew.game.schemas import ModeratorSelection

_DEFAULT_WEIGHTS = {
    "talkativeness": 0.30,
    "expertise": 0.40,
    "trigger": 0.30,
    "silence": 0.20,
}
_DEFAULT_RECENT_PENALTY = 0.30
_DEFAULT_SELECT_THRESHOLD = 0.45
_DEFAULT_MAX_SPEAKERS = 2


def _selection_config() -> dict[str, Any]:
    cfg = config_section("speaker_selection")
    weights = dict(_DEFAULT_WEIGHTS)
    raw_weights = cfg.get("weights")
    if isinstance(raw_weights, dict):
        for key in weights:
            if key in raw_weights:
                try:
                    weights[key] = float(raw_weights[key])
                except (TypeError, ValueError):
                    pass

    def _num(key, default, cast):
        try:
            return cast(cfg[key]) if key in cfg else default
        except (TypeError, ValueError):
            return default

    return {
        "weights": weights,
        "recent_penalty": _num("recent_penalty", _DEFAULT_RECENT_PENALTY, float),
        "select_threshold": _num("select_threshold", _DEFAULT_SELECT_THRESHOLD, float),
        "max_speakers": _num("max_speakers", _DEFAULT_MAX_SPEAKERS, int),
    }


_SITUATION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "combat": ("attack", "fight", "blade", "strike", "enemy", "guard", "ambush", "draw", "shoot", "flee"),
    "social": ("talk", "persuade", "convince", "noble", "reputation", "plead", "lie", "charm", "weep", "comfort", "beg"),
    "investigation": ("search", "examine", "look", "inspect", "study", "clue", "trace", "lock", "pick", "sneak", "hide", "steal", "vault", "quiet"),
    "negotiation": ("deal", "bargain", "price", "pay", "trade", "offer", "debt", "owe", "coin", "mark", "marks", "pawn", "rent"),
    "moral_dilemma": ("choice", "decide", "spare", "betray", "sacrifice", "refuse", "grief", "mercy", "help", "save", "suffer"),
    "memory": (
        "memory", "wash", "moment", "face", "dross", "vial", "extract", "refine",
        "assay", "slide", "faded", "lapsed", "hollowed", "dreg", "keeping box",
        "graft", "stalk", "fray", "render", "rendering",
    ),
    "supernatural": (
        "veil", "spirit", "temper", "despair", "rage", "bliss", "terror",
        "thin spot", "drift", "rite", "ward", "consonance", "mnemonics", "bone",
    ),
}


@lru_cache(maxsize=None)
def _keyword_pattern(keywords: tuple[str, ...]) -> re.Pattern[str] | None:
    cleaned = tuple(kw.strip() for kw in keywords if kw and kw.strip())
    if not cleaned:
        return None
    # Leading word boundary prevents mid-word hits such as "owe" in "followed".
    alternation = "|".join(re.escape(kw) for kw in cleaned)
    return re.compile(rf"\b(?:{alternation})(?:s|es|d|ed|ing)?\b", re.IGNORECASE)


_SITUATION_RES: dict[str, re.Pattern[str] | None] = {
    situation: _keyword_pattern(keywords)
    for situation, keywords in _SITUATION_KEYWORDS.items()
}


def _selection_meta(profile: dict[str, Any]) -> dict[str, Any]:
    sel = profile.get("selection") or {}
    return {
        "talkativeness": float(sel.get("talkativeness", 0.5)),
        "expertise": [str(e).lower() for e in (sel.get("expertise") or [])],
        "triggers": tuple(str(t).lower() for t in (sel.get("triggers") or [])),
    }


def detect_situations(text: str) -> set[str]:
    """Return situation tags implied by keywords in text."""
    return {
        situation
        for situation, pattern in _SITUATION_RES.items()
        if pattern and pattern.search(text)
    }


def find_direct_address(
    character_profiles: dict[str, dict[str, Any]],
    available_speakers: list[str],
    player_lower: str,
) -> tuple[str, str] | None:
    """Return (speaker_id, display_name) if the player named an available companion."""
    for cid in available_speakers:
        name = str(character_profiles.get(cid, {}).get("name") or cid)
        first = name.split()[0].lower()
        if first and re.search(rf"\b{re.escape(first)}\b", player_lower):
            return cid, name
    return None


def _score_companion(
    meta: dict[str, Any],
    recent_turns: int,
    text: str,
    situations: set[str],
    weights: dict[str, float],
    recent_penalty: float,
) -> float:
    score = meta["talkativeness"] * weights["talkativeness"]
    if situations & set(meta["expertise"]):
        score += weights["expertise"]
    trigger_pattern = _keyword_pattern(tuple(meta["triggers"]))
    if trigger_pattern and trigger_pattern.search(text):
        score += weights["trigger"]
    if recent_turns <= 0:
        score += weights["silence"]
    elif recent_turns >= 2:
        score -= recent_penalty
    return max(0.0, score)


_OPENING_STATES = {"opening", "opening_scene", "session_start", "session_resume", "recap"}
_BANTER_STATES = {"banter", "downtime", "camp"}


def select_speakers(
    *,
    character_profiles: dict[str, dict[str, Any]],
    game_state: Any,
    player_input: str,
    recent_story: str,
    available_speakers: list[str],
    scene_type: str,
    protagonist_name: str = "Player",
) -> ModeratorSelection:
    """Select which companions speak this beat without an LLM call."""
    if scene_type in _OPENING_STATES:
        return ModeratorSelection(
            selected_speakers=[],
            gm_should_frame_first=True,
            gm_intent="Set the scene and let the player act first.",
        )

    player_lower = player_input.lower()

    if scene_type in _BANTER_STATES:
        cfg = _selection_config()
        addressed = find_direct_address(character_profiles, available_speakers, player_lower)
        chosen: list[str] = []
        if addressed:
            chosen.append(addressed[0])
        weights = cfg["weights"]
        recent_penalty = cfg["recent_penalty"]
        text = f"{player_lower}\n{recent_story[-600:].lower()}"
        situations = detect_situations(text)
        remaining = [cid for cid in available_speakers if cid not in chosen]
        scored = [
            (
                cid,
                _score_companion(
                    _selection_meta(character_profiles.get(cid, {})),
                    getattr(game_state.characters.get(cid), "recent_turns", 0),
                    text,
                    situations,
                    weights,
                    recent_penalty,
                ),
            )
            for cid in remaining
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        for cid, _ in scored:
            if len(chosen) >= cfg["max_speakers"]:
                break
            chosen.append(cid)
        return ModeratorSelection(
            selected_speakers=chosen,
            gm_should_frame_first=False,
            gm_intent="Party banter — companions talk among themselves and with the player.",
        )

    addressed = find_direct_address(character_profiles, available_speakers, player_lower)
    if addressed:
        cid, name = addressed
        return ModeratorSelection(
            selected_speakers=[cid],
            gm_should_frame_first=False,
            gm_intent=f"{name} answers the player directly.",
        )

    cfg = _selection_config()
    weights = cfg["weights"]
    recent_penalty = cfg["recent_penalty"]

    text = f"{player_lower}\n{recent_story[-600:].lower()}"
    situations = detect_situations(text)

    scored: list[tuple[str, float]] = []
    for cid in available_speakers:
        meta = _selection_meta(character_profiles.get(cid, {}))
        state = game_state.characters.get(cid)
        recent_turns = getattr(state, "recent_turns", 0) if state else 0
        scored.append(
            (cid, _score_companion(meta, recent_turns, text, situations, weights, recent_penalty))
        )

    scored.sort(key=lambda pair: pair[1], reverse=True)
    chosen = [cid for cid, score in scored if score >= cfg["select_threshold"]][: cfg["max_speakers"]]

    if not chosen and player_input.strip() and scored:
        chosen = [scored[0][0]]

    return ModeratorSelection(
        selected_speakers=chosen,
        gm_should_frame_first=True,
        gm_intent="React to the player's action and move the scene forward.",
    )


def calculate_soft_speaker_weights(game_state, transcript: str, available_speakers: list[str]) -> dict:
    """Compute advisory spotlight scores for the optional LLM moderator."""
    weights = {}

    for speaker_id in available_speakers:
        character = game_state.characters.get(speaker_id)
        recent_turns = getattr(character, "recent_turns", 0) if character else 0
        total_turns = getattr(character, "total_turns", 0) if character else 0

        spotlight_need = max(0.0, 1.0 - recent_turns * 0.25)
        recent_dominance_penalty = min(1.0, recent_turns * 0.30)
        scene_relevance = 0.50

        overall_score = (
            spotlight_need * 0.35
            + scene_relevance * 0.45
            - recent_dominance_penalty * 0.20
        )

        weights[speaker_id] = {
            "overall_score": round(overall_score, 3),
            "spotlight_need": round(spotlight_need, 3),
            "scene_relevance": round(scene_relevance, 3),
            "recent_dominance_penalty": round(recent_dominance_penalty, 3),
            "recent_turns": recent_turns,
            "total_turns": total_turns,
            "reasons": [
                f"Recent turns: {recent_turns}",
                f"Total turns: {total_turns}",
            ],
        }

    return weights
