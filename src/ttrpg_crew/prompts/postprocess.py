"""Chat-message role normalization for local and hosted model templates."""

from __future__ import annotations

from typing import Literal, Sequence

PostProcessMode = Literal["none", "merge", "semi_strict", "strict"]

_VALID_MODES = frozenset({"none", "merge", "semi_strict", "strict"})
_SCENE_START_PLACEHOLDER = "[Scene begins]"
_CONTINUE_PLACEHOLDER = "[Continue]"


def _merge_adjacent(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    merged: list[dict[str, str]] = []
    for msg in messages:
        content = msg["content"].strip()
        if not content:
            continue
        role = msg["role"]
        if merged and merged[-1]["role"] == role:
            merged[-1]["content"] = merged[-1]["content"] + "\n\n" + content
        else:
            merged.append({"role": role, "content": content})
    return merged


def postprocess_messages(
    messages: Sequence[dict[str, str]],
    *,
    mode: str = "strict",
) -> list[dict[str, str]]:
    """Normalize message roles to satisfy provider and chat-template constraints."""
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown post-processing mode: {mode!r}")

    cleaned = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", "")).strip()}
        for m in messages
        if str(m.get("content", "")).strip()
    ]
    if not cleaned:
        return []

    if mode == "none":
        return cleaned

    if mode == "merge":
        return _merge_adjacent(cleaned)

    # semi_strict and strict: keep only leading system messages as system; fold later ones to user.
    normalized: list[dict[str, str]] = []
    seen_non_system = False
    for msg in cleaned:
        role = msg["role"]
        if role == "system" and seen_non_system:
            role = "user"
        elif role != "system":
            seen_non_system = True
        normalized.append({"role": role, "content": msg["content"]})

    merged = _merge_adjacent(normalized)
    if mode != "strict":
        return merged

    # Guarantee strict user/assistant alternation starting and ending on user after system.
    first_non_sys = next((i for i, m in enumerate(merged) if m["role"] != "system"), None)
    if first_non_sys is None:
        merged.append({"role": "user", "content": _SCENE_START_PLACEHOLDER})
    elif merged[first_non_sys]["role"] != "user":
        merged.insert(first_non_sys, {"role": "user", "content": _SCENE_START_PLACEHOLDER})
    if merged[-1]["role"] == "assistant":
        merged.append({"role": "user", "content": _CONTINUE_PLACEHOLDER})
    return merged
