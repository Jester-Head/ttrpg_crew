"""Pydantic schemas for structured LLM outputs (scene tracker and moderator)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


def _item_text(item: object) -> str:
    if isinstance(item, dict):
        return ": ".join(str(v) for v in item.values() if v)
    return str(item)


class SceneUpdate(BaseModel):
    location: str = ""
    location_changed: bool = False
    objective: str = ""
    objective_changed: bool = False
    summary: str = ""
    suggested_actions: list[str] = Field(default_factory=list)
    new_facts: list[str] = Field(default_factory=list)
    resolved_facts: list[str] = Field(default_factory=list)
    npcs: list[str] = Field(default_factory=list)

    @field_validator("suggested_actions", "new_facts", "resolved_facts", "npcs", mode="before")
    @classmethod
    def _as_string_list(cls, value):
        # Coerce null, single strings, or dicts from small models instead of dropping the update.
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [_item_text(item) for item in value if item is not None]
        return value

    @field_validator("location", "objective", "summary", mode="before")
    @classmethod
    def _as_string(cls, value):
        return "" if value is None else value


class ModeratorSelection(BaseModel):
    selected_speakers: list[str] = Field(default_factory=list)
    gm_should_frame_first: bool = True
    gm_intent: str = "Frame the next beat naturally."
    reasoning: str = ""
    spotlight_notes: dict = Field(default_factory=dict)
