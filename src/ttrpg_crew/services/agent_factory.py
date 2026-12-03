"""Lightweight role/goal/backstory profile loader for GM, companions, manager, and editor."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from ttrpg_crew.prompts.prompt_loader import load_agent_config
from ttrpg_crew.services.llm_call import ToolHandler

AgentType = Literal["gm", "companion", "manager", "editor"]

_AGENT_FILES: dict[AgentType, str] = {
    "gm": "gm_agent.yaml",
    "companion": "companion_agent.yaml",
    "manager": "manager_agent.yaml",
    "editor": "editor_agent.yaml",
}


def format_system_prompt(agent: Any) -> str:
    """Combine role, goal, and backstory from an AgentProfile or duck-typed stub."""
    if isinstance(agent, AgentProfile):
        role, goal, backstory = agent.role, agent.goal, agent.backstory
    elif hasattr(agent, "format_system_prompt"):
        return str(agent.format_system_prompt())
    else:
        role = getattr(agent, "role", "") or ""
        goal = getattr(agent, "goal", "") or ""
        backstory = getattr(agent, "backstory", "") or ""
    return "\n\n".join(
        part
        for part in (
            role.strip(),
            ("Your goal: " + goal.strip()) if goal.strip() else "",
            backstory.strip(),
        )
        if part
    )


@dataclass(frozen=True)
class AgentProfile:
    """Rendered persona prompt and optional tool bindings for one role."""

    role: str
    goal: str
    backstory: str
    tools: tuple[dict[str, Any], ...] = ()
    tool_handlers: dict[str, ToolHandler] = field(default_factory=dict)

    def format_system_prompt(self) -> str:
        return format_system_prompt(self)


def build_agent(
    agent_type: AgentType,
    variables: dict[str, Any],
    *,
    tier: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, ToolHandler] | None = None,
) -> AgentProfile:
    """Load and render one agent's YAML profile into an AgentProfile."""
    agent_file = _AGENT_FILES[agent_type]
    config = load_agent_config(agent_file, variables, tier=tier)
    return AgentProfile(
        role=config["role"],
        goal=config["goal"],
        backstory=config["backstory"],
        tools=tuple(tools or ()),
        tool_handlers=dict(tool_handlers or {}),
    )
