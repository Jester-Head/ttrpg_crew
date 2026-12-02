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


@dataclass(frozen=True)
class AgentProfile:
    """Rendered persona prompt and optional tool bindings for one role."""

    role: str
    goal: str
    backstory: str
    llm: Any = None
    tools: tuple[dict[str, Any], ...] = ()
    tool_handlers: dict[str, ToolHandler] = field(default_factory=dict)

    def format_system_prompt(self) -> str:
        return "\n\n".join(
            part
            for part in (
                (self.role or "").strip(),
                ("Your goal: " + self.goal.strip()) if (self.goal or "").strip() else "",
                (self.backstory or "").strip(),
            )
            if part
        )


def build_agent(
    agent_type: AgentType,
    variables: dict[str, Any],
    *,
    tier: str | None = None,
    llm: Any = None,
    verbose: bool = True,
    allow_delegation: bool = False,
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
        llm=llm,
        tools=tuple(tools or ()),
        tool_handlers=dict(tool_handlers or {}),
    )
