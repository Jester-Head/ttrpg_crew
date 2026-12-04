"""Direct chat-completion prompt builder and runner for companion turns."""

from __future__ import annotations

from typing import Any, Sequence

from ttrpg_crew.prompts.assembler import (
    AssembledPrompt,
    HistoryTurn,
    LoreItem,
    PromptBlock,
    assemble_prompt,
)
from ttrpg_crew.prompts.budget import ContextBudgetConfig, TokenCounter
from ttrpg_crew.prompts.directives import directive
from ttrpg_crew.prompts.prompt_loader import load_task_sections_for_game_state
from ttrpg_crew.services.agent_factory import format_system_prompt
from ttrpg_crew.services.llm_call import run_completion


def companion_prompt(
    *,
    agent: Any,
    merged_vars: dict[str, Any],
    game_state_name: str,
    tier: str | None,
    said_so_far: list[str],
    history_turns: Sequence[HistoryTurn] = (),
    lore_items: Sequence[LoreItem] = (),
    budget_config: ContextBudgetConfig | None = None,
    counter: TokenCounter | None = None,
    role_label: str = "companion",
) -> tuple[AssembledPrompt, str]:
    """Assemble a four-zone, token-budgeted multi-turn prompt for one companion."""
    name = str(merged_vars.get("character_name", "the companion"))
    directives_text = str(merged_vars.get("beat_directives") or "").strip()
    scene_memory = str(merged_vars.get("scene_memory") or "").strip()
    public_cast = str(merged_vars.get("public_cast") or "").strip()

    render_vars = {
        **merged_vars,
        "beat_directives": "",
        "recent_story": "" if history_turns else str(merged_vars.get("recent_story") or ""),
    }
    sections = load_task_sections_for_game_state(
        "companion", render_vars, game_state_name, tier=tier
    )

    prefix_blocks = [
        PromptBlock(role="system", content=format_system_prompt(agent), bucket="prefix"),
        PromptBlock(role="system", content=sections["static_rules"], bucket="prefix"),
    ]
    scene_blocks: list[PromptBlock] = []
    if public_cast:
        scene_blocks.append(
            PromptBlock(
                role="system",
                content=f"Known local figures (stay consistent with these facts):\n{public_cast}",
                bucket="scene",
            )
        )
    injections: list[PromptBlock] = []
    if scene_memory:
        injections.append(
            PromptBlock(
                role="system",
                content=f"[Scene memory]\n{scene_memory}",
                bucket="injection",
                depth=1,
                order=10,
            )
        )

    tail_parts: list[str] = []
    if sections["task_body"]:
        tail_parts.append(sections["task_body"])
    if sections["expected_output"]:
        tail_parts.append("Output: " + sections["expected_output"])
    if said_so_far:
        tail_parts.append(directive("said_so_far") + "\n" + "\n".join(said_so_far))
    if directives_text:
        tail_parts.append(directives_text)
    tail_parts.append(directive("respond_now", name=name))

    assembled = assemble_prompt(
        prefix_blocks=prefix_blocks,
        scene_blocks=scene_blocks,
        history=history_turns,
        tail_blocks=[PromptBlock(role="user", content="\n\n".join(tail_parts), bucket="tail")],
        injections=injections,
        lore_items=lore_items,
        budget_config=budget_config,
        counter=counter,
        role_label=role_label,
    )
    return assembled, name


def companion_call(
    llm: Any,
    system: str = "",
    user: str = "",
    *,
    messages: list[dict[str, str]] | None = None,
    debug: bool = False,
) -> tuple[str, float, Any, Any]:
    """Run one companion chat completion and return (text, secs, prompt_tokens, completion_tokens)."""
    res = run_completion(llm, system, user, messages=messages, debug=debug)
    return res.text, res.secs, res.prompt_tokens, res.completion_tokens
