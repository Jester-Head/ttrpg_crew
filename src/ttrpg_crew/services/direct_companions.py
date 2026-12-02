"""Direct chat-completion prompt builder and runner for companion turns."""

from __future__ import annotations

from typing import Any

from ttrpg_crew.prompts.directives import directive
from ttrpg_crew.prompts.prompt_loader import load_task_for_game_state
from ttrpg_crew.services.llm_call import run_completion


def companion_messages(
    *,
    agent: Any,
    merged_vars: dict[str, Any],
    game_state_name: str,
    tier: str | None,
    said_so_far: list[str],
) -> tuple[str, str, str]:
    """Build (system, user, display_name) for one direct companion completion.

    Places `said_so_far` and `beat_directives` at the end of the user prompt
    (after `recent_story`) so local models answer the current beat's question
    or action while reacting to the GM and prior companions.
    """
    name = str(merged_vars.get("character_name", "the companion"))
    directives_text = str(merged_vars.get("beat_directives") or "").strip()
    render_vars = {**merged_vars, "beat_directives": ""}
    cfg = load_task_for_game_state("companion", render_vars, game_state_name, tier=tier)

    if hasattr(agent, "format_system_prompt"):
        system = agent.format_system_prompt()
    else:
        system = "\n\n".join(
            part
            for part in (
                (getattr(agent, "role", "") or "").strip(),
                (
                    "Your goal: " + getattr(agent, "goal", "").strip()
                    if (getattr(agent, "goal", "") or "").strip()
                    else ""
                ),
                (getattr(agent, "backstory", "") or "").strip(),
            )
            if part
        )

    user_parts: list[str] = [cfg["description"].strip()]
    if (cfg.get("expected_output") or "").strip():
        user_parts.append("Output: " + cfg["expected_output"].strip())
    if said_so_far:
        user_parts.append(directive("said_so_far") + "\n" + "\n".join(said_so_far))
    if directives_text:
        user_parts.append(directives_text)
    user_parts.append(directive("respond_now", name=name))
    return system, "\n\n".join(user_parts), name


def companion_call(
    llm: Any, system: str, user: str, *, prefill: str = "", debug: bool = False
) -> tuple[str, float, Any, Any]:
    """Run one companion chat completion and return (text, secs, prompt_tokens, completion_tokens)."""
    res = run_completion(llm, system, user, prefill=prefill, debug=debug)
    return res.text, res.secs, res.prompt_tokens, res.completion_tokens
