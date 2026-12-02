"""Direct chat-completion path for companion turns (bypasses CrewAI agent wrapper)."""

from __future__ import annotations

import time
from typing import Any

from ttrpg_crew.prompts.directives import directive
from ttrpg_crew.prompts.prompt_loader import load_task_for_game_state
from ttrpg_crew.services.llm_call import chat_completion


def companion_messages(
    *,
    agent: Any,
    merged_vars: dict[str, Any],
    game_state_name: str,
    tier: str | None,
    said_so_far: list[str],
) -> tuple[str, str, str]:
    """Build (system, user, display_name) for one direct companion completion."""
    name = str(merged_vars.get("character_name", "the companion"))

    cfg = load_task_for_game_state("companion", merged_vars, game_state_name, tier=tier)

    system = "\n\n".join(
        part
        for part in (
            (agent.role or "").strip(),
            ("Your goal: " + agent.goal.strip()) if (agent.goal or "").strip() else "",
            (agent.backstory or "").strip(),
        )
        if part
    )

    user_parts: list[str] = []
    if said_so_far:
        user_parts.append(directive("said_so_far") + "\n" + "\n".join(said_so_far))
    user_parts.append(cfg["description"].strip())
    if (cfg.get("expected_output") or "").strip():
        user_parts.append("Output: " + cfg["expected_output"].strip())
    user_parts.append(directive("respond_now", name=name))
    return system, "\n\n".join(user_parts), name


def companion_call(
    llm: Any, system: str, user: str, *, prefill: str = "", debug: bool = False
) -> tuple[str, float, Any, Any]:
    """Run one companion chat completion and return (text, secs, prompt_tokens, completion_tokens)."""
    base_messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    start = time.perf_counter()
    text, prompt_tokens, completion_tokens = "", None, None

    def _call(messages):
        return chat_completion(llm, messages)

    try:
        resp = None
        if prefill:
            try:
                resp = _call(base_messages + [{"role": "assistant", "content": prefill}])
                if not (resp.choices[0].message.content or "").strip():
                    resp = None
            except Exception:
                resp = None
        if resp is None:
            prefill = ""
            resp = _call(base_messages)
        text = (prefill + (resp.choices[0].message.content or "")).strip()
        usage = getattr(resp, "usage", None)
        prompt_tokens = getattr(usage, "prompt_tokens", None)
        completion_tokens = getattr(usage, "completion_tokens", None)
    except Exception as exc:
        if debug:
            print(f"[direct] litellm.completion failed ({exc}); using llm.call")
        text = str(llm.call(base_messages)).strip()
    return text, time.perf_counter() - start, prompt_tokens, completion_tokens
