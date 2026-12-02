"""Direct litellm chat, tool-calling, and JSON-schema completion helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import time
from typing import Any, Callable

_SAMPLING_ATTRS = (
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "timeout",
    "max_tokens",
    "reasoning_effort",
)

ToolHandler = Callable[..., str]


@dataclass(frozen=True)
class LLMConfig:
    """Model endpoint and sampling parameters passed to litellm.completion."""

    model: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    timeout: float | None = None
    max_tokens: int | None = None
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class CompletionResult:
    text: str
    secs: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_prompt_tokens: int | None = None
    tool_calls: int = 0


def chat_completion(llm: Any, messages: list[dict[str, Any]], **extra: Any) -> Any:
    """Call litellm.completion using the model, endpoint, and sampling attrs from llm."""
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    if hasattr(litellm, "suppress_debug_info"):
        litellm.suppress_debug_info = True

    params: dict[str, Any] = {}
    for attr in _SAMPLING_ATTRS:
        value = getattr(llm, attr, None)
        if value is not None:
            params[attr] = value
    params.update(extra)
    try:
        return litellm.completion(
            model=getattr(llm, "model", None),
            api_base=getattr(llm, "base_url", None),
            api_key=getattr(llm, "api_key", None),
            messages=messages,
            **params,
        )
    except Exception:
        if "reasoning_effort" not in params:
            raise
        fallback = {k: v for k, v in params.items() if k != "reasoning_effort"}
        return litellm.completion(
            model=getattr(llm, "model", None),
            api_base=getattr(llm, "base_url", None),
            api_key=getattr(llm, "api_key", None),
            messages=messages,
            **fallback,
        )


def _extract_usage(resp: Any) -> tuple[int, int, int]:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0, 0, 0
    pt = int(getattr(usage, "prompt_tokens", 0) or 0)
    ct = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "prompt_tokens_details", None)
    cached = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
    return pt, ct, cached


def _exec_tool_call(call: Any, handlers: dict[str, ToolHandler]) -> tuple[str, str]:
    call_id = str(getattr(call, "id", "") or "call_0")
    fn = getattr(call, "function", None)
    name = str(getattr(fn, "name", "") or "")
    raw_args = getattr(fn, "arguments", "") or "{}"
    handler = handlers.get(name)
    if handler is None:
        return call_id, f"Unknown tool: {name}"
    try:
        kwargs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
    except (ValueError, TypeError):
        kwargs = {}
    try:
        return call_id, str(handler(**kwargs))
    except Exception as exc:
        return call_id, f"Tool {name} failed: {exc}"


def run_completion(
    llm: Any,
    system: str,
    user: str,
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, ToolHandler] | None = None,
    max_tool_rounds: int = 2,
    prefill: str = "",
    debug: bool = False,
) -> CompletionResult:
    """Run a chat completion with optional native OpenAI-style tool-calling loop."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    start = time.perf_counter()
    total_pt = 0
    total_ct = 0
    total_cached = 0
    used_tools = 0
    active_tools = list(tools) if (tools and tool_handlers) else []

    if prefill and not active_tools:
        try:
            resp = chat_completion(llm, messages + [{"role": "assistant", "content": prefill}])
            content = (resp.choices[0].message.content or "").strip()
            if content:
                pt, ct, cached = _extract_usage(resp)
                return CompletionResult(
                    text=(prefill + content).strip(),
                    secs=time.perf_counter() - start,
                    prompt_tokens=pt or None,
                    completion_tokens=ct or None,
                    cached_prompt_tokens=cached or None,
                )
        except Exception:
            pass

    rounds = max(0, int(max_tool_rounds)) if active_tools else 0
    for step in range(rounds + 1):
        allow_tools = bool(active_tools) and step < rounds
        extra: dict[str, Any] = {"tools": active_tools, "tool_choice": "auto"} if allow_tools else {}
        try:
            resp = chat_completion(llm, messages, **extra)
        except Exception as exc:
            if allow_tools:
                if debug:
                    print(f"[llm] tool calling unsupported ({exc}); retrying without tools")
                active_tools = []
                resp = chat_completion(llm, messages)
            else:
                raise

        pt, ct, cached = _extract_usage(resp)
        total_pt += pt
        total_ct += ct
        total_cached += cached

        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if allow_tools and tool_calls and tool_handlers:
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": str(getattr(tc, "id", "") or f"call_{i}"),
                        "type": "function",
                        "function": {
                            "name": str(getattr(tc.function, "name", "")),
                            "arguments": str(getattr(tc.function, "arguments", "") or "{}"),
                        },
                    }
                    for i, tc in enumerate(tool_calls)
                ],
            }
            messages.append(assistant_msg)
            for tc in tool_calls:
                used_tools += 1
                call_id, output = _exec_tool_call(tc, tool_handlers)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": output,
                    }
                )
            continue

        text = (msg.content or "").strip()
        return CompletionResult(
            text=text,
            secs=time.perf_counter() - start,
            prompt_tokens=total_pt or None,
            completion_tokens=total_ct or None,
            cached_prompt_tokens=total_cached or None,
            tool_calls=used_tools,
        )

    return CompletionResult(
        text="",
        secs=time.perf_counter() - start,
        prompt_tokens=total_pt or None,
        completion_tokens=total_ct or None,
        cached_prompt_tokens=total_cached or None,
        tool_calls=used_tools,
    )


def json_completion(
    llm: Any, system: str, user: str, *, schema: dict[str, Any], name: str
) -> str:
    """Request JSON matching schema, falling back once to an unconstrained call."""
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": schema},
    }
    for extra in ({"response_format": response_format}, {}):
        try:
            resp = chat_completion(llm, messages, **extra)
            text = (resp.choices[0].message.content or "").strip()
        except Exception:
            continue
        if text:
            return text
    return ""
