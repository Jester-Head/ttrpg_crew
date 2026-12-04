"""Direct litellm chat, tool-calling, and JSON-schema completion helpers."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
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

MAX_TOOL_CALLS_PER_ROUND = 3
MAX_TOOL_OUTPUT_CHARS = 4000

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.S | re.I)


def strip_thinking(text: str) -> str:
    """Remove leaked <think>...</think> or leading ...</think> reasoning blocks."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in cleaned.lower():
        parts = re.split(r"</think>\s*", cleaned, flags=re.I)
        tail = parts[-1].strip()
        if tail:
            return tail
        return re.sub(r"</?think>", "", cleaned, flags=re.I).strip()
    return cleaned.strip()


def _is_unsupported_param_error(exc: Exception) -> bool:
    """Return True when exc looks like a rejected request parameter rather than a transient failure."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return False
    mro_names = " ".join(cls.__name__.lower() for cls in type(exc).__mro__)
    if any(tok in mro_names for tok in ("timeout", "connection", "ratelimit", "serviceunavailable", "authentication")):
        return False
    if any(tok in mro_names for tok in ("badrequest", "unsupportedparams", "unprocessableentity")):
        return True
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (400, 422)
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "unsupported",
            "unknown parameter",
            "unrecognized",
            "extra_forbidden",
            "invalid_request_error",
            "not supported",
            "unexpected keyword",
        )
    )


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
    except Exception as exc:
        if "reasoning_effort" not in params or not _is_unsupported_param_error(exc):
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


def _exec_tool_call(
    call: Any,
    handlers: dict[str, ToolHandler],
    *,
    call_id: str | None = None,
    max_output_chars: int = MAX_TOOL_OUTPUT_CHARS,
) -> tuple[str, str]:
    resolved_id = call_id if call_id is not None else str(getattr(call, "id", "") or "call_0")
    fn = getattr(call, "function", None)
    name = str(getattr(fn, "name", "") or "")
    raw_args = getattr(fn, "arguments", "") or "{}"
    handler = handlers.get(name)
    if handler is None:
        return resolved_id, f"Unknown tool: {name}"
    try:
        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except (ValueError, TypeError):
        parsed = {}
    kwargs = parsed if isinstance(parsed, dict) else {}
    try:
        text = str(handler(**kwargs))
    except Exception as exc:
        return resolved_id, f"Tool {name} failed: {exc}"
    if max_output_chars > 0 and len(text) > max_output_chars:
        text = text[:max_output_chars] + "... [truncated]"
    return resolved_id, text


def run_completion(
    llm: Any,
    system: str = "",
    user: str = "",
    *,
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, ToolHandler] | None = None,
    max_tool_rounds: int = 2,
    debug: bool = False,
) -> CompletionResult:
    """Run a chat completion with optional native OpenAI-style tool-calling loop."""
    if messages is not None:
        chat_messages: list[dict[str, Any]] = [dict(m) for m in messages]
    else:
        chat_messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    start = time.perf_counter()
    total_pt = 0
    total_ct = 0
    total_cached = 0
    used_tools = 0
    active_tools = list(tools) if (tools and tool_handlers) else []

    rounds = max(0, int(max_tool_rounds)) if active_tools else 0
    for step in range(rounds + 1):
        allow_tools = bool(active_tools) and step < rounds
        extra: dict[str, Any] = {"tools": active_tools, "tool_choice": "auto"} if allow_tools else {}
        try:
            resp = chat_completion(llm, chat_messages, **extra)
        except Exception as exc:
            if allow_tools and _is_unsupported_param_error(exc):
                if debug:
                    print(f"[llm] tool calling unsupported ({exc}); retrying without tools")
                active_tools = []
                resp = chat_completion(llm, chat_messages)
            else:
                raise

        pt, ct, cached = _extract_usage(resp)
        total_pt += pt
        total_ct += ct
        total_cached += cached

        msg = resp.choices[0].message
        raw_tool_calls = getattr(msg, "tool_calls", None) or []
        tool_calls = list(raw_tool_calls)[:MAX_TOOL_CALLS_PER_ROUND]
        if allow_tools and tool_calls and tool_handlers:
            resolved_ids = [
                str(getattr(tc, "id", "") or f"call_{i}")
                for i, tc in enumerate(tool_calls)
            ]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": str(getattr(getattr(tc, "function", None), "name", "") or ""),
                            "arguments": str(getattr(getattr(tc, "function", None), "arguments", "") or "{}"),
                        },
                    }
                    for call_id, tc in zip(resolved_ids, tool_calls)
                ],
            }
            chat_messages.append(assistant_msg)
            for call_id, tc in zip(resolved_ids, tool_calls):
                used_tools += 1
                _, output = _exec_tool_call(tc, tool_handlers, call_id=call_id)
                chat_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": output,
                    }
                )
            continue

        text = strip_thinking(msg.content or "")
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
            text = strip_thinking(resp.choices[0].message.content or "")
        except Exception as exc:
            if extra and _is_unsupported_param_error(exc):
                continue
            return ""
        if text:
            return text
    return ""


def text_completion(
    llm: Any,
    prompt: str,
    *,
    max_tokens: int | None = None,
    stop: list[str] | None = None,
) -> CompletionResult:
    """Call OpenAI-compatible /v1/completions for base/non-chat models."""
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    if hasattr(litellm, "suppress_debug_info"):
        litellm.suppress_debug_info = True

    params: dict[str, Any] = {}
    for attr in ("temperature", "top_p", "frequency_penalty", "presence_penalty", "timeout"):
        value = getattr(llm, attr, None)
        if value is not None:
            params[attr] = value
    resolved_max = max_tokens if max_tokens is not None else getattr(llm, "max_tokens", None)
    if resolved_max is not None:
        params["max_tokens"] = int(resolved_max)
    if stop:
        params["stop"] = list(stop)

    start = time.perf_counter()
    resp = litellm.text_completion(
        model=getattr(llm, "model", None),
        api_base=getattr(llm, "base_url", None),
        api_key=getattr(llm, "api_key", None),
        prompt=prompt,
        **params,
    )
    pt, ct, cached = _extract_usage(resp)
    choice = resp.choices[0]
    raw = getattr(choice, "text", None)
    if raw is None and isinstance(choice, dict):
        raw = choice.get("text", "")
    return CompletionResult(
        text=strip_thinking(str(raw or "")),
        secs=time.perf_counter() - start,
        prompt_tokens=pt or None,
        completion_tokens=ct or None,
        cached_prompt_tokens=cached or None,
    )
