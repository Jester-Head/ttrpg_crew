"""Direct litellm chat and JSON-schema completions outside the CrewAI agent loop."""

from __future__ import annotations

from typing import Any

_SAMPLING_ATTRS = ("temperature", "top_p", "frequency_penalty", "presence_penalty", "timeout")


def chat_completion(llm: Any, messages: list[dict[str, str]], **extra: Any) -> Any:
    """Call litellm.completion using the model, endpoint, and sampling attrs from llm."""
    import litellm

    params: dict[str, Any] = {}
    for attr in _SAMPLING_ATTRS:
        value = getattr(llm, attr, None)
        if value is not None:
            params[attr] = value
    params.update(extra)
    return litellm.completion(
        model=getattr(llm, "model", None),
        api_base=getattr(llm, "base_url", None),
        api_key=getattr(llm, "api_key", None),
        messages=messages,
        **params,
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
