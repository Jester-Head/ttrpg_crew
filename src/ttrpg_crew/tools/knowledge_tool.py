"""Native tool definition and handler for querying the local rules and knowledge index."""

from __future__ import annotations

from typing import Any

from ttrpg_crew.services.knowledge import search_knowledge

SEARCH_WORLD_KNOWLEDGE_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_world_knowledge",
        "description": (
            "Look up D&D 5e SRD rules or indexed world knowledge. "
            "Pass a short natural-language query about a rule, spell, condition, or setting detail."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Short natural-language search query.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def search_world_knowledge(query: str) -> str:
    """Look up indexed D&D rules or world knowledge excerpts for a query."""
    try:
        return search_knowledge(query)
    except Exception as exc:
        return f"World knowledge lookup failed: {exc}"


KNOWLEDGE_TOOL_HANDLERS = {"search_world_knowledge": search_world_knowledge}
