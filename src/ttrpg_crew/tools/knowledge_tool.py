"""CrewAI tool wrapper for querying the local lore and SRD index."""

from __future__ import annotations

from crewai.tools import tool

from ttrpg_crew.services.knowledge import search_knowledge


@tool("Search World Knowledge")
def search_world_knowledge(query: str) -> str:
    """Look up Gloamvere City lore or D&D rules.

    Pass a short natural-language query about a faction, location, NPC, rule,
    or the memory economy. Returns matching reference excerpts.
    """
    try:
        return search_knowledge(query)
    except Exception as exc:
        return f"World knowledge lookup failed: {exc}"
