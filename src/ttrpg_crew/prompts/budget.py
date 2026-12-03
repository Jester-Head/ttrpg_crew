"""Token estimation and context-window budgeting for prompt assembly."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Callable

from ttrpg_crew.config_loader import config_section

_MESSAGE_OVERHEAD_TOKENS = 4
_CHARS_PER_TOKEN = 3.5


@dataclass(frozen=True)
class ContextBudgetConfig:
    """Context-window limits and bucket caps loaded from models.yaml."""

    max_context_tokens: int = 16384
    response_reserve_tokens: int = 1024
    safety_pad_tokens: int = 128
    lore_budget_pct: float = 0.20
    lore_budget_cap_tokens: int = 2000
    min_history_tokens: int = 2048
    post_processing: str = "strict"

    @property
    def available_prompt_tokens(self) -> int:
        return max(
            0,
            self.max_context_tokens - self.response_reserve_tokens - self.safety_pad_tokens,
        )


def load_context_budget_config() -> ContextBudgetConfig:
    """Read context budget settings from models.yaml with safe fallbacks."""
    raw = config_section("context")
    defaults = ContextBudgetConfig()

    def _int(key: str, default: int, *, minimum: int = 0) -> int:
        try:
            return max(minimum, int(raw.get(key, default)))
        except (TypeError, ValueError):
            return default

    def _float(key: str, default: float) -> float:
        try:
            val = float(raw.get(key, default))
            return max(0.0, min(1.0, val))
        except (TypeError, ValueError):
            return default

    mode = str(raw.get("post_processing", defaults.post_processing)).strip().lower()
    if mode not in ("none", "merge", "semi_strict", "strict"):
        mode = defaults.post_processing

    return ContextBudgetConfig(
        max_context_tokens=_int("max_context_tokens", defaults.max_context_tokens, minimum=1024),
        response_reserve_tokens=_int(
            "response_reserve_tokens", defaults.response_reserve_tokens, minimum=128
        ),
        safety_pad_tokens=_int("safety_pad_tokens", defaults.safety_pad_tokens, minimum=0),
        lore_budget_pct=_float("lore_budget_pct", defaults.lore_budget_pct),
        lore_budget_cap_tokens=_int(
            "lore_budget_cap_tokens", defaults.lore_budget_cap_tokens, minimum=0
        ),
        min_history_tokens=_int("min_history_tokens", defaults.min_history_tokens, minimum=0),
        post_processing=mode,
    )


class TokenCounter:
    """Cached token counter using a conservative char-ratio heuristic or custom tokenizer."""

    def __init__(self, count_fn: Callable[[str], int] | None = None) -> None:
        self._count_fn = count_fn
        self._cache: dict[tuple[int, bytes], int] = {}

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        if self._count_fn is None:
            return math.ceil(len(text) / _CHARS_PER_TOKEN)
        key = (len(text), hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest())
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        tokens = max(0, int(self._count_fn(text)))
        if len(self._cache) >= 4096:
            self._cache.clear()
        self._cache[key] = tokens
        return tokens

    def count_message(self, content: str) -> int:
        if not content:
            return 0
        return self.count_text(content) + _MESSAGE_OVERHEAD_TOKENS


@dataclass(frozen=True)
class PromptItemization:
    """Per-bucket token breakdown for one assembled prompt."""

    role_label: str
    total: int
    available: int
    reserve: int
    prefix: int = 0
    scene: int = 0
    lore: int = 0
    lore_included: int = 0
    lore_total: int = 0
    history: int = 0
    history_turns: int = 0
    tail: int = 0

    def format_log(self) -> str:
        return (
            f"[budget] {self.role_label} total={self.total}/{self.available} "
            f"(prefix={self.prefix} scene={self.scene} "
            f"lore={self.lore}[{self.lore_included}/{self.lore_total}] "
            f"history={self.history}[{self.history_turns} turns] "
            f"tail={self.tail} reserve={self.reserve})"
        )


class BudgetAllocator:
    """Computes per-bucket token limits for lore and history packing."""

    def __init__(self, config: ContextBudgetConfig | None = None) -> None:
        self.config = config or load_context_budget_config()

    @property
    def available(self) -> int:
        return self.config.available_prompt_tokens

    def lore_budget(self, pinned_tokens: int) -> int:
        pct_cap = int(self.config.max_context_tokens * self.config.lore_budget_pct)
        hard_cap = self.config.lore_budget_cap_tokens
        base_cap = min(pct_cap, hard_cap) if hard_cap > 0 else pct_cap
        remaining_for_lore = max(0, self.available - pinned_tokens - self.config.min_history_tokens)
        return max(0, min(base_cap, remaining_for_lore))

    def history_budget(self, pinned_tokens: int, used_lore_tokens: int) -> int:
        return max(0, self.available - pinned_tokens - used_lore_tokens)
