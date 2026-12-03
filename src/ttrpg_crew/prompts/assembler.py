"""Four-zone KV-cache-friendly prompt assembler with @D injections and token budgeting."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Sequence

from ttrpg_crew.prompts.budget import (
    BudgetAllocator,
    ContextBudgetConfig,
    PromptItemization,
    TokenCounter,
)
from ttrpg_crew.prompts.postprocess import postprocess_messages

_OUTLET_RE = re.compile(r"\{\{outlet::([A-Za-z0-9_.-]+)\}\}")


@dataclass(frozen=True)
class PromptBlock:
    """One logical prompt block placed in a zone or spliced at a chat depth (@D)."""

    role: str
    content: str
    bucket: str = "prefix"  # prefix | scene | tail | injection
    depth: int | None = None
    order: int = 0


@dataclass(frozen=True)
class LoreItem:
    """One lore entry eligible for budget-capped packing and placement."""

    id: str
    content: str
    position: str = "at_depth"  # prefix | scene | at_depth | outlet
    depth: int = 1
    role: str = "system"
    order: int = 0
    outlet: str = ""
    ignore_budget: bool = False
    priority: int = 0  # 2=constant, 1=sticky, 0=normal (breaks ties before order)


@dataclass(frozen=True)
class HistoryTurn:
    """One chronological conversation turn in the sliding transcript window."""

    role: str
    content: str


@dataclass(frozen=True)
class AssembledPrompt:
    """Normalized chat messages paired with per-bucket token accounting and named outlets."""

    messages: list[dict[str, str]]
    itemization: PromptItemization
    outlets: dict[str, str] = field(default_factory=dict)


def _non_empty_blocks(blocks: Sequence[PromptBlock]) -> list[PromptBlock]:
    return [b for b in blocks if b.content and b.content.strip()]


def _apply_outlets(text: str, outlets: dict[str, str]) -> str:
    if "{{outlet::" not in text:
        return text
    return _OUTLET_RE.sub(lambda m: outlets.get(m.group(1), ""), text).strip()


def _truncate_turn(text: str, max_msg_tokens: int, tok: TokenCounter) -> str:
    """Trim an oversized newest history turn from the front so it fits max_msg_tokens."""
    if max_msg_tokens <= 0 or not text:
        return ""
    if tok.count_message(text) <= max_msg_tokens:
        return text
    lo, hi = 0, len(text)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[len(text) - mid :].lstrip() if mid > 0 else ""
        if candidate and tok.count_message(candidate) <= max_msg_tokens:
            best = candidate
            lo = mid + 1
        elif mid == 0:
            lo = 1
        else:
            hi = mid - 1
    return best


def _splice_at_depth(
    history: Sequence[HistoryTurn],
    injections: Sequence[PromptBlock],
    *,
    fold_system_to_user: bool = False,
) -> list[dict[str, str]]:
    """Insert @D blocks counted backward from the newest history turn."""
    messages = [{"role": turn.role, "content": turn.content.strip()} for turn in history if turn.content.strip()]
    if not injections:
        return messages

    # Group by target offset in the original history length so earlier inserts don't shift later depths.
    buckets: dict[int, list[PromptBlock]] = {}
    n = len(messages)
    for block in injections:
        if not block.content.strip():
            continue
        depth = max(0, int(block.depth or 0))
        idx = max(0, n - depth)
        buckets.setdefault(idx, []).append(block)

    out: list[dict[str, str]] = []
    for pos in range(n + 1):
        for block in sorted(buckets.get(pos, ()), key=lambda b: b.order):
            role = "user" if (fold_system_to_user and block.role == "system") else block.role
            out.append({"role": role, "content": block.content.strip()})
        if pos < n:
            out.append(messages[pos])
    return out


def assemble_prompt(
    *,
    prefix_blocks: Sequence[PromptBlock] = (),
    scene_blocks: Sequence[PromptBlock] = (),
    history: Sequence[HistoryTurn] = (),
    tail_blocks: Sequence[PromptBlock] = (),
    injections: Sequence[PromptBlock] = (),
    lore_items: Sequence[LoreItem] = (),
    budget_config: ContextBudgetConfig | None = None,
    counter: TokenCounter | None = None,
    role_label: str = "LLM",
    post_processing: str | None = None,
) -> AssembledPrompt:
    """Compile four-zone prompt blocks, budgeted lore, and sliding history into chat messages."""
    allocator = BudgetAllocator(budget_config)
    tok = counter or TokenCounter()

    prefix = _non_empty_blocks(prefix_blocks)
    scene = _non_empty_blocks(scene_blocks)
    tail = _non_empty_blocks(tail_blocks)
    depth_blocks = _non_empty_blocks(injections)

    prefix_tokens = sum(tok.count_message(b.content) for b in prefix)
    scene_tokens = sum(tok.count_message(b.content) for b in scene)
    tail_tokens = sum(tok.count_message(b.content) for b in tail)
    inj_tokens = sum(tok.count_message(b.content) for b in depth_blocks)

    valid_lore = [item for item in lore_items if item.content and item.content.strip()]
    pinned_lore = [item for item in valid_lore if item.ignore_budget]
    budgeted_lore = sorted(
        (item for item in valid_lore if not item.ignore_budget),
        key=lambda item: (item.priority, item.order),
        reverse=True,
    )

    pinned_lore_tokens = sum(tok.count_message(item.content) for item in pinned_lore)
    pinned_tokens = prefix_tokens + scene_tokens + tail_tokens + inj_tokens + pinned_lore_tokens

    lore_cap = allocator.lore_budget(pinned_tokens)
    selected_lore: list[LoreItem] = list(pinned_lore)
    used_budgeted_lore = 0
    for item in budgeted_lore:
        cost = tok.count_message(item.content)
        if used_budgeted_lore + cost <= lore_cap:
            selected_lore.append(item)
            used_budgeted_lore += cost

    total_lore_tokens = pinned_lore_tokens + used_budgeted_lore
    outlet_parts: dict[str, list[str]] = {}
    lore_prefix: list[PromptBlock] = []
    lore_scene: list[PromptBlock] = []
    lore_depth: list[PromptBlock] = []

    for item in sorted(selected_lore, key=lambda i: i.order):
        if item.position == "outlet" and item.outlet:
            outlet_parts.setdefault(item.outlet, []).append(item.content.strip())
        elif item.position == "prefix":
            lore_prefix.append(PromptBlock(role=item.role, content=item.content, bucket="lore", order=item.order))
        elif item.position == "scene":
            lore_scene.append(PromptBlock(role=item.role, content=item.content, bucket="lore", order=item.order))
        else:
            lore_depth.append(
                PromptBlock(
                    role=item.role,
                    content=item.content,
                    bucket="lore",
                    depth=item.depth,
                    order=item.order,
                )
            )

    history_cap = allocator.history_budget(pinned_tokens, used_budgeted_lore)
    kept_reversed: list[HistoryTurn] = []
    used_history_tokens = 0
    for turn in reversed(history):
        content = (turn.content or "").strip()
        if not content:
            continue
        cost = tok.count_message(content)
        if used_history_tokens + cost <= history_cap:
            kept_reversed.append(HistoryTurn(role=turn.role, content=content))
            used_history_tokens += cost
            continue
        if not kept_reversed and history_cap > 0:
            trimmed = _truncate_turn(content, history_cap, tok)
            if trimmed:
                kept_reversed.append(HistoryTurn(role=turn.role, content=trimmed))
                used_history_tokens += tok.count_message(trimmed)
        break
    selected_history = list(reversed(kept_reversed))

    outlets = {name: "\n\n".join(parts) for name, parts in outlet_parts.items()}
    mode = post_processing or allocator.config.post_processing
    fold_depth_system = mode in ("semi_strict", "strict")

    raw_messages: list[dict[str, str]] = []
    for block in (*prefix, *lore_prefix, *scene, *lore_scene):
        rendered = _apply_outlets(block.content.strip(), outlets)
        if rendered:
            raw_messages.append({"role": block.role, "content": rendered})

    raw_messages.extend(
        _splice_at_depth(
            selected_history,
            (*depth_blocks, *lore_depth),
            fold_system_to_user=fold_depth_system,
        )
    )

    for block in tail:
        rendered = _apply_outlets(block.content.strip(), outlets)
        if rendered:
            raw_messages.append({"role": block.role, "content": rendered})

    final_messages = postprocess_messages(raw_messages, mode=mode)

    total_tokens = (
        prefix_tokens
        + scene_tokens
        + total_lore_tokens
        + used_history_tokens
        + tail_tokens
        + inj_tokens
    )
    itemization = PromptItemization(
        role_label=role_label,
        total=total_tokens,
        available=allocator.available,
        reserve=allocator.config.response_reserve_tokens,
        prefix=prefix_tokens,
        scene=scene_tokens + inj_tokens,
        lore=total_lore_tokens,
        lore_included=len(selected_lore),
        lore_total=len(valid_lore),
        history=used_history_tokens,
        history_turns=len(selected_history),
        tail=tail_tokens,
    )
    return AssembledPrompt(messages=final_messages, itemization=itemization, outlets=outlets)
