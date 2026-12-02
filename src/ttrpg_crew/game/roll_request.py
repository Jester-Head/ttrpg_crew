"""Parse GM [ROLL: ...] tags and resolve them against D&D 5e character sheets."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Any

from ttrpg_crew.game.dnd_resolver import (
    CheckResult,
    MarginBand,
    resolve_ability_check,
    resolve_saving_throw,
    resolve_skill_check,
)
from ttrpg_crew.game.dnd_sheet import (
    CharacterSheet,
    normalize_ability,
    normalize_skill,
)
from ttrpg_crew.game.state import CharacterState

_KV_RE = re.compile(
    r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^,;]*?)(?=\s+\w+\s*=|[,;]|$))"""
)
_DC_RE = re.compile(r"\bdc\s*[:=]?\s*(\d+)\b", re.I)
_SRD_PAREN_SKILL_RE = re.compile(
    r"^(?:str(?:ength)?|dex(?:terity)?|con(?:stitution)?|int(?:elligence)?|wis(?:dom)?|cha(?:risma)?)"
    r"\s*\(([^)]+)\)\s*$",
    re.I,
)
_TRUE_WORDS = {"1", "true", "yes", "y", "on"}

_MARGIN_GUIDANCE: dict[MarginBand, str] = {
    MarginBand.DECISIVE_SUCCESS: "Clear success with a strong advantage or extra opening.",
    MarginBand.SUCCESS: "Clean success; the character achieves what they attempted.",
    MarginBand.CLOSE_FAILURE: "Narrow failure; fail forward with a partial gain, complication, or cost.",
    MarginBand.FAILURE: "Failure; fail forward with a real setback or raised stakes, not a dead stop.",
    MarginBand.HARD_FAILURE: "Hard failure; clear setback, exposure, or serious escalation.",
}


@dataclass(frozen=True)
class RollRequest:
    kind: str  # "skill" | "save" | "ability"
    target: str  # canonical skill key or 3-letter ability key
    dc: int = 15
    advantage: bool = False
    disadvantage: bool = False
    stakes: str = ""

    @property
    def label(self) -> str:
        if self.kind == "skill":
            return f"{self.target.replace('_', ' ').title()} check"
        if self.kind == "save":
            return f"{self.target.upper()} saving throw"
        return f"{self.target.upper()} check"

    def format_prompt(self) -> str:
        tags: list[str] = []
        if self.advantage and not self.disadvantage:
            tags.append("Advantage")
        elif self.disadvantage and not self.advantage:
            tags.append("Disadvantage")
        suffix = f" ({', '.join(tags)})" if tags else ""
        base = f"{self.label} (DC {self.dc}){suffix}"
        return f"{base} — {self.stakes}" if self.stakes else base

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "dc": self.dc,
            "advantage": self.advantage,
            "disadvantage": self.disadvantage,
            "stakes": self.stakes,
        }


def _parse_dc(raw: str | None, fallback: int = 15) -> int:
    if raw is None:
        return fallback
    try:
        return max(1, min(40, int(raw)))
    except ValueError:
        return fallback


def _parse_bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in _TRUE_WORDS


def _try_normalize_target(kind_hint: str, raw: str) -> tuple[str, str] | None:
    cleaned = raw.strip().strip("\"'")
    cleaned = re.sub(r"\b(?:saving\s+throw|save|check)\b", " ", cleaned, flags=re.I)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    paren_match = _SRD_PAREN_SKILL_RE.match(cleaned)
    if paren_match:
        try:
            return "skill", normalize_skill(paren_match.group(1))
        except ValueError:
            pass
    if kind_hint == "skill":
        try:
            return "skill", normalize_skill(cleaned)
        except ValueError:
            pass
        try:
            return "ability", normalize_ability(cleaned)
        except ValueError:
            return None
    if kind_hint in ("save", "ability"):
        try:
            return kind_hint, normalize_ability(cleaned)
        except ValueError:
            pass
        try:
            return "skill", normalize_skill(cleaned)
        except ValueError:
            return None
    try:
        return "skill", normalize_skill(cleaned)
    except ValueError:
        pass
    try:
        return "ability", normalize_ability(cleaned)
    except ValueError:
        return None


def _parse_positional_target(text: str) -> tuple[tuple[str, str] | None, int | None, bool, bool]:
    dc_match = _DC_RE.search(text)
    dc = _parse_dc(dc_match.group(1)) if dc_match else None
    lower = text.lower()
    dis = bool(re.search(r"\b(?:disadvantage|disadv|dis)\b", lower))
    adv = bool(re.search(r"\b(?:advantage|adv)\b", lower))
    is_save = bool(re.search(r"\b(?:saving\s+throw|save)\b", lower))

    cleaned = _DC_RE.sub(" ", text)
    cleaned = re.sub(
        r"\b(?:saving\s+throw|save|check|ability|skill|with|advantage|disadvantage|adv|disadv|dis)\b",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = re.sub(r"[,;:|]", " ", cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None, dc, adv, dis

    hint = "save" if is_save else ""
    target_pair = _try_normalize_target(hint, cleaned)
    if target_pair is None:
        bare = " ".join(re.sub(r"[()]", " ", cleaned).split())
        if bare:
            target_pair = _try_normalize_target(hint, bare)
    return target_pair, dc, adv, dis


def parse_roll_tag(body: str) -> RollRequest | None:
    """Parse the inside of a [ROLL: ...] tag into a RollRequest, or None if invalid.

    Accepts structured key=value syntax (e.g. 'skill=Stealth dc=14 adv=true'),
    mixed forms ('Persuasion dc=14'), and shorthand ('Wisdom (Perception) DC 15').
    """
    text = (body or "").strip()
    if not text:
        return None

    kv: dict[str, str] = {}
    for match in _KV_RE.finditer(text):
        key = match.group(1).lower()
        val = match.group(2) if match.group(2) is not None else (
            match.group(3) if match.group(3) is not None else match.group(4)
        )
        kv[key] = val.strip()

    if kv:
        target_pair: tuple[str, str] | None = None
        for key, hint in (
            ("skill", "skill"),
            ("save", "save"),
            ("saving_throw", "save"),
            ("ability", "ability"),
            ("check", ""),
        ):
            if key in kv:
                target_pair = _try_normalize_target(hint, kv[key])
                if target_pair is not None:
                    break
        pos_dc: int | None = None
        pos_adv = False
        pos_dis = False
        if target_pair is None:
            leftover = _KV_RE.sub(" ", text).strip()
            if leftover:
                target_pair, pos_dc, pos_adv, pos_dis = _parse_positional_target(leftover)
        if target_pair is None:
            return None

        dc = _parse_dc(kv.get("dc"), fallback=pos_dc if pos_dc is not None else 15)
        adv = _parse_bool(kv.get("adv") or kv.get("advantage")) or pos_adv
        dis = _parse_bool(kv.get("dis") or kv.get("disadvantage")) or pos_dis
        stakes = kv.get("stakes", "")
        return RollRequest(
            kind=target_pair[0],
            target=target_pair[1],
            dc=dc,
            advantage=adv,
            disadvantage=dis,
            stakes=stakes,
        )

    target_pair, dc_opt, adv, dis = _parse_positional_target(text)
    if target_pair is None:
        return None

    return RollRequest(
        kind=target_pair[0],
        target=target_pair[1],
        dc=dc_opt if dc_opt is not None else 15,
        advantage=adv,
        disadvantage=dis,
    )


def resolve_roll_request(
    request: RollRequest,
    sheet: CharacterSheet,
    *,
    state: CharacterState | None = None,
    advantage: bool = False,
    disadvantage: bool = False,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> CheckResult:
    """Resolve a RollRequest using a character's sheet and live exhaustion state."""
    eff_adv = request.advantage or advantage
    eff_dis = request.disadvantage or disadvantage
    exhaustion = state.exhaustion if state is not None else 0

    if request.kind == "skill":
        return resolve_skill_check(
            sheet,
            request.target,
            request.dc,
            advantage=eff_adv,
            disadvantage=eff_dis,
            exhaustion=exhaustion,
            rng=rng,
            seed=seed,
        )
    if request.kind == "save":
        return resolve_saving_throw(
            sheet,
            request.target,
            request.dc,
            advantage=eff_adv,
            disadvantage=eff_dis,
            exhaustion=exhaustion,
            rng=rng,
            seed=seed,
        )
    return resolve_ability_check(
        sheet,
        request.target,
        request.dc,
        advantage=eff_adv,
        disadvantage=eff_dis,
        exhaustion=exhaustion,
        rng=rng,
        seed=seed,
    )


def format_roll_resolution_for_gm(
    request: RollRequest,
    result: CheckResult,
    *,
    helped_by: str = "",
) -> str:
    """Format an engine-resolved roll for injection into the GM follow-up prompt."""
    lines = [
        f"Resolved roll: {result.format_receipt()}",
        f"Outcome band: {result.margin_band.value} ({_MARGIN_GUIDANCE[result.margin_band]})",
    ]
    if request.stakes:
        lines.append(f"Stakes: {request.stakes}")
    if helped_by:
        lines.append(f"Assisted by: {helped_by} (granted Advantage via Help)")
    lines.append(
        "Narrate the fictional consequence of this exact outcome without rolling "
        "again, inventing numbers, or contradicting success/failure."
    )
    return "\n".join(lines)
