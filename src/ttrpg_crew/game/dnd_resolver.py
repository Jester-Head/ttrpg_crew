"""Deterministic, seedable D&D 5e (SRD 5.2.1) roll, attack, death-save, and rest resolver."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import random
import re
from typing import Any

from ttrpg_crew.game.dnd_sheet import (
    SKILLS,
    AttackProfile,
    CharacterSheet,
    normalize_ability,
    normalize_skill,
)

_DICE_RE = re.compile(r"^\s*(\d+)\s*d\s*(\d+)\s*(?:([+-])\s*(\d+))?\s*$", re.I)


class MarginBand(Enum):
    """Narrative severity bands derived from (total - DC) on checks and saves."""

    DECISIVE_SUCCESS = "decisive_success"
    SUCCESS = "success"
    CLOSE_FAILURE = "close_failure"
    FAILURE = "failure"
    HARD_FAILURE = "hard_failure"


def classify_margin(total: int, dc: int) -> MarginBand:
    margin = total - dc
    if margin >= 5:
        return MarginBand.DECISIVE_SUCCESS
    if margin >= 0:
        return MarginBand.SUCCESS
    if margin >= -3:
        return MarginBand.CLOSE_FAILURE
    if margin > -5:
        return MarginBand.FAILURE
    return MarginBand.HARD_FAILURE


def parse_dice(expression: str) -> tuple[int, int, int]:
    """Parse dice notation like '1d8', '2d6+3', or '1d4 - 1' into (count, sides, bonus)."""
    match = _DICE_RE.match(expression or "")
    if not match:
        raise ValueError(f"Invalid dice expression: {expression!r}")
    count = int(match.group(1))
    sides = int(match.group(2))
    sign = match.group(3)
    bonus = int(match.group(4) or 0)
    if sign == "-":
        bonus = -bonus
    if count <= 0 or sides <= 0 or count > 100:
        raise ValueError(f"Dice count must be 1..100 and sides positive: {expression!r}")
    return count, sides, bonus


def _make_rng(rng: random.Random | None, seed: int | None) -> random.Random:
    return rng if rng is not None else random.Random(seed)


def roll_d20(
    *,
    advantage: bool = False,
    disadvantage: bool = False,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Roll 1d20, or 2d20 keeping highest/lowest; advantage and disadvantage cancel."""
    gen = _make_rng(rng, seed)
    if advantage and not disadvantage:
        r1, r2 = gen.randint(1, 20), gen.randint(1, 20)
        return max(r1, r2), (r1, r2)
    if disadvantage and not advantage:
        r1, r2 = gen.randint(1, 20), gen.randint(1, 20)
        return min(r1, r2), (r1, r2)
    r = gen.randint(1, 20)
    return r, (r,)


def _fmt_signed(value: int) -> str:
    return f"+ {value}" if value >= 0 else f"- {abs(value)}"


def _fmt_d20(die: int, dice: tuple[int, ...], adv: bool, dis: bool) -> str:
    if len(dice) == 2:
        mode = "adv" if adv and not dis else "dis"
        return f"d20({dice[0]},{dice[1]} {mode}->{die})"
    return f"d20({die})"


@dataclass(frozen=True)
class CheckResult:
    kind: str  # "ability_check" | "skill_check" | "saving_throw"
    label: str
    ability: str
    die: int
    dice: tuple[int, ...]
    modifier: int
    exhaustion_penalty: int
    total: int
    dc: int
    success: bool
    margin: int
    margin_band: MarginBand
    advantage: bool = False
    disadvantage: bool = False
    rerolled_from: int | None = None
    seed: int | None = None

    def format_receipt(self) -> str:
        die_str = _fmt_d20(self.die, self.dice, self.advantage, self.disadvantage)
        parts = [f"{die_str} {_fmt_signed(self.modifier)}"]
        if self.exhaustion_penalty:
            parts.append(f"{_fmt_signed(self.exhaustion_penalty)} (exhaustion)")
        outcome = "Success" if self.success else "Failure"
        tag = f" [rerolled from {self.rerolled_from}]" if self.rerolled_from is not None else ""
        return f"[Roll] {self.label}: {' '.join(parts)} = {self.total} vs DC {self.dc} — {outcome}{tag}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label": self.label,
            "ability": self.ability,
            "die": self.die,
            "dice": list(self.dice),
            "modifier": self.modifier,
            "exhaustion_penalty": self.exhaustion_penalty,
            "total": self.total,
            "dc": self.dc,
            "success": self.success,
            "margin": self.margin,
            "margin_band": self.margin_band.value,
            "advantage": self.advantage,
            "disadvantage": self.disadvantage,
            "rerolled_from": self.rerolled_from,
            "seed": self.seed,
        }


def resolve_check(
    modifier: int,
    dc: int,
    *,
    label: str,
    ability: str = "",
    kind: str = "ability_check",
    advantage: bool = False,
    disadvantage: bool = False,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> CheckResult:
    """Resolve one D&D 5e ability check, skill check, or saving throw."""
    gen = _make_rng(rng, seed)
    die, dice = roll_d20(advantage=advantage, disadvantage=disadvantage, rng=gen)
    exh_penalty = -2 * max(0, int(exhaustion))
    total = die + int(modifier) + exh_penalty
    margin = total - int(dc)
    return CheckResult(
        kind=kind,
        label=label,
        ability=ability,
        die=die,
        dice=dice,
        modifier=int(modifier),
        exhaustion_penalty=exh_penalty,
        total=total,
        dc=int(dc),
        success=total >= int(dc),
        margin=margin,
        margin_band=classify_margin(total, int(dc)),
        advantage=advantage and not disadvantage,
        disadvantage=disadvantage and not advantage,
        seed=seed,
    )


def resolve_skill_check(
    sheet: CharacterSheet,
    skill: str,
    dc: int,
    *,
    advantage: bool = False,
    disadvantage: bool = False,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> CheckResult:
    key = normalize_skill(skill)
    label = key.replace("_", " ").title()
    return resolve_check(
        sheet.skill_modifier(key),
        dc,
        label=label,
        ability=SKILLS[key],
        kind="skill_check",
        advantage=advantage,
        disadvantage=disadvantage,
        exhaustion=exhaustion,
        rng=rng,
        seed=seed,
    )


def resolve_saving_throw(
    sheet: CharacterSheet,
    ability: str,
    dc: int,
    *,
    advantage: bool = False,
    disadvantage: bool = False,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> CheckResult:
    key = normalize_ability(ability)
    return resolve_check(
        sheet.save_modifier(key),
        dc,
        label=f"{key.upper()} save",
        ability=key,
        kind="saving_throw",
        advantage=advantage,
        disadvantage=disadvantage,
        exhaustion=exhaustion,
        rng=rng,
        seed=seed,
    )


def resolve_ability_check(
    sheet: CharacterSheet,
    ability: str,
    dc: int,
    *,
    advantage: bool = False,
    disadvantage: bool = False,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> CheckResult:
    key = normalize_ability(ability)
    return resolve_check(
        sheet.ability_mod(key),
        dc,
        label=f"{key.upper()} check",
        ability=key,
        kind="ability_check",
        advantage=advantage,
        disadvantage=disadvantage,
        exhaustion=exhaustion,
        rng=rng,
        seed=seed,
    )


def reroll_check_with_inspiration(
    previous: CheckResult,
    *,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> CheckResult:
    """Apply SRD 5.2.1 Heroic Inspiration: reroll the check and use the new result."""
    exhaustion_levels = abs(previous.exhaustion_penalty) // 2
    fresh = resolve_check(
        previous.modifier,
        previous.dc,
        label=previous.label,
        ability=previous.ability,
        kind=previous.kind,
        advantage=previous.advantage,
        disadvantage=previous.disadvantage,
        exhaustion=exhaustion_levels,
        rng=rng,
        seed=seed,
    )
    return CheckResult(
        kind=fresh.kind,
        label=fresh.label,
        ability=fresh.ability,
        die=fresh.die,
        dice=fresh.dice,
        modifier=fresh.modifier,
        exhaustion_penalty=fresh.exhaustion_penalty,
        total=fresh.total,
        dc=fresh.dc,
        success=fresh.success,
        margin=fresh.margin,
        margin_band=fresh.margin_band,
        advantage=fresh.advantage,
        disadvantage=fresh.disadvantage,
        rerolled_from=previous.die,
        seed=seed,
    )


@dataclass(frozen=True)
class AttackResult:
    attack_name: str
    die: int
    dice: tuple[int, ...]
    attack_bonus: int
    exhaustion_penalty: int
    attack_total: int
    target_ac: int
    hit: bool
    critical: bool
    fumble: bool
    damage_dice: str
    damage_rolls: tuple[int, ...]
    damage_bonus: int
    damage_total: int
    damage_type: str
    advantage: bool = False
    disadvantage: bool = False
    rerolled_from: int | None = None
    seed: int | None = None

    def format_receipt(self) -> str:
        die_str = _fmt_d20(self.die, self.dice, self.advantage, self.disadvantage)
        atk_parts = [f"{die_str} {_fmt_signed(self.attack_bonus)}"]
        if self.exhaustion_penalty:
            atk_parts.append(f"{_fmt_signed(self.exhaustion_penalty)} (exhaustion)")
        tag = f" [rerolled from {self.rerolled_from}]" if self.rerolled_from is not None else ""
        if not self.hit:
            status = "Critical Miss" if self.fumble else "Miss"
            return (
                f"[Attack] {self.attack_name}: {' '.join(atk_parts)} = "
                f"{self.attack_total} vs AC {self.target_ac} — {status}{tag}"
            )
        status = "CRITICAL HIT" if self.critical else "Hit"
        dmg_kind = f" {self.damage_type}" if self.damage_type else ""
        return (
            f"[Attack] {self.attack_name}: {' '.join(atk_parts)} = "
            f"{self.attack_total} vs AC {self.target_ac} — {status} "
            f"for {self.damage_total}{dmg_kind} damage{tag}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "attack_name": self.attack_name,
            "die": self.die,
            "dice": list(self.dice),
            "attack_bonus": self.attack_bonus,
            "exhaustion_penalty": self.exhaustion_penalty,
            "attack_total": self.attack_total,
            "target_ac": self.target_ac,
            "hit": self.hit,
            "critical": self.critical,
            "fumble": self.fumble,
            "damage_dice": self.damage_dice,
            "damage_rolls": list(self.damage_rolls),
            "damage_bonus": self.damage_bonus,
            "damage_total": self.damage_total,
            "damage_type": self.damage_type,
            "advantage": self.advantage,
            "disadvantage": self.disadvantage,
            "rerolled_from": self.rerolled_from,
            "seed": self.seed,
        }


def resolve_attack(
    attack_bonus: int,
    target_ac: int,
    damage_dice: str,
    damage_bonus: int = 0,
    *,
    attack_name: str = "Attack",
    damage_type: str = "",
    advantage: bool = False,
    disadvantage: bool = False,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> AttackResult:
    """Resolve one D&D 5e attack roll and damage (doubling damage dice on nat 20)."""
    count, sides, expr_bonus = parse_dice(damage_dice)
    gen = _make_rng(rng, seed)
    die, dice = roll_d20(advantage=advantage, disadvantage=disadvantage, rng=gen)
    exh_penalty = -2 * max(0, int(exhaustion))
    attack_total = die + int(attack_bonus) + exh_penalty

    critical = die == 20
    fumble = die == 1
    hit = critical or (not fumble and attack_total >= int(target_ac))

    total_dmg_bonus = int(damage_bonus) + expr_bonus
    if hit:
        roll_count = count * 2 if critical else count
        damage_rolls = tuple(gen.randint(1, sides) for _ in range(roll_count))
        damage_total = max(0, sum(damage_rolls) + total_dmg_bonus)
    else:
        damage_rolls = ()
        damage_total = 0

    return AttackResult(
        attack_name=attack_name,
        die=die,
        dice=dice,
        attack_bonus=int(attack_bonus),
        exhaustion_penalty=exh_penalty,
        attack_total=attack_total,
        target_ac=int(target_ac),
        hit=hit,
        critical=critical,
        fumble=fumble,
        damage_dice=damage_dice,
        damage_rolls=damage_rolls,
        damage_bonus=total_dmg_bonus,
        damage_total=damage_total,
        damage_type=damage_type,
        advantage=advantage and not disadvantage,
        disadvantage=disadvantage and not advantage,
        seed=seed,
    )


def resolve_sheet_attack(
    sheet: CharacterSheet,
    attack: AttackProfile,
    target_ac: int,
    *,
    advantage: bool = False,
    disadvantage: bool = False,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> AttackResult:
    return resolve_attack(
        sheet.attack_bonus(attack),
        target_ac,
        attack.damage_dice,
        sheet.damage_bonus(attack),
        attack_name=attack.name,
        damage_type=attack.damage_type,
        advantage=advantage,
        disadvantage=disadvantage,
        exhaustion=exhaustion,
        rng=rng,
        seed=seed,
    )


def reroll_attack_with_inspiration(
    previous: AttackResult,
    *,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> AttackResult:
    """Apply SRD 5.2.1 Heroic Inspiration to reroll an attack roll (and damage if it hits)."""
    _, _, expr_bonus = parse_dice(previous.damage_dice)
    exhaustion_levels = abs(previous.exhaustion_penalty) // 2
    fresh = resolve_attack(
        previous.attack_bonus,
        previous.target_ac,
        previous.damage_dice,
        previous.damage_bonus - expr_bonus,
        attack_name=previous.attack_name,
        damage_type=previous.damage_type,
        advantage=previous.advantage,
        disadvantage=previous.disadvantage,
        exhaustion=exhaustion_levels,
        rng=rng,
        seed=seed,
    )
    return AttackResult(
        attack_name=fresh.attack_name,
        die=fresh.die,
        dice=fresh.dice,
        attack_bonus=fresh.attack_bonus,
        exhaustion_penalty=fresh.exhaustion_penalty,
        attack_total=fresh.attack_total,
        target_ac=fresh.target_ac,
        hit=fresh.hit,
        critical=fresh.critical,
        fumble=fresh.fumble,
        damage_dice=fresh.damage_dice,
        damage_rolls=fresh.damage_rolls,
        damage_bonus=fresh.damage_bonus,
        damage_total=fresh.damage_total,
        damage_type=fresh.damage_type,
        advantage=fresh.advantage,
        disadvantage=fresh.disadvantage,
        rerolled_from=previous.die,
        seed=seed,
    )


@dataclass(frozen=True)
class InitiativeResult:
    actor_id: str
    die: int
    dice: tuple[int, ...]
    modifier: int
    exhaustion_penalty: int
    total: int
    seed: int | None = None


def resolve_initiative(
    actor_id: str,
    dex_modifier: int,
    *,
    advantage: bool = False,
    disadvantage: bool = False,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> InitiativeResult:
    gen = _make_rng(rng, seed)
    die, dice = roll_d20(advantage=advantage, disadvantage=disadvantage, rng=gen)
    exh_penalty = -2 * max(0, int(exhaustion))
    return InitiativeResult(
        actor_id=actor_id,
        die=die,
        dice=dice,
        modifier=int(dex_modifier),
        exhaustion_penalty=exh_penalty,
        total=die + int(dex_modifier) + exh_penalty,
        seed=seed,
    )


@dataclass(frozen=True)
class DeathSaveResult:
    die: int
    exhaustion_penalty: int
    total: int
    successes_delta: int
    failures_delta: int
    regained_hp: int
    total_successes: int
    total_failures: int
    stabilized: bool
    dead: bool
    seed: int | None = None

    def format_receipt(self) -> str:
        if self.regained_hp:
            return f"[Death Save] d20({self.die}) — Natural 20! Regained {self.regained_hp} HP"
        status = (
            "DEAD"
            if self.dead
            else "STABILIZED"
            if self.stabilized
            else f"{self.total_successes}S/{self.total_failures}F"
        )
        return f"[Death Save] d20({self.die}) -> {self.total} — {status}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "die": self.die,
            "exhaustion_penalty": self.exhaustion_penalty,
            "total": self.total,
            "successes_delta": self.successes_delta,
            "failures_delta": self.failures_delta,
            "regained_hp": self.regained_hp,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "stabilized": self.stabilized,
            "dead": self.dead,
            "seed": self.seed,
        }


def resolve_death_save(
    current_successes: int,
    current_failures: int,
    *,
    exhaustion: int = 0,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> DeathSaveResult:
    """Resolve one SRD 5.2.1 Death Saving Throw."""
    gen = _make_rng(rng, seed)
    die = gen.randint(1, 20)
    exh_penalty = -2 * max(0, int(exhaustion))
    total = die + exh_penalty

    if die == 20:
        return DeathSaveResult(
            die=die,
            exhaustion_penalty=exh_penalty,
            total=total,
            successes_delta=0,
            failures_delta=0,
            regained_hp=1,
            total_successes=0,
            total_failures=0,
            stabilized=False,
            dead=False,
            seed=seed,
        )

    if die == 1:
        s_delta, f_delta = 0, 2
    elif total >= 10:
        s_delta, f_delta = 1, 0
    else:
        s_delta, f_delta = 0, 1

    new_successes = min(3, max(0, current_successes) + s_delta)
    new_failures = min(3, max(0, current_failures) + f_delta)
    return DeathSaveResult(
        die=die,
        exhaustion_penalty=exh_penalty,
        total=total,
        successes_delta=s_delta,
        failures_delta=f_delta,
        regained_hp=0,
        total_successes=new_successes,
        total_failures=new_failures,
        stabilized=new_successes >= 3 and new_failures < 3,
        dead=new_failures >= 3,
        seed=seed,
    )


@dataclass(frozen=True)
class ShortRestResult:
    dice_spent: int
    rolls: tuple[int, ...]
    con_modifier: int
    hp_restored: int
    slots_restored: dict[int, int]
    seed: int | None = None


def resolve_short_rest(
    sheet: CharacterSheet,
    *,
    current_hp: int,
    hit_dice_remaining: int,
    dice_to_spend: int = 0,
    used_spell_slots: dict[int, int] | None = None,
    rng: random.Random | None = None,
    seed: int | None = None,
) -> ShortRestResult:
    """Resolve an SRD 5.2.1 Short Rest (requires >= 1 HP; min 1 HP per Hit Die spent)."""
    if current_hp < 1:
        return ShortRestResult(0, (), sheet.ability_mod("con"), 0, {}, seed=seed)

    gen = _make_rng(rng, seed)
    con_mod = sheet.ability_mod("con")
    available = max(0, int(hit_dice_remaining))
    wanted = max(0, int(dice_to_spend))
    hp = current_hp
    rolls: list[int] = []

    for _ in range(min(wanted, available)):
        if hp >= sheet.max_hp:
            break
        roll = gen.randint(1, sheet.hit_die)
        rolls.append(roll)
        heal = max(1, roll + con_mod)
        hp = min(sheet.max_hp, hp + heal)

    slots_restored: dict[int, int] = {}
    if sheet.pact_magic and used_spell_slots:
        slots_restored = {int(k): int(v) for k, v in used_spell_slots.items() if int(v) > 0}

    return ShortRestResult(
        dice_spent=len(rolls),
        rolls=tuple(rolls),
        con_modifier=con_mod,
        hp_restored=hp - current_hp,
        slots_restored=slots_restored,
        seed=seed,
    )


@dataclass(frozen=True)
class LongRestResult:
    hp_restored: int
    hit_dice_restored: int
    slots_restored: dict[int, int]
    exhaustion_removed: int


def resolve_long_rest(
    sheet: CharacterSheet,
    *,
    current_hp: int,
    hit_dice_remaining: int,
    used_spell_slots: dict[int, int] | None = None,
    exhaustion: int = 0,
) -> LongRestResult:
    """Resolve an SRD 5.2.1 Long Rest (requires >= 1 HP; restores all HP, Hit Dice, slots, -1 Exhaustion)."""
    if current_hp < 1:
        return LongRestResult(0, 0, {}, 0)

    hp_restored = max(0, sheet.max_hp - current_hp)
    hit_dice_restored = max(0, sheet.level - max(0, int(hit_dice_remaining)))
    slots_restored = (
        {int(k): int(v) for k, v in used_spell_slots.items() if int(v) > 0}
        if used_spell_slots
        else {}
    )
    exhaustion_removed = 1 if exhaustion > 0 else 0
    return LongRestResult(
        hp_restored=hp_restored,
        hit_dice_restored=hit_dice_restored,
        slots_restored=slots_restored,
        exhaustion_removed=exhaustion_removed,
    )
