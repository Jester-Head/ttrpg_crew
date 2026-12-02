"""D&D 5e (SRD 5.2.1) combat encounter state, initiative, range bands, and turn resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
import random
import re
from typing import Any, Callable

from ttrpg_crew.game.dnd_resolver import (
    AttackResult,
    DeathSaveResult,
    parse_dice,
    reroll_attack_with_inspiration,
    resolve_attack,
    resolve_check,
    resolve_death_save,
    resolve_initiative,
    resolve_skill_check,
)
from ttrpg_crew.game.dnd_sheet import AttackProfile, CharacterSheet
from ttrpg_crew.game.state import CharacterState, GameState

RANGE_BANDS: tuple[str, ...] = ("engaged", "near", "far")
_BAND_IDX = {band: i for i, band in enumerate(RANGE_BANDS)}

_SPEC_COUNT_SUFFIX = re.compile(r"^(.*?)\s*[x*]\s*(\d+)$", re.I)
_SPEC_COUNT_PREFIX = re.compile(r"^(\d+)\s*[x*]?\s+(.+)$", re.I)


def normalize_range_band(band: str) -> str:
    cleaned = (band or "").strip().lower()
    return cleaned if cleaned in _BAND_IDX else "near"


def step_closer(band: str) -> str:
    idx = _BAND_IDX[normalize_range_band(band)]
    return RANGE_BANDS[max(0, idx - 1)]


def step_back(band: str) -> str:
    idx = _BAND_IDX[normalize_range_band(band)]
    return RANGE_BANDS[min(len(RANGE_BANDS) - 1, idx + 1)]


def pair_distance(band_a: str, band_b: str) -> str:
    """Return effective range band between two combatants relative to the melee line."""
    return RANGE_BANDS[max(_BAND_IDX[normalize_range_band(band_a)], _BAND_IDX[normalize_range_band(band_b)])]


def can_reach(attack_band: str, distance_band: str) -> bool:
    return _BAND_IDX[normalize_range_band(attack_band)] >= _BAND_IDX[normalize_range_band(distance_band)]


@dataclass(frozen=True)
class CombatAttack:
    name: str
    attack_bonus: int
    damage_dice: str
    damage_bonus: int = 0
    damage_type: str = ""
    range_band: str = "engaged"

    @classmethod
    def from_sheet_attack(cls, sheet: CharacterSheet, atk: AttackProfile) -> CombatAttack:
        return cls(
            name=atk.name,
            attack_bonus=sheet.attack_bonus(atk),
            damage_dice=atk.damage_dice,
            damage_bonus=sheet.damage_bonus(atk),
            damage_type=atk.damage_type,
            range_band=normalize_range_band(atk.range_band),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "attack_bonus": self.attack_bonus,
            "damage_dice": self.damage_dice,
            "damage_bonus": self.damage_bonus,
            "damage_type": self.damage_type,
            "range_band": self.range_band,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CombatAttack:
        return cls(
            name=str(data.get("name", "Strike")),
            attack_bonus=int(data.get("attack_bonus", 2)),
            damage_dice=str(data.get("damage_dice", "1d6")),
            damage_bonus=int(data.get("damage_bonus", 0)),
            damage_type=str(data.get("damage_type", "")),
            range_band=normalize_range_band(str(data.get("range_band", "engaged"))),
        )


@dataclass
class Combatant:
    id: str
    name: str
    side: str  # "player" | "companion" | "enemy"
    initiative: int = 10
    dex_mod: int = 0
    range_band: str = "near"
    hp: int = 10
    max_hp: int = 10
    ac: int = 12
    role: str = "bruiser"  # "bruiser" | "skirmisher" | "caster" | "ranged"
    attacks: tuple[CombatAttack, ...] = ()
    dodging: bool = False
    helped_against: bool = False
    dead: bool = False
    source_key: str = ""

    @property
    def is_party(self) -> bool:
        return self.side in ("player", "companion")

    @property
    def is_standing(self) -> bool:
        return not self.dead and self.hp > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "side": self.side,
            "initiative": self.initiative,
            "dex_mod": self.dex_mod,
            "range_band": self.range_band,
            "hp": self.hp,
            "max_hp": self.max_hp,
            "ac": self.ac,
            "role": self.role,
            "attacks": [a.to_dict() for a in self.attacks],
            "dodging": self.dodging,
            "helped_against": self.helped_against,
            "dead": self.dead,
            "source_key": self.source_key,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Combatant:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            side=str(data["side"]),
            initiative=int(data.get("initiative", 10)),
            dex_mod=int(data.get("dex_mod", 0)),
            range_band=normalize_range_band(str(data.get("range_band", "near"))),
            hp=int(data.get("hp", 10)),
            max_hp=int(data.get("max_hp", 10)),
            ac=int(data.get("ac", 12)),
            role=str(data.get("role", "bruiser")),
            attacks=tuple(CombatAttack.from_dict(a) for a in (data.get("attacks") or ())),
            dodging=bool(data.get("dodging", False)),
            helped_against=bool(data.get("helped_against", False)),
            dead=bool(data.get("dead", False)),
            source_key=str(data.get("source_key", "")),
        )


@dataclass(frozen=True)
class LegalMove:
    id: str
    kind: str  # "attack" | "move_closer" | "move_back" | "dodge" | "help" | "stabilize" | "flee"
    label: str
    target_id: str = ""
    attack_index: int = 0


@dataclass(frozen=True)
class CombatEvent:
    round_num: int
    actor_id: str
    actor_name: str
    side: str
    kind: str
    summary: str
    receipt: str = ""
    callout: str = ""
    log_record: dict[str, Any] = field(default_factory=dict)


@dataclass
class CombatEncounter:
    round_num: int = 1
    turn_index: int = 0
    order: list[Combatant] = field(default_factory=list)
    tactical_orders: dict[str, str] = field(default_factory=dict)
    active: bool = True
    outcome: str = ""  # "" | "victory" | "fled" | "parley" | "defeat"

    def by_id(self, combatant_id: str) -> Combatant | None:
        for c in self.order:
            if c.id == combatant_id:
                return c
        return None

    def current_combatant(self) -> Combatant | None:
        if not self.order:
            return None
        return self.order[self.turn_index % len(self.order)]

    def advance_turn(self) -> Combatant | None:
        if not self.order:
            return None
        self.turn_index += 1
        if self.turn_index >= len(self.order):
            self.turn_index = 0
            self.round_num += 1
        return self.current_combatant()

    def living_enemies(self) -> list[Combatant]:
        return [c for c in self.order if c.side == "enemy" and c.is_standing]

    def standing_party(self) -> list[Combatant]:
        return [c for c in self.order if c.is_party and c.is_standing]

    def downed_party(self) -> list[Combatant]:
        return [c for c in self.order if c.is_party and not c.dead and c.hp == 0]

    def protagonist_combatant(self) -> Combatant | None:
        return next((c for c in self.order if c.side == "player"), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_num": self.round_num,
            "turn_index": self.turn_index,
            "order": [c.to_dict() for c in self.order],
            "tactical_orders": dict(self.tactical_orders),
            "active": self.active,
            "outcome": self.outcome,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CombatEncounter:
        return cls(
            round_num=int(data.get("round_num", 1)),
            turn_index=int(data.get("turn_index", 0)),
            order=[Combatant.from_dict(c) for c in (data.get("order") or ())],
            tactical_orders={str(k): str(v) for k, v in (data.get("tactical_orders") or {}).items()},
            active=bool(data.get("active", True)),
            outcome=str(data.get("outcome", "")),
        )


def _char_state_for(combatant: Combatant, game_state: GameState) -> CharacterState | None:
    if combatant.side == "player":
        return game_state.protagonist
    if combatant.side == "companion":
        return game_state.characters.get(combatant.id)
    return None


def sync_combatant_from_state(combatant: Combatant, game_state: GameState) -> None:
    char = _char_state_for(combatant, game_state)
    if char is None:
        return
    if char.current_hp is not None:
        combatant.hp = char.current_hp
    if char.sheet is not None:
        combatant.max_hp = char.sheet.max_hp
        combatant.ac = char.sheet.ac
    combatant.dead = char.dead


def _apply_damage(
    target: Combatant,
    amount: int,
    game_state: GameState,
    *,
    critical: bool = False,
) -> int:
    char = _char_state_for(target, game_state)
    if char is not None:
        lost = char.apply_damage(amount, critical=critical)
        sync_combatant_from_state(target, game_state)
        return lost
    before = target.hp
    target.hp = max(0, target.hp - max(0, int(amount)))
    if target.hp == 0:
        target.dead = True
    return before - target.hp


def parse_adversary_spec(spec: str | None) -> list[tuple[str, int]]:
    """Parse a [COMBAT: ...] payload into [(adversary_key, count), ...]."""
    raw = (spec or "").strip()
    if not raw:
        return [("hostile", 1)]

    entries: list[tuple[str, int]] = []
    for part in re.split(r"[,;+]", raw):
        chunk = part.strip()
        if not chunk:
            continue
        count = 1
        key = chunk
        m_suf = _SPEC_COUNT_SUFFIX.match(chunk)
        m_pre = _SPEC_COUNT_PREFIX.match(chunk)
        if m_suf:
            key = m_suf.group(1).strip()
            count = int(m_suf.group(2))
        elif m_pre:
            count = int(m_pre.group(1))
            key = m_pre.group(2).strip()
        norm_key = "_".join(key.lower().replace("-", " ").split())
        if norm_key:
            entries.append((norm_key, max(1, min(6, count))))
    return entries or [("hostile", 1)]


def _parse_adversary_attacks(entry: dict[str, Any]) -> tuple[CombatAttack, ...]:
    raw_attacks = entry.get("attacks")
    if isinstance(raw_attacks, list) and raw_attacks:
        return tuple(CombatAttack.from_dict(a) for a in raw_attacks if isinstance(a, dict))

    # Backwards-compatible fallback for flat attack_bonus + damage entries.
    dmg_expr = str(entry.get("damage", "1d6"))
    try:
        count, sides, bonus = parse_dice(dmg_expr)
        dmg_dice = f"{count}d{sides}"
    except ValueError:
        dmg_dice, bonus = "1d6", 0
    return (
        CombatAttack(
            name=str(entry.get("attack_name", "Strike")),
            attack_bonus=int(entry.get("attack_bonus", 3)),
            damage_dice=dmg_dice,
            damage_bonus=bonus,
            damage_type=str(entry.get("damage_type", "")),
            range_band=normalize_range_band(str(entry.get("range_band", "engaged"))),
        ),
    )


def build_adversary_combatant(
    key: str,
    catalog: dict[str, dict[str, Any]],
    *,
    instance_id: str,
    suffix: str = "",
    party_level: int = 1,
) -> Combatant:
    """Build a 5e enemy Combatant from catalog, or a level-scaled fallback if unknown."""
    entry = catalog.get(key)
    if isinstance(entry, dict):
        base_name = str(entry.get("name") or key.replace("_", " ").title())
        role = str(entry.get("role", "bruiser")).lower()
        hp = max(1, int(entry.get("hp", 12)))
        ac = max(8, int(entry.get("ac", 12)))
        dex_mod = int(entry.get("dex_mod", 1))
        attacks = _parse_adversary_attacks(entry)
    else:
        lvl = max(1, int(party_level))
        base_name = key.replace("_", " ").title() or "Hostile"
        role = "bruiser"
        hp = 10 + 6 * lvl
        ac = 12 + (lvl // 4)
        dex_mod = 1 + (lvl // 5)
        attacks = (
            CombatAttack(
                name="Strike",
                attack_bonus=3 + (lvl // 2),
                damage_dice="1d6",
                damage_bonus=1 + (lvl // 3),
                damage_type="bludgeoning",
                range_band="engaged",
            ),
        )

    start_band = "far" if role in ("caster", "ranged") else "near"
    return Combatant(
        id=instance_id,
        name=f"{base_name}{suffix}",
        side="enemy",
        dex_mod=dex_mod,
        range_band=start_band,
        hp=hp,
        max_hp=hp,
        ac=ac,
        role=role,
        attacks=attacks,
        source_key=key,
    )


def _combatant_from_character(
    char: CharacterState,
    *,
    side: str,
) -> Combatant:
    sheet = char.sheet
    if sheet is not None:
        dex_mod = sheet.ability_mod("dex")
        hp = char.current_hp if char.current_hp is not None else sheet.max_hp
        max_hp = sheet.max_hp
        ac = sheet.ac
        attacks = tuple(CombatAttack.from_sheet_attack(sheet, a) for a in sheet.attacks)
        cls_lower = sheet.class_name.lower()
        if cls_lower in ("wizard", "sorcerer", "warlock", "bard", "cleric", "druid"):
            role = "caster"
        elif cls_lower == "ranger":
            role = "ranged"
        else:
            role = "bruiser"
        start_band = "near"
    else:
        dex_mod = 1
        hp = char.current_hp if char.current_hp is not None else 10
        max_hp = hp
        ac = 12
        attacks = (CombatAttack("Unarmed Strike", 2, "1d4", 0, "bludgeoning", "engaged"),)
        role = "bruiser"
        start_band = "near"

    if not attacks:
        attacks = (CombatAttack("Unarmed Strike", 2, "1d4", 0, "bludgeoning", "engaged"),)

    return Combatant(
        id=char.id,
        name=char.name,
        side=side,
        dex_mod=dex_mod,
        range_band=start_band,
        hp=hp,
        max_hp=max_hp,
        ac=ac,
        role=role,
        attacks=attacks,
        dead=char.dead,
    )


def start_combat(
    game_state: GameState,
    adversary_spec: str | None,
    catalog: dict[str, dict[str, Any]],
    *,
    rng: random.Random | None = None,
) -> CombatEncounter:
    """Create a CombatEncounter, roll 5e Initiative for all combatants, and sort turn order."""
    gen = rng if rng is not None else random.Random()
    combatants: list[Combatant] = []

    party_level = 1
    if game_state.protagonist is not None:
        if game_state.protagonist.sheet is not None:
            party_level = game_state.protagonist.sheet.level
        combatants.append(_combatant_from_character(game_state.protagonist, side="player"))

    for char in game_state.characters.values():
        if not char.dead:
            combatants.append(_combatant_from_character(char, side="companion"))

    enemy_idx = 0
    for key, count in parse_adversary_spec(adversary_spec):
        for n in range(1, count + 1):
            enemy_idx += 1
            suffix = f" #{n}" if count > 1 else ""
            combatants.append(
                build_adversary_combatant(
                    key,
                    catalog,
                    instance_id=f"enemy_{enemy_idx}",
                    suffix=suffix,
                    party_level=party_level,
                )
            )

    for c in combatants:
        char = _char_state_for(c, game_state)
        exhaustion = char.exhaustion if char is not None else 0
        init_res = resolve_initiative(c.id, c.dex_mod, exhaustion=exhaustion, rng=gen)
        c.initiative = init_res.total

    combatants.sort(key=lambda c: (c.initiative, c.dex_mod, 1 if c.side == "player" else 0), reverse=True)
    return CombatEncounter(round_num=1, turn_index=0, order=combatants, active=True)


def legal_moves_for_combatant(
    encounter: CombatEncounter,
    actor: Combatant,
    game_state: GameState,
) -> list[LegalMove]:
    """Return every legal 5e combat action for actor on their current turn."""
    for c in encounter.order:
        sync_combatant_from_state(c, game_state)
    if not actor.is_standing:
        return []

    opponents = encounter.living_enemies() if actor.is_party else encounter.standing_party()
    moves: list[LegalMove] = []

    for idx, atk in enumerate(actor.attacks):
        for target in opponents:
            dist = pair_distance(actor.range_band, target.range_band)
            if can_reach(atk.range_band, dist):
                bonus_str = f"+{atk.attack_bonus}" if atk.attack_bonus >= 0 else str(atk.attack_bonus)
                dmg_bonus = f"+{atk.damage_bonus}" if atk.damage_bonus > 0 else (
                    f"-{abs(atk.damage_bonus)}" if atk.damage_bonus < 0 else ""
                )
                note = " [disadvantage in melee]" if (
                    atk.range_band != "engaged" and dist == "engaged"
                ) else ""
                moves.append(
                    LegalMove(
                        id=f"attack_{idx}_{target.id}",
                        kind="attack",
                        label=f"Attack {target.name} with {atk.name} ({bonus_str}, {atk.damage_dice}{dmg_bonus}){note}",
                        target_id=target.id,
                        attack_index=idx,
                    )
                )

    any_engaged_opp = any(o.range_band == "engaged" for o in opponents)
    if opponents and (actor.range_band != "engaged" or not any_engaged_opp):
        moves.append(
            LegalMove(
                id="move_closer",
                kind="move_closer",
                label="Close distance toward the front line",
            )
        )

    if actor.range_band != "far":
        provokes_oa = actor.range_band == "engaged" and any(
            o.range_band == "engaged" and any(a.range_band == "engaged" for a in o.attacks)
            for o in opponents
        )
        oa_note = " [provokes Opportunity Attack]" if provokes_oa else ""
        moves.append(
            LegalMove(
                id="move_back",
                kind="move_back",
                label=f"Fall back to {step_back(actor.range_band)} range{oa_note}",
            )
        )

    if actor.is_party:
        for ally in encounter.downed_party():
            if ally.id == actor.id:
                continue
            char = _char_state_for(ally, game_state)
            if char is not None and not char.stable and not char.dead:
                moves.append(
                    LegalMove(
                        id=f"stabilize_{ally.id}",
                        kind="stabilize",
                        label=f"Stabilize {ally.name} (Medicine DC 10)",
                        target_id=ally.id,
                    )
                )

        for target in opponents:
            moves.append(
                LegalMove(
                    id=f"help_{target.id}",
                    kind="help",
                    label=f"Help an ally against {target.name} (grants Advantage)",
                    target_id=target.id,
                )
            )

    moves.append(
        LegalMove(
            id="dodge",
            kind="dodge",
            label="Dodge (attacks against you have Disadvantage until next turn)",
        )
    )

    if actor.side == "player":
        moves.append(
            LegalMove(
                id="flee",
                kind="flee",
                label="Flee combat (Acrobatics/Athletics DC 12)",
            )
        )

    return moves


def resolve_downed_turn(
    encounter: CombatEncounter,
    actor: Combatant,
    game_state: GameState,
    *,
    rng: random.Random | None = None,
) -> CombatEvent | None:
    """Resolve a 5e Death Saving Throw for a downed party member at 0 HP."""
    char = _char_state_for(actor, game_state)
    if char is None or char.dead or (char.current_hp is not None and char.current_hp > 0):
        return None
    if char.stable:
        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="death_save",
            summary=f"{actor.name} remains unconscious and stable (0 HP).",
        )

    gen = rng if rng is not None else random.Random()
    res: DeathSaveResult = resolve_death_save(
        current_successes=char.death_save_successes,
        current_failures=char.death_save_failures,
        exhaustion=char.exhaustion,
        rng=gen,
    )
    char.apply_death_save(res)
    sync_combatant_from_state(actor, game_state)

    receipt = res.format_receipt()
    if res.regained_hp:
        summary = f"{actor.name} rolled a natural 20 on their death save and regains 1 HP!"
    elif res.dead:
        summary = f"{actor.name} suffered a third death save failure."
    elif res.stabilized:
        summary = f"{actor.name} stabilized at 0 HP."
    else:
        summary = f"{actor.name} death save ({res.total_successes}S/{res.total_failures}F)."

    return CombatEvent(
        round_num=encounter.round_num,
        actor_id=actor.id,
        actor_name=actor.name,
        side=actor.side,
        kind="death_save",
        summary=summary,
        receipt=receipt,
        log_record={
            "source": "combat",
            "round": encounter.round_num,
            "actor": actor.name,
            **res.to_dict(),
        },
    )


def resolve_combat_move(
    encounter: CombatEncounter,
    actor: Combatant,
    move: LegalMove,
    game_state: GameState,
    *,
    rng: random.Random | None = None,
    reroll_attack_fn: Callable[[AttackResult], bool] | None = None,
    callout: str = "",
) -> CombatEvent:
    """Resolve one legal combat move, mutating encounter and game_state."""
    gen = rng if rng is not None else random.Random()
    actor.dodging = False
    char = _char_state_for(actor, game_state)
    exhaustion = char.exhaustion if char is not None else 0

    if move.kind == "attack":
        target = encounter.by_id(move.target_id)
        atk = actor.attacks[move.attack_index]
        assert target is not None, f"Unknown attack target: {move.target_id}"

        dist = pair_distance(actor.range_band, target.range_band)
        ranged_in_melee = atk.range_band != "engaged" and dist == "engaged"
        adv = target.helped_against
        dis = target.dodging or ranged_in_melee
        target.helped_against = False

        res = resolve_attack(
            atk.attack_bonus,
            target.ac,
            atk.damage_dice,
            damage_bonus=atk.damage_bonus,
            attack_name=atk.name,
            damage_type=atk.damage_type,
            advantage=adv,
            disadvantage=dis,
            exhaustion=exhaustion,
            rng=gen,
        )

        used_inspiration = False
        if (
            not res.hit
            and char is not None
            and char.heroic_inspiration
            and reroll_attack_fn is not None
            and reroll_attack_fn(res)
        ):
            char.heroic_inspiration = False
            used_inspiration = True
            res = reroll_attack_with_inspiration(res, rng=gen)

        dmg_applied = 0
        if res.hit:
            dmg_applied = _apply_damage(target, res.damage_total, game_state, critical=res.critical)

        status_suffix = ""
        if target.dead:
            status_suffix = f" ({target.name} falls!)"
        elif target.hp == 0:
            status_suffix = f" ({target.name} drops to 0 HP!)"
        else:
            status_suffix = f" ({target.name}: {target.hp}/{target.max_hp} HP)"

        if res.hit:
            summary = f"{actor.name} hits {target.name} with {atk.name} for {res.damage_total} damage{status_suffix}"
        else:
            summary = f"{actor.name} misses {target.name} with {atk.name}."

        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="attack",
            summary=summary,
            receipt=res.format_receipt(),
            callout=callout,
            log_record={
                "source": "combat",
                "round": encounter.round_num,
                "actor": actor.name,
                "target": target.name,
                "damage_applied": dmg_applied,
                "used_inspiration": used_inspiration,
                **res.to_dict(),
            },
        )

    if move.kind == "move_closer":
        opponents = encounter.living_enemies() if actor.is_party else encounter.standing_party()
        if actor.range_band != "engaged":
            before = actor.range_band
            actor.range_band = step_closer(actor.range_band)
            if actor.range_band == "engaged" and not any(o.range_band == "engaged" for o in opponents):
                near_opp = next((o for o in opponents if o.range_band == "near"), None)
                if near_opp is not None:
                    near_opp.range_band = "engaged"
                    summary = f"{actor.name} closes from {before} and engages {near_opp.name}."
                else:
                    summary = f"{actor.name} closes from {before} to {actor.range_band} range."
            else:
                summary = f"{actor.name} closes from {before} to {actor.range_band} range."
        else:
            # Actor is already on the front line; pull the closest non-engaged opponent into reach.
            closest = min(opponents, key=lambda o: _BAND_IDX[normalize_range_band(o.range_band)], default=None)
            if closest is not None and closest.range_band != "engaged":
                before = closest.range_band
                closest.range_band = step_closer(closest.range_band)
                summary = f"{actor.name} presses forward, closing the gap on {closest.name} ({before} -> {closest.range_band})."
            else:
                summary = f"{actor.name} holds the front line."
        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="move_closer",
            summary=summary,
            callout=callout,
            log_record={
                "source": "combat",
                "round": encounter.round_num,
                "actor": actor.name,
                "kind": "move_closer",
                "range_band": actor.range_band,
            },
        )

    if move.kind == "move_back":
        before = actor.range_band
        opponents = encounter.living_enemies() if actor.is_party else encounter.standing_party()
        oa_receipt = ""
        oa_summary = ""
        oa_log: dict[str, Any] = {}
        if before == "engaged":
            threat = next(
                (
                    (o, next(a for a in o.attacks if a.range_band == "engaged"))
                    for o in opponents
                    if o.range_band == "engaged"
                    and any(a.range_band == "engaged" for a in o.attacks)
                ),
                None,
            )
            if threat is not None:
                opp, melee_atk = threat
                opp_char = _char_state_for(opp, game_state)
                opp_exh = opp_char.exhaustion if opp_char is not None else 0
                oa_res = resolve_attack(
                    melee_atk.attack_bonus,
                    actor.ac,
                    melee_atk.damage_dice,
                    damage_bonus=melee_atk.damage_bonus,
                    attack_name=f"{melee_atk.name} (Opportunity Attack)",
                    damage_type=melee_atk.damage_type,
                    exhaustion=opp_exh,
                    rng=gen,
                )
                oa_receipt = oa_res.format_receipt()
                oa_dmg = 0
                if oa_res.hit:
                    oa_dmg = _apply_damage(
                        actor, oa_res.damage_total, game_state, critical=oa_res.critical
                    )
                    oa_summary = (
                        f" {opp.name}'s Opportunity Attack hits for {oa_res.damage_total} damage"
                        + (
                            f" ({actor.name} falls!)"
                            if actor.dead
                            else (
                                f" ({actor.name} drops to 0 HP!)"
                                if actor.hp == 0
                                else f" ({actor.name}: {actor.hp}/{actor.max_hp} HP)."
                            )
                        )
                    )
                else:
                    oa_summary = f" {opp.name}'s Opportunity Attack misses."
                oa_log = {
                    "opportunity_attack": {
                        "attacker": opp.name,
                        "damage_applied": oa_dmg,
                        **oa_res.to_dict(),
                    }
                }

        if actor.is_standing:
            actor.range_band = step_back(before)
            summary = f"{actor.name} falls back from {before} to {actor.range_band} range.{oa_summary}"
        else:
            summary = f"{actor.name} tries to fall back from {before} range.{oa_summary}"
        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="move_back",
            summary=summary,
            receipt=oa_receipt,
            callout=callout,
            log_record={
                "source": "combat",
                "round": encounter.round_num,
                "actor": actor.name,
                "kind": "move_back",
                "range_band": actor.range_band,
                **oa_log,
            },
        )

    if move.kind == "dodge":
        actor.dodging = True
        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="dodge",
            summary=f"{actor.name} takes the Dodge action.",
            callout=callout,
            log_record={"source": "combat", "round": encounter.round_num, "actor": actor.name, "kind": "dodge"},
        )

    if move.kind == "help":
        target = encounter.by_id(move.target_id)
        if target is not None:
            target.helped_against = True
            target_name = target.name
        else:
            target_name = "the enemy"
        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="help",
            summary=f"{actor.name} creates an opening against {target_name} (next ally attack has Advantage).",
            callout=callout,
            log_record={
                "source": "combat",
                "round": encounter.round_num,
                "actor": actor.name,
                "target": target_name,
                "kind": "help",
            },
        )

    if move.kind == "stabilize":
        ally = encounter.by_id(move.target_id)
        ally_char = _char_state_for(ally, game_state) if ally is not None else None
        if char is not None and char.sheet is not None:
            res = resolve_skill_check(char.sheet, "medicine", 10, exhaustion=exhaustion, rng=gen)
        else:
            res = resolve_check(0, 10, label="Medicine", ability="wis", kind="skill_check", exhaustion=exhaustion, rng=gen)
        if res.success and ally_char is not None and not ally_char.dead:
            ally_char.stable = True
            summary = f"{actor.name} stabilizes {ally_char.name}!"
        else:
            name = ally.name if ally is not None else "ally"
            summary = f"{actor.name} fails to stabilize {name}."
        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="stabilize",
            summary=summary,
            receipt=res.format_receipt(),
            callout=callout,
            log_record={
                "source": "combat",
                "round": encounter.round_num,
                "actor": actor.name,
                "target": ally.name if ally is not None else "",
                **res.to_dict(),
            },
        )

    if move.kind == "flee":
        if char is not None and char.sheet is not None:
            mod = max(char.sheet.skill_modifier("acrobatics"), char.sheet.skill_modifier("athletics"))
        else:
            mod = actor.dex_mod
        res = resolve_check(mod, 12, label="Flee", ability="dex", kind="skill_check", exhaustion=exhaustion, rng=gen)
        if res.success:
            encounter.active = False
            encounter.outcome = "fled"
            summary = f"{actor.name} breaks away and escapes the fight."
        else:
            summary = f"{actor.name} tries to break away but cannot shake pursuit."
        return CombatEvent(
            round_num=encounter.round_num,
            actor_id=actor.id,
            actor_name=actor.name,
            side=actor.side,
            kind="flee",
            summary=summary,
            receipt=res.format_receipt(),
            callout=callout,
            log_record={
                "source": "combat",
                "round": encounter.round_num,
                "actor": actor.name,
                **res.to_dict(),
            },
        )

    raise ValueError(f"Unsupported move kind: {move.kind!r}")


def check_combat_end(encounter: CombatEncounter, game_state: GameState) -> str:
    """Check and update encounter.outcome ('victory', 'defeat', 'fled', or '')."""
    for c in encounter.order:
        sync_combatant_from_state(c, game_state)

    if not encounter.active and encounter.outcome:
        return encounter.outcome

    if not encounter.living_enemies():
        encounter.active = False
        encounter.outcome = "victory"
        return "victory"

    pc = encounter.protagonist_combatant()
    pc_dead = pc is not None and pc.dead
    no_standing_party = not encounter.standing_party()
    if pc_dead or no_standing_party:
        encounter.active = False
        encounter.outcome = "defeat"
        return "defeat"

    return ""


def apply_costly_defeat(game_state: GameState) -> str:
    """Apply fail-forward costly defeat instead of a dead-end game over.

    Restores protagonist to 1 HP (not dead), adds 1 level of Exhaustion, and
    advances the first non-full campaign clock if one is tracked.
    """
    costs: list[str] = []
    pc = game_state.protagonist
    if pc is not None:
        pc.dead = False
        pc.death_save_successes = 0
        pc.death_save_failures = 0
        pc.stable = False
        pc.current_hp = 1
        if pc.exhaustion < 5:
            pc.gain_exhaustion(1)
            costs.append(f"{pc.name} survives at 1 HP (+1 Exhaustion, now {pc.exhaustion})")
        else:
            costs.append(f"{pc.name} survives at 1 HP (Exhaustion remains at {pc.exhaustion})")

    for clock_name, info in game_state.clocks.items():
        if info.get("filled", 0) < info.get("segments", 4):
            full = game_state.advance_clock(clock_name, 1)
            costs.append(
                f"Clock '{clock_name}' advances to {info['filled']}/{info['segments']}"
                + (" (FULL!)" if full else "")
            )
            break

    return "; ".join(costs) if costs else "Defeated at a heavy cost."


def format_combat_hud(encounter: CombatEncounter, game_state: GameState) -> str:
    """Render a compact terminal HUD showing round, turn order, HP, AC, and range bands."""
    for c in encounter.order:
        sync_combatant_from_state(c, game_state)

    current = encounter.current_combatant()
    lines = [f"=== Combat — Round {encounter.round_num} ==="]
    for c in encounter.order:
        marker = ">" if (encounter.active and current is not None and c.id == current.id) else " "
        if c.dead:
            hp_part = "DEAD"
        elif c.hp == 0:
            char = _char_state_for(c, game_state)
            if char is not None and char.stable:
                hp_part = "0 HP (stable)"
            elif char is not None:
                hp_part = f"0 HP ({char.death_save_successes}S/{char.death_save_failures}F)"
            else:
                hp_part = "0 HP"
        else:
            hp_part = f"HP {c.hp}/{c.max_hp}"
        flags: list[str] = []
        if c.dodging:
            flags.append("dodging")
        if c.helped_against:
            flags.append("exposed")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        lines.append(
            f" {marker} [{c.initiative:>2}] {c.name} ({c.side}) — {hp_part} | AC {c.ac} | {c.range_band}{flag_str}"
        )
    if encounter.tactical_orders:
        orders = "; ".join(f"{k}: {v}" for k, v in encounter.tactical_orders.items())
        lines.append(f"Orders: {orders}")
    return "\n".join(lines)


def format_combat_context_for_gm(
    encounter: CombatEncounter,
    game_state: GameState,
    events: list[CombatEvent],
    *,
    defeat_note: str = "",
) -> str:
    """Format resolved combat mechanics and current HUD for the GM prompt."""
    lines = [format_combat_hud(encounter, game_state)]
    if events:
        lines.append("\nResolved actions this beat (authoritative — narrate these exact outcomes):")
        for ev in events:
            line = f"- {ev.summary}"
            if ev.receipt:
                line += f" [{ev.receipt}]"
            if ev.callout:
                line += f' (callout: "{ev.callout}")'
            lines.append(line)

    if encounter.outcome == "victory":
        lines.append(
            "\nCombat ended in VICTORY (all enemies down). Narrate the end of the fight "
            "and emit [COMBAT_END]."
        )
    elif encounter.outcome == "fled":
        lines.append(
            "\nCombat ended — the player ESCAPED. Narrate the getaway and emit [COMBAT_END]."
        )
    elif encounter.outcome == "defeat":
        lines.append(
            f"\nCombat ended in COSTLY DEFEAT ({defeat_note}). Do NOT kill off the campaign — "
            "fail forward (captured, robbed, left for dead, or rescued at a steep price) "
            "and emit [COMBAT_END]."
        )
    else:
        lines.append(
            "\nNarrate the resolved actions tightly in 2-4 sentences without rolling dice "
            "or inventing HP/damage numbers."
        )
    return "\n".join(lines)
