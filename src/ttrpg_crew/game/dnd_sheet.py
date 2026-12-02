"""D&D 5e (SRD 5.2.1) character sheets, skill/ability tables, and class defaults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

ABILITIES: tuple[str, ...] = ("str", "dex", "con", "int", "wis", "cha")

_ABILITY_ALIASES: dict[str, str] = {
    "str": "str",
    "strength": "str",
    "dex": "dex",
    "dexterity": "dex",
    "con": "con",
    "constitution": "con",
    "int": "int",
    "intelligence": "int",
    "wis": "wis",
    "wisdom": "wis",
    "cha": "cha",
    "charisma": "cha",
}

SKILLS: dict[str, str] = {
    "acrobatics": "dex",
    "animal_handling": "wis",
    "arcana": "int",
    "athletics": "str",
    "deception": "cha",
    "history": "int",
    "insight": "wis",
    "intimidation": "cha",
    "investigation": "int",
    "medicine": "wis",
    "nature": "int",
    "perception": "wis",
    "performance": "cha",
    "persuasion": "cha",
    "religion": "int",
    "sleight_of_hand": "dex",
    "stealth": "dex",
    "survival": "wis",
}


def normalize_ability(name: str) -> str:
    """Return canonical 3-letter ability key ('str'..'cha'), or raise ValueError."""
    key = (name or "").strip().lower()
    if key in _ABILITY_ALIASES:
        return _ABILITY_ALIASES[key]
    raise ValueError(f"Unknown D&D ability: {name!r}")


def normalize_skill(name: str) -> str:
    """Return canonical snake_case skill key, or raise ValueError."""
    key = "_".join((name or "").strip().lower().replace("-", " ").split())
    if key in SKILLS:
        return key
    raise ValueError(f"Unknown D&D skill: {name!r}")


def ability_modifier(score: int) -> int:
    return (int(score) - 10) // 2


def proficiency_bonus(level: int) -> int:
    return ((max(1, int(level)) - 1) // 4) + 2


@dataclass(frozen=True)
class AttackProfile:
    name: str
    ability: str
    damage_dice: str
    damage_type: str = ""
    range_band: str = "engaged"  # "engaged" | "near" | "far"
    proficient: bool = True
    add_ability_to_damage: bool = True
    attack_bonus_override: int | None = None
    damage_bonus_override: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ability": self.ability,
            "damage_dice": self.damage_dice,
            "damage_type": self.damage_type,
            "range_band": self.range_band,
            "proficient": self.proficient,
            "add_ability_to_damage": self.add_ability_to_damage,
            "attack_bonus_override": self.attack_bonus_override,
            "damage_bonus_override": self.damage_bonus_override,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AttackProfile:
        return cls(
            name=str(data["name"]),
            ability=normalize_ability(str(data.get("ability", "str"))),
            damage_dice=str(data["damage_dice"]),
            damage_type=str(data.get("damage_type", "")),
            range_band=str(data.get("range_band", "engaged")),
            proficient=bool(data.get("proficient", True)),
            add_ability_to_damage=bool(data.get("add_ability_to_damage", True)),
            attack_bonus_override=(
                int(data["attack_bonus_override"])
                if data.get("attack_bonus_override") is not None
                else None
            ),
            damage_bonus_override=(
                int(data["damage_bonus_override"])
                if data.get("damage_bonus_override") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class CharacterSheet:
    name: str
    class_name: str = ""
    level: int = 1
    ability_scores: dict[str, int] = None  # type: ignore[assignment]
    max_hp: int = 10
    ac: int = 12
    hit_die: int = 8
    save_proficiencies: tuple[str, ...] = ()
    skill_proficiencies: tuple[str, ...] = ()
    skill_expertise: tuple[str, ...] = ()
    attacks: tuple[AttackProfile, ...] = ()
    spell_slots: dict[int, int] = None  # type: ignore[assignment]
    pact_magic: bool = False
    speed: int = 30

    def __post_init__(self) -> None:
        scores = {a: 10 for a in ABILITIES}
        if self.ability_scores:
            for k, v in self.ability_scores.items():
                scores[normalize_ability(k)] = int(v)
        object.__setattr__(self, "ability_scores", scores)

        slots: dict[int, int] = {}
        if self.spell_slots:
            for lvl, count in self.spell_slots.items():
                lvl_int, count_int = int(lvl), int(count)
                if lvl_int >= 1 and count_int > 0:
                    slots[lvl_int] = count_int
        object.__setattr__(self, "spell_slots", slots)
        object.__setattr__(self, "level", max(1, int(self.level)))
        object.__setattr__(self, "max_hp", max(1, int(self.max_hp)))
        object.__setattr__(
            self,
            "save_proficiencies",
            tuple(dict.fromkeys(normalize_ability(a) for a in self.save_proficiencies)),
        )
        object.__setattr__(
            self,
            "skill_proficiencies",
            tuple(dict.fromkeys(normalize_skill(s) for s in self.skill_proficiencies)),
        )
        object.__setattr__(
            self,
            "skill_expertise",
            tuple(dict.fromkeys(normalize_skill(s) for s in self.skill_expertise)),
        )

    @property
    def proficiency_bonus(self) -> int:
        return proficiency_bonus(self.level)

    @property
    def initiative_bonus(self) -> int:
        return self.ability_mod("dex")

    @property
    def passive_perception(self) -> int:
        return 10 + self.skill_modifier("perception")

    def ability_mod(self, ability: str) -> int:
        return ability_modifier(self.ability_scores[normalize_ability(ability)])

    def save_modifier(self, ability: str) -> int:
        key = normalize_ability(ability)
        bonus = self.proficiency_bonus if key in self.save_proficiencies else 0
        return self.ability_mod(key) + bonus

    def skill_modifier(self, skill: str) -> int:
        key = normalize_skill(skill)
        base = self.ability_mod(SKILLS[key])
        if key in self.skill_expertise:
            return base + 2 * self.proficiency_bonus
        if key in self.skill_proficiencies:
            return base + self.proficiency_bonus
        return base

    def attack_bonus(self, attack: AttackProfile) -> int:
        if attack.attack_bonus_override is not None:
            return attack.attack_bonus_override
        prof = self.proficiency_bonus if attack.proficient else 0
        return self.ability_mod(attack.ability) + prof

    def damage_bonus(self, attack: AttackProfile) -> int:
        if attack.damage_bonus_override is not None:
            return attack.damage_bonus_override
        return self.ability_mod(attack.ability) if attack.add_ability_to_damage else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "class_name": self.class_name,
            "level": self.level,
            "ability_scores": dict(self.ability_scores),
            "max_hp": self.max_hp,
            "ac": self.ac,
            "hit_die": self.hit_die,
            "save_proficiencies": list(self.save_proficiencies),
            "skill_proficiencies": list(self.skill_proficiencies),
            "skill_expertise": list(self.skill_expertise),
            "attacks": [a.to_dict() for a in self.attacks],
            "spell_slots": {str(k): v for k, v in self.spell_slots.items()},
            "pact_magic": self.pact_magic,
            "speed": self.speed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharacterSheet:
        attacks = tuple(AttackProfile.from_dict(a) for a in (data.get("attacks") or ()))
        return cls(
            name=str(data.get("name", "Adventurer")),
            class_name=str(data.get("class_name", "")),
            level=int(data.get("level", 1)),
            ability_scores=dict(data.get("ability_scores") or {}),
            max_hp=int(data.get("max_hp", 10)),
            ac=int(data.get("ac", 12)),
            hit_die=int(data.get("hit_die", 8)),
            save_proficiencies=tuple(data.get("save_proficiencies") or ()),
            skill_proficiencies=tuple(data.get("skill_proficiencies") or ()),
            skill_expertise=tuple(data.get("skill_expertise") or ()),
            attacks=attacks,
            spell_slots={int(k): int(v) for k, v in (data.get("spell_slots") or {}).items()},
            pact_magic=bool(data.get("pact_magic", False)),
            speed=int(data.get("speed", 30)),
        )


# Level-1 SRD 5.2.1 defaults used when a character profile omits an explicit `sheet:` block.
CLASS_DEFAULTS: dict[str, dict[str, Any]] = {
    "barbarian": {
        "hit_die": 12,
        "ac": 14,
        "ability_scores": {"str": 15, "dex": 13, "con": 14, "int": 8, "wis": 12, "cha": 10},
        "save_proficiencies": ("str", "con"),
        "skill_proficiencies": ("athletics", "perception"),
        "attacks": (
            AttackProfile("Greataxe", "str", "1d12", "slashing", "engaged"),
            AttackProfile("Handaxe", "str", "1d6", "slashing", "near"),
        ),
        "spell_slots": {},
    },
    "bard": {
        "hit_die": 8,
        "ac": 13,
        "ability_scores": {"str": 8, "dex": 14, "con": 13, "int": 12, "wis": 10, "cha": 15},
        "save_proficiencies": ("dex", "cha"),
        "skill_proficiencies": ("persuasion", "deception", "performance"),
        "attacks": (
            AttackProfile("Rapier", "dex", "1d8", "piercing", "engaged"),
            AttackProfile("Vicious Mockery", "cha", "1d4", "psychic", "near", add_ability_to_damage=False),
        ),
        "spell_slots": {1: 2},
    },
    "cleric": {
        "hit_die": 8,
        "ac": 16,
        "ability_scores": {"str": 13, "dex": 10, "con": 14, "int": 8, "wis": 15, "cha": 12},
        "save_proficiencies": ("wis", "cha"),
        "skill_proficiencies": ("insight", "medicine"),
        "attacks": (
            AttackProfile("Mace", "str", "1d6", "bludgeoning", "engaged"),
            AttackProfile("Sacred Flame", "wis", "1d8", "radiant", "near", add_ability_to_damage=False),
        ),
        "spell_slots": {1: 2},
    },
    "druid": {
        "hit_die": 8,
        "ac": 13,
        "ability_scores": {"str": 8, "dex": 13, "con": 14, "int": 12, "wis": 15, "cha": 10},
        "save_proficiencies": ("int", "wis"),
        "skill_proficiencies": ("nature", "perception"),
        "attacks": (
            AttackProfile("Quarterstaff", "str", "1d6", "bludgeoning", "engaged"),
            AttackProfile("Produce Flame", "wis", "1d8", "fire", "near", add_ability_to_damage=False),
        ),
        "spell_slots": {1: 2},
    },
    "fighter": {
        "hit_die": 10,
        "ac": 16,
        "ability_scores": {"str": 15, "dex": 13, "con": 14, "int": 8, "wis": 12, "cha": 10},
        "save_proficiencies": ("str", "con"),
        "skill_proficiencies": ("athletics", "intimidation"),
        "attacks": (
            AttackProfile("Longsword", "str", "1d8", "slashing", "engaged"),
            AttackProfile("Javelin", "str", "1d6", "piercing", "near"),
        ),
        "spell_slots": {},
    },
    "monk": {
        "hit_die": 8,
        "ac": 14,
        "ability_scores": {"str": 10, "dex": 15, "con": 13, "int": 8, "wis": 14, "cha": 12},
        "save_proficiencies": ("str", "dex"),
        "skill_proficiencies": ("acrobatics", "stealth"),
        "attacks": (
            AttackProfile("Unarmed Strike", "dex", "1d6", "bludgeoning", "engaged"),
            AttackProfile("Dart", "dex", "1d4", "piercing", "near"),
        ),
        "spell_slots": {},
    },
    "paladin": {
        "hit_die": 10,
        "ac": 16,
        "ability_scores": {"str": 15, "dex": 10, "con": 13, "int": 8, "wis": 12, "cha": 14},
        "save_proficiencies": ("wis", "cha"),
        "skill_proficiencies": ("athletics", "persuasion"),
        "attacks": (
            AttackProfile("Longsword", "str", "1d8", "slashing", "engaged"),
            AttackProfile("Javelin", "str", "1d6", "piercing", "near"),
        ),
        "spell_slots": {1: 2},
    },
    "ranger": {
        "hit_die": 10,
        "ac": 14,
        "ability_scores": {"str": 12, "dex": 15, "con": 13, "int": 8, "wis": 14, "cha": 10},
        "save_proficiencies": ("str", "dex"),
        "skill_proficiencies": ("perception", "stealth", "survival"),
        "attacks": (
            AttackProfile("Shortsword", "dex", "1d6", "piercing", "engaged"),
            AttackProfile("Longbow", "dex", "1d8", "piercing", "far"),
        ),
        "spell_slots": {1: 2},
    },
    "rogue": {
        "hit_die": 8,
        "ac": 13,
        "ability_scores": {"str": 8, "dex": 15, "con": 13, "int": 14, "wis": 12, "cha": 10},
        "save_proficiencies": ("dex", "int"),
        "skill_proficiencies": ("stealth", "sleight_of_hand", "perception", "investigation"),
        "skill_expertise": ("stealth", "sleight_of_hand"),
        "attacks": (
            AttackProfile("Shortsword", "dex", "1d6", "piercing", "engaged"),
            AttackProfile("Shortbow", "dex", "1d6", "piercing", "far"),
        ),
        "spell_slots": {},
    },
    "sorcerer": {
        "hit_die": 6,
        "ac": 12,
        "ability_scores": {"str": 8, "dex": 14, "con": 13, "int": 10, "wis": 12, "cha": 15},
        "save_proficiencies": ("con", "cha"),
        "skill_proficiencies": ("arcana", "persuasion"),
        "attacks": (
            AttackProfile("Dagger", "dex", "1d4", "piercing", "engaged"),
            AttackProfile("Fire Bolt", "cha", "1d10", "fire", "far", add_ability_to_damage=False),
        ),
        "spell_slots": {1: 2},
    },
    "warlock": {
        "hit_die": 8,
        "ac": 13,
        "ability_scores": {"str": 8, "dex": 14, "con": 13, "int": 12, "wis": 10, "cha": 15},
        "save_proficiencies": ("wis", "cha"),
        "skill_proficiencies": ("arcana", "deception"),
        "attacks": (
            AttackProfile("Dagger", "dex", "1d4", "piercing", "engaged"),
            AttackProfile("Eldritch Blast", "cha", "1d10", "force", "far", add_ability_to_damage=False),
        ),
        "spell_slots": {1: 1},
        "pact_magic": True,
    },
    "wizard": {
        "hit_die": 6,
        "ac": 12,
        "ability_scores": {"str": 8, "dex": 14, "con": 13, "int": 15, "wis": 12, "cha": 10},
        "save_proficiencies": ("int", "wis"),
        "skill_proficiencies": ("arcana", "investigation"),
        "attacks": (
            AttackProfile("Quarterstaff", "str", "1d6", "bludgeoning", "engaged"),
            AttackProfile("Fire Bolt", "int", "1d10", "fire", "far", add_ability_to_damage=False),
        ),
        "spell_slots": {1: 2},
    },
}

_GENERIC_DEFAULT: dict[str, Any] = {
    "hit_die": 8,
    "ac": 12,
    "ability_scores": {"str": 12, "dex": 14, "con": 13, "int": 10, "wis": 12, "cha": 10},
    "save_proficiencies": ("dex", "wis"),
    "skill_proficiencies": ("perception", "stealth"),
    "attacks": (
        AttackProfile("Dagger", "dex", "1d4", "piercing", "engaged"),
        AttackProfile("Light Crossbow", "dex", "1d8", "piercing", "far"),
    ),
    "spell_slots": {},
}


def _default_max_hp(hit_die: int, level: int, con_score: int) -> int:
    con_mod = ability_modifier(con_score)
    per_level = (hit_die // 2) + 1
    hp = hit_die + con_mod + max(0, level - 1) * (per_level + con_mod)
    return max(level, hp)


def build_character_sheet(
    profile: dict[str, Any], *, fallback_name: str = "Adventurer"
) -> CharacterSheet:
    """Build a CharacterSheet from a YAML profile, filling missing stats from SRD class defaults."""
    sheet_cfg = profile.get("sheet") if isinstance(profile.get("sheet"), dict) else {}
    name = str(sheet_cfg.get("name") or profile.get("name") or fallback_name).strip() or fallback_name
    class_name = str(sheet_cfg.get("class_name") or profile.get("class_name") or "").strip()
    defaults = CLASS_DEFAULTS.get(class_name.lower(), _GENERIC_DEFAULT)

    level = max(1, int(sheet_cfg.get("level", profile.get("level", 1))))
    hit_die = int(sheet_cfg.get("hit_die", defaults["hit_die"]))

    scores = dict(defaults["ability_scores"])
    raw_scores = sheet_cfg.get("ability_scores")
    if isinstance(raw_scores, dict):
        for k, v in raw_scores.items():
            scores[normalize_ability(k)] = int(v)

    max_hp = (
        int(sheet_cfg["max_hp"])
        if "max_hp" in sheet_cfg and sheet_cfg["max_hp"] is not None
        else _default_max_hp(hit_die, level, scores["con"])
    )
    ac = int(sheet_cfg.get("ac", defaults["ac"]))

    save_profs = (
        tuple(sheet_cfg["save_proficiencies"])
        if "save_proficiencies" in sheet_cfg
        else tuple(defaults["save_proficiencies"])
    )
    skill_profs = (
        tuple(sheet_cfg["skill_proficiencies"])
        if "skill_proficiencies" in sheet_cfg
        else tuple(defaults["skill_proficiencies"])
    )
    skill_exp = (
        tuple(sheet_cfg["skill_expertise"])
        if "skill_expertise" in sheet_cfg
        else tuple(defaults.get("skill_expertise", ()))
    )

    if "attacks" in sheet_cfg and isinstance(sheet_cfg["attacks"], list):
        attacks = tuple(AttackProfile.from_dict(a) for a in sheet_cfg["attacks"])
    else:
        attacks = tuple(defaults["attacks"])

    raw_slots = sheet_cfg.get("spell_slots", defaults["spell_slots"])
    slots = {int(k): int(v) for k, v in raw_slots.items()} if isinstance(raw_slots, dict) else {}
    pact_magic = bool(sheet_cfg.get("pact_magic", defaults.get("pact_magic", False)))
    speed = int(sheet_cfg.get("speed", 30))

    return CharacterSheet(
        name=name,
        class_name=class_name,
        level=level,
        ability_scores=scores,
        max_hp=max_hp,
        ac=ac,
        hit_die=hit_die,
        save_proficiencies=save_profs,
        skill_proficiencies=skill_profs,
        skill_expertise=skill_exp,
        attacks=attacks,
        spell_slots=slots,
        pact_magic=pact_magic,
        speed=speed,
    )
