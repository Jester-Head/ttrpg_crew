"""In-memory game and character state for the active session."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ttrpg_crew.game.combat import CombatEncounter

from ttrpg_crew.game.dnd_resolver import (
    DeathSaveResult,
    LongRestResult,
    ShortRestResult,
)
from ttrpg_crew.game.dnd_sheet import CharacterSheet
from ttrpg_crew.lorebook.schema import LoreEffectTimer


@dataclass
class CharacterState:
    id: str
    name: str
    recent_turns: int = 0
    total_turns: int = 0
    conditions: list[str] = field(default_factory=list)
    unresolved_hooks: list[str] = field(default_factory=list)
    sheet: CharacterSheet | None = None
    current_hp: int | None = None
    temp_hp: int = 0
    used_spell_slots: dict[int, int] = field(default_factory=dict)
    hit_dice_remaining: int | None = None
    death_save_successes: int = 0
    death_save_failures: int = 0
    stable: bool = False
    dead: bool = False
    exhaustion: int = 0  # SRD 5.2.1: 0..6 (6 = dead)
    heroic_inspiration: bool = False
    # Kavath hook: Dreg Condition stage (0 = none, 1 = Fraying, 2 = Eroding, 3 = Calcined).
    dreg_stage: int = 0

    def __post_init__(self) -> None:
        if self.sheet is not None:
            if self.current_hp is None:
                self.current_hp = self.sheet.max_hp
            if self.hit_dice_remaining is None:
                self.hit_dice_remaining = self.sheet.level
        self.temp_hp = max(0, int(self.temp_hp))
        self.exhaustion = max(0, min(6, int(self.exhaustion)))
        if self.exhaustion >= 6:
            self.dead = True
        self.dreg_stage = max(0, min(3, int(self.dreg_stage)))

    def apply_damage(self, amount: int, *, critical: bool = False) -> int:
        """Apply damage (temp HP first), returning HP lost from current_hp."""
        dmg = max(0, int(amount))
        if dmg == 0 or self.current_hp is None or self.dead:
            return 0

        absorbed = min(self.temp_hp, dmg)
        self.temp_hp -= absorbed
        remaining = dmg - absorbed
        if remaining == 0:
            return 0

        if self.current_hp == 0:
            self.stable = False
            self.death_save_failures = min(3, self.death_save_failures + (2 if critical else 1))
            if self.death_save_failures >= 3:
                self.dead = True
            return 0

        before = self.current_hp
        self.current_hp = max(0, self.current_hp - remaining)
        if self.current_hp == 0:
            self.stable = False
        return before - self.current_hp

    def apply_healing(self, amount: int) -> int:
        """Restore HP up to max_hp (no-op if dead), returning HP actually regained."""
        heal = max(0, int(amount))
        if heal == 0 or self.current_hp is None or self.dead:
            return 0
        before = self.current_hp
        cap = self.sheet.max_hp if self.sheet is not None else before + heal
        self.current_hp = min(cap, before + heal)
        if self.current_hp > 0:
            self.death_save_successes = 0
            self.death_save_failures = 0
            self.stable = False
        return self.current_hp - before

    def add_condition(self, condition: str) -> None:
        cleaned = condition.strip()
        if cleaned and not any(c.casefold() == cleaned.casefold() for c in self.conditions):
            self.conditions.append(cleaned)

    def remove_condition(self, condition: str) -> None:
        target = condition.strip().casefold()
        self.conditions = [c for c in self.conditions if c.casefold() != target]

    def available_spell_slots(self) -> dict[int, int]:
        if self.sheet is None:
            return {}
        return {
            lvl: max(0, total - self.used_spell_slots.get(lvl, 0))
            for lvl, total in self.sheet.spell_slots.items()
        }

    def spend_spell_slot(self, level: int) -> bool:
        if self.sheet is None:
            return False
        lvl = int(level)
        total = self.sheet.spell_slots.get(lvl, 0)
        used = self.used_spell_slots.get(lvl, 0)
        if used >= total:
            return False
        self.used_spell_slots[lvl] = used + 1
        return True

    def gain_exhaustion(self, levels: int = 1) -> None:
        self.exhaustion = max(0, min(6, self.exhaustion + max(0, int(levels))))
        if self.exhaustion >= 6:
            self.dead = True

    def apply_death_save(self, result: DeathSaveResult) -> None:
        if result.regained_hp:
            self.apply_healing(result.regained_hp)
            return
        self.death_save_successes = result.total_successes
        self.death_save_failures = result.total_failures
        self.stable = result.stabilized
        if result.dead:
            self.dead = True

    def apply_short_rest(self, result: ShortRestResult) -> None:
        if result.hp_restored:
            self.apply_healing(result.hp_restored)
        if self.hit_dice_remaining is not None:
            self.hit_dice_remaining = max(0, self.hit_dice_remaining - result.dice_spent)
        for lvl, count in result.slots_restored.items():
            remaining = max(0, self.used_spell_slots.get(lvl, 0) - count)
            if remaining == 0:
                self.used_spell_slots.pop(lvl, None)
            else:
                self.used_spell_slots[lvl] = remaining

    def apply_long_rest(self, result: LongRestResult) -> None:
        if result.hp_restored:
            self.apply_healing(result.hp_restored)
        if self.hit_dice_remaining is not None:
            cap = self.sheet.level if self.sheet is not None else self.hit_dice_remaining + result.hit_dice_restored
            self.hit_dice_remaining = min(cap, self.hit_dice_remaining + result.hit_dice_restored)
        for lvl in list(result.slots_restored):
            self.used_spell_slots.pop(lvl, None)
        if result.exhaustion_removed:
            self.exhaustion = max(0, self.exhaustion - result.exhaustion_removed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "recent_turns": self.recent_turns,
            "total_turns": self.total_turns,
            "conditions": list(self.conditions),
            "unresolved_hooks": list(self.unresolved_hooks),
            "sheet": self.sheet.to_dict() if self.sheet is not None else None,
            "current_hp": self.current_hp,
            "temp_hp": self.temp_hp,
            "used_spell_slots": {str(k): v for k, v in self.used_spell_slots.items()},
            "hit_dice_remaining": self.hit_dice_remaining,
            "death_save_successes": self.death_save_successes,
            "death_save_failures": self.death_save_failures,
            "stable": self.stable,
            "dead": self.dead,
            "exhaustion": self.exhaustion,
            "heroic_inspiration": self.heroic_inspiration,
            "dreg_stage": self.dreg_stage,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharacterState:
        raw_sheet = data.get("sheet")
        sheet = CharacterSheet.from_dict(raw_sheet) if isinstance(raw_sheet, dict) else None
        raw_used = data.get("used_spell_slots") or {}
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            recent_turns=int(data.get("recent_turns", 0)),
            total_turns=int(data.get("total_turns", 0)),
            conditions=list(data.get("conditions") or ()),
            unresolved_hooks=list(data.get("unresolved_hooks") or ()),
            sheet=sheet,
            current_hp=data.get("current_hp"),
            temp_hp=int(data.get("temp_hp", 0)),
            used_spell_slots={int(k): int(v) for k, v in raw_used.items()},
            hit_dice_remaining=data.get("hit_dice_remaining"),
            death_save_successes=int(data.get("death_save_successes", 0)),
            death_save_failures=int(data.get("death_save_failures", 0)),
            stable=bool(data.get("stable", False)),
            dead=bool(data.get("dead", False)),
            exhaustion=int(data.get("exhaustion", 0)),
            heroic_inspiration=bool(data.get("heroic_inspiration", False)),
            dreg_stage=int(data.get("dreg_stage", 0)),
        )


@dataclass
class GameState:
    campaign_premise: str
    location: str
    scene_type: str
    danger: str | None = None
    party_goal: str | None = None
    scene_summary: str = ""
    known_facts: list[str] = field(default_factory=list)
    suggested_actions: list[str] = field(default_factory=list)
    active_npcs: list[str] = field(default_factory=list)
    protagonist: CharacterState | None = None
    characters: dict[str, CharacterState] = field(default_factory=dict)
    # Campaign / Kavath clock hook: name -> {"filled": int, "segments": int}.
    clocks: dict[str, dict[str, int]] = field(default_factory=dict)
    combat: CombatEncounter | None = None
    beat_count: int = 0
    lore_effects: dict[str, LoreEffectTimer] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def advance_clock(self, name: str, delta: int = 1) -> bool:
        """Advance a tracked clock; returns True if the clock is now full."""
        clock = self.clocks.get(name)
        if clock is None:
            return False
        segments = max(1, int(clock.get("segments", 4)))
        filled = max(0, min(segments, int(clock.get("filled", 0)) + int(delta)))
        clock["filled"] = filled
        clock["segments"] = segments
        return filled >= segments

    def to_dict(self) -> dict[str, Any]:
        return {
            "campaign_premise": self.campaign_premise,
            "location": self.location,
            "scene_type": self.scene_type,
            "danger": self.danger,
            "party_goal": self.party_goal,
            "scene_summary": self.scene_summary,
            "known_facts": list(self.known_facts),
            "suggested_actions": list(self.suggested_actions),
            "active_npcs": list(self.active_npcs),
            "protagonist": self.protagonist.to_dict() if self.protagonist is not None else None,
            "characters": {
                key: value.to_dict()
                for key, value in self.characters.items()
            },
            "clocks": {k: dict(v) for k, v in self.clocks.items()},
            "combat": self.combat.to_dict() if self.combat is not None else None,
            "beat_count": self.beat_count,
            "lore_effects": {k: v.to_dict() for k, v in self.lore_effects.items()},
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GameState:
        raw_pc = data.get("protagonist")
        protagonist = CharacterState.from_dict(raw_pc) if isinstance(raw_pc, dict) else None
        raw_chars = data.get("characters") or {}
        characters = {
            key: CharacterState.from_dict(val)
            for key, val in raw_chars.items()
            if isinstance(val, dict)
        }
        raw_clocks = data.get("clocks") or {}
        clocks = {
            str(k): {"filled": int(v.get("filled", 0)), "segments": int(v.get("segments", 4))}
            for k, v in raw_clocks.items()
            if isinstance(v, dict)
        }
        raw_combat = data.get("combat")
        combat = None
        if isinstance(raw_combat, dict):
            from ttrpg_crew.game.combat import CombatEncounter

            combat = CombatEncounter.from_dict(raw_combat)
        raw_lore_effects = data.get("lore_effects") or {}
        lore_effects = {
            str(k): LoreEffectTimer.from_dict(v)
            for k, v in raw_lore_effects.items()
            if isinstance(v, dict)
        }
        return cls(
            campaign_premise=str(data.get("campaign_premise", "")),
            location=str(data.get("location", "")),
            scene_type=str(data.get("scene_type", "narrative")),
            danger=data.get("danger"),
            party_goal=data.get("party_goal"),
            scene_summary=str(data.get("scene_summary", "")),
            known_facts=list(data.get("known_facts") or ()),
            suggested_actions=list(data.get("suggested_actions") or ()),
            active_npcs=list(data.get("active_npcs") or ()),
            protagonist=protagonist,
            characters=characters,
            clocks=clocks,
            combat=combat,
            beat_count=max(0, int(data.get("beat_count", 0))),
            lore_effects=lore_effects,
            metadata=dict(data.get("metadata") or {}),
        )
