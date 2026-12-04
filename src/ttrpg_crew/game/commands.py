"""Player slash commands (/roll, /status, /sheet, /rest) and roll-pause prompt loop."""

from __future__ import annotations

from dataclasses import dataclass
import random
import re
from typing import Any, Callable

from ttrpg_crew.game.combat import (
    CombatEncounter,
    CombatEvent,
    apply_costly_defeat,
    check_combat_end,
    format_combat_context_for_gm,
    format_combat_hud,
    legal_moves_for_combatant,
    resolve_combat_move,
    sync_combatant_from_state,
)
from ttrpg_crew.game.combat_ai import CompletionFn, advance_non_player_turns
from ttrpg_crew.game.dnd_resolver import (
    AttackResult,
    CheckResult,
    parse_dice,
    reroll_check_with_inspiration,
    resolve_ability_check,
    resolve_long_rest,
    resolve_saving_throw,
    resolve_short_rest,
    resolve_skill_check,
    roll_d20,
)
from ttrpg_crew.game.dnd_sheet import (
    ABILITIES,
    CharacterSheet,
    normalize_ability,
    normalize_skill,
)
from ttrpg_crew.game.roll_request import (
    RollRequest,
    format_roll_resolution_for_gm,
    resolve_roll_request,
)
from ttrpg_crew.game.state import CharacterState, GameState

_DC_ARG_RE = re.compile(r"\bdc\s*[:=]?\s*(\d+)\b", re.I)
_SLOPE_LABELS = {1: "Faded", 2: "Lapsed", 3: "Hollowed", 4: "Dreg"}


@dataclass(frozen=True)
class CommandResult:
    text: str
    log_records: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class RollPauseOutcome:
    status: str  # "resolved" | "cancelled"
    result: CheckResult | None = None
    helped_by: str = ""
    used_inspiration: bool = False
    gm_resolution: str = ""
    replacement_input: str = ""


def _fmt_mod(value: int) -> str:
    return f"+{value}" if value >= 0 else str(value)


def _format_character_status(char: CharacterState, *, tag: str = "") -> str:
    label = f"{char.name} ({tag})" if tag else char.name
    sheet = char.sheet
    if sheet is None:
        parts = [label]
        if char.conditions:
            parts.append(f"Conditions: {', '.join(char.conditions)}")
        return " | ".join(parts)

    hp = char.current_hp if char.current_hp is not None else sheet.max_hp
    hp_str = f"HP {hp}/{sheet.max_hp}"
    if char.temp_hp > 0:
        hp_str += f" (+{char.temp_hp} temp)"
    parts = [f"{label} — {sheet.class_name or 'Adventurer'} {sheet.level}", hp_str, f"AC {sheet.ac}"]

    if char.hit_dice_remaining is not None:
        parts.append(f"HD {char.hit_dice_remaining}/{sheet.level}d{sheet.hit_die}")

    avail = char.available_spell_slots()
    if avail:
        slot_str = ", ".join(
            f"L{lvl}:{avail[lvl]}/{sheet.spell_slots[lvl]}" for lvl in sorted(avail)
        )
        parts.append(f"Slots [{slot_str}]")

    if char.heroic_inspiration:
        parts.append("Inspiration")
    if char.exhaustion > 0:
        parts.append(f"Exhaustion {char.exhaustion}")
    if char.dreg_stage > 0:
        parts.append(f"Slope: {_SLOPE_LABELS.get(char.dreg_stage, str(char.dreg_stage))}")
    if char.dead:
        parts.append("DEAD")
    elif hp == 0:
        if char.stable:
            parts.append("Stable (0 HP)")
        else:
            parts.append(f"Death Saves {char.death_save_successes}S/{char.death_save_failures}F")
    if char.conditions:
        parts.append(f"Conditions: {', '.join(char.conditions)}")
    return " | ".join(parts)


def format_status(game_state: GameState) -> str:
    """Format a compact HUD for protagonist, companions, and active clocks."""
    lines = [f"Location: {game_state.location} ({game_state.scene_type})"]
    if game_state.protagonist is not None:
        lines.append(_format_character_status(game_state.protagonist, tag="You"))
    for char in game_state.characters.values():
        lines.append(_format_character_status(char))
    if game_state.clocks:
        clock_parts = [
            f"{name} [{info.get('filled', 0)}/{info.get('segments', 4)}]"
            for name, info in game_state.clocks.items()
        ]
        lines.append("Clocks: " + ", ".join(clock_parts))
    if game_state.combat is not None and game_state.combat.active:
        lines.append("")
        lines.append(format_combat_hud(game_state.combat, game_state))
    return "\n".join(lines)


def _find_character(game_state: GameState, query: str) -> CharacterState | None:
    cleaned = query.strip().casefold()
    if not cleaned:
        return game_state.protagonist
    candidates: list[tuple[str, CharacterState]] = []
    if game_state.protagonist is not None:
        candidates.append(("protagonist", game_state.protagonist))
    for cid, char in game_state.characters.items():
        candidates.append((cid, char))

    for cid, char in candidates:
        if cleaned in (cid.casefold(), char.id.casefold(), char.name.casefold()):
            return char
    for _, char in candidates:
        first = char.name.split()[0].casefold() if char.name.split() else ""
        if first and cleaned == first:
            return char
    return None


def format_sheet(char: CharacterState) -> str:
    """Format a character's full D&D 5e sheet."""
    sheet = char.sheet
    if sheet is None:
        return f"{char.name}: no D&D 5e sheet loaded."

    hp = char.current_hp if char.current_hp is not None else sheet.max_hp
    lines = [
        f"{char.name} — Level {sheet.level} {sheet.class_name or 'Adventurer'}",
        f"HP: {hp}/{sheet.max_hp} (temp {char.temp_hp}) | AC: {sheet.ac} | Speed: {sheet.speed} ft | PB: {_fmt_mod(sheet.proficiency_bonus)}",
    ]

    ability_parts = [
        f"{ab.upper()} {sheet.ability_scores[ab]} ({_fmt_mod(sheet.ability_mod(ab))})"
        for ab in ABILITIES
    ]
    lines.append("Abilities: " + "  ".join(ability_parts))

    save_parts = [
        f"{ab.upper()} {_fmt_mod(sheet.save_modifier(ab))}{'*' if ab in sheet.save_proficiencies else ''}"
        for ab in ABILITIES
    ]
    lines.append("Saves: " + "  ".join(save_parts))

    proficient_skills = sorted(set(sheet.skill_proficiencies) | set(sheet.skill_expertise))
    if proficient_skills:
        skill_parts = []
        for sk in proficient_skills:
            marker = "**" if sk in sheet.skill_expertise else "*"
            skill_parts.append(
                f"{sk.replace('_', ' ').title()} {_fmt_mod(sheet.skill_modifier(sk))}{marker}"
            )
        lines.append("Proficient Skills: " + ", ".join(skill_parts))

    if sheet.attacks:
        atk_parts = []
        for atk in sheet.attacks:
            atk_bonus = _fmt_mod(sheet.attack_bonus(atk))
            dmg_bonus = sheet.damage_bonus(atk)
            dmg_str = atk.damage_dice + (f"{dmg_bonus:+d}" if dmg_bonus else "")
            dtype = f" {atk.damage_type}" if atk.damage_type else ""
            atk_parts.append(f"{atk.name} ({atk_bonus} to hit, {dmg_str}{dtype}, {atk.range_band})")
        lines.append("Attacks: " + "; ".join(atk_parts))

    if sheet.spell_slots:
        avail = char.available_spell_slots()
        slot_str = ", ".join(
            f"L{lvl}: {avail[lvl]}/{sheet.spell_slots[lvl]}" for lvl in sorted(sheet.spell_slots)
        )
        kind = "Pact Magic" if sheet.pact_magic else "Spell Slots"
        lines.append(f"{kind}: {slot_str}")

    return "\n".join(lines)


def _handle_roll_command(
    arg: str,
    game_state: GameState,
    *,
    rng: random.Random | None = None,
) -> CommandResult:
    raw = arg.strip()
    if not raw:
        return CommandResult("Usage: /roll <dice | skill | ability [save] [dc N] [adv|dis]>")

    gen = rng if rng is not None else random.Random()

    # 1. Plain dice expression (e.g. "1d20+3", "2d6").
    try:
        count, sides, bonus = parse_dice(raw)
    except ValueError:
        count = 0
    if count > 0:
        rolls = [gen.randint(1, sides) for _ in range(count)]
        total = sum(rolls) + bonus
        bonus_str = f" + {bonus}" if bonus > 0 else (f" - {abs(bonus)}" if bonus < 0 else "")
        text = f"[Roll] {raw}: {rolls}{bonus_str} = {total}"
        return CommandResult(
            text=text,
            log_records=(
                {
                    "source": "slash_roll",
                    "kind": "dice",
                    "expression": raw,
                    "rolls": rolls,
                    "bonus": bonus,
                    "total": total,
                },
            ),
        )

    protagonist = game_state.protagonist
    sheet: CharacterSheet | None = protagonist.sheet if protagonist is not None else None
    if sheet is None:
        return CommandResult("No character sheet loaded for skill/ability rolls; try /roll 1d20.")

    dc_match = _DC_ARG_RE.search(raw)
    dc = max(1, min(40, int(dc_match.group(1)))) if dc_match else None
    lower = raw.lower()
    dis = bool(re.search(r"\b(?:disadvantage|disadv|dis)\b", lower))
    adv = bool(re.search(r"\b(?:advantage|adv)\b", lower))
    is_save = bool(re.search(r"\b(?:saving\s+throw|save)\b", lower))

    cleaned = _DC_ARG_RE.sub(" ", raw)
    cleaned = re.sub(
        r"\b(?:saving\s+throw|save|check|advantage|disadvantage|adv|disadv|dis)\b",
        " ",
        cleaned,
        flags=re.I,
    )
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return CommandResult("Could not parse roll target. Example: /roll stealth or /roll dex save")

    kind = ""
    target = ""
    if is_save:
        try:
            kind, target = "save", normalize_ability(cleaned)
        except ValueError:
            return CommandResult(f"Unknown saving throw ability: {cleaned!r}")
    else:
        try:
            kind, target = "skill", normalize_skill(cleaned)
        except ValueError:
            try:
                kind, target = "ability", normalize_ability(cleaned)
            except ValueError:
                return CommandResult(f"Unknown dice expression, skill, or ability: {raw!r}")

    exhaustion = protagonist.exhaustion if protagonist is not None else 0

    if dc is not None:
        if kind == "skill":
            res = resolve_skill_check(
                sheet, target, dc, advantage=adv, disadvantage=dis, exhaustion=exhaustion, rng=gen
            )
        elif kind == "save":
            res = resolve_saving_throw(
                sheet, target, dc, advantage=adv, disadvantage=dis, exhaustion=exhaustion, rng=gen
            )
        else:
            res = resolve_ability_check(
                sheet, target, dc, advantage=adv, disadvantage=dis, exhaustion=exhaustion, rng=gen
            )
        return CommandResult(
            text=res.format_receipt(),
            log_records=({"source": "slash_roll", "actor": protagonist.name, **res.to_dict()},),
        )

    # Open roll (no DC): roll d20 + modifier + exhaustion penalty.
    die, dice = roll_d20(advantage=adv, disadvantage=dis, rng=gen)
    if kind == "skill":
        mod = sheet.skill_modifier(target)
        label = target.replace("_", " ").title()
    elif kind == "save":
        mod = sheet.save_modifier(target)
        label = f"{target.upper()} save"
    else:
        mod = sheet.ability_mod(target)
        label = f"{target.upper()} check"
    exh_pen = -2 * max(0, exhaustion)
    total = die + mod + exh_pen
    if len(dice) == 2:
        mode = "adv" if adv and not dis else "dis"
        die_str = f"d20({dice[0]},{dice[1]} {mode}->{die})"
    else:
        die_str = f"d20({die})"
    mod_str = f"+ {mod}" if mod >= 0 else f"- {abs(mod)}"
    exh_str = f" - {abs(exh_pen)} (exhaustion)" if exh_pen else ""
    text = f"[Roll] {label}: {die_str} {mod_str}{exh_str} = {total}"
    return CommandResult(
        text=text,
        log_records=(
            {
                "source": "slash_roll",
                "actor": protagonist.name,
                "kind": kind,
                "label": label,
                "die": die,
                "dice": list(dice),
                "modifier": mod,
                "exhaustion_penalty": exh_pen,
                "total": total,
            },
        ),
    )


def _handle_rest_command(
    arg: str,
    game_state: GameState,
    *,
    rng: random.Random | None = None,
) -> CommandResult:
    if game_state.combat is not None and game_state.combat.active:
        return CommandResult("You cannot take a rest during active combat.")

    tokens = arg.strip().lower().split()
    if not tokens or tokens[0] not in ("short", "long"):
        return CommandResult("Usage: /rest short [hit_dice]  or  /rest long")

    rest_kind = tokens[0]
    dice_to_spend = 1
    if rest_kind == "short" and len(tokens) > 1:
        try:
            dice_to_spend = max(0, int(tokens[1]))
        except ValueError:
            return CommandResult("Usage: /rest short [hit_dice]  (hit_dice must be a number)")

    party: list[CharacterState] = []
    if game_state.protagonist is not None:
        party.append(game_state.protagonist)
    party.extend(game_state.characters.values())

    gen = rng if rng is not None else random.Random()
    lines: list[str] = []
    records: list[dict[str, Any]] = []

    for char in party:
        sheet = char.sheet
        if sheet is None:
            continue
        if char.dead:
            lines.append(f"{char.name}: dead (cannot benefit from a rest)")
            continue
        cur_hp = char.current_hp if char.current_hp is not None else sheet.max_hp
        hd_rem = char.hit_dice_remaining if char.hit_dice_remaining is not None else sheet.level
        if rest_kind == "short":
            res = resolve_short_rest(
                sheet,
                current_hp=cur_hp,
                hit_dice_remaining=hd_rem,
                dice_to_spend=dice_to_spend,
                used_spell_slots=char.used_spell_slots,
                rng=gen,
            )
            char.apply_short_rest(res)
            parts = [f"+{res.hp_restored} HP ({res.dice_spent} HD spent)"]
            if res.slots_restored:
                parts.append(f"restored Pact slots {res.slots_restored}")
            lines.append(f"{char.name}: {', '.join(parts)} -> {char.current_hp}/{sheet.max_hp} HP")
            records.append(
                {
                    "source": "slash_rest",
                    "kind": "short_rest",
                    "actor": char.name,
                    "dice_spent": res.dice_spent,
                    "rolls": list(res.rolls),
                    "hp_restored": res.hp_restored,
                    "slots_restored": {str(k): v for k, v in res.slots_restored.items()},
                }
            )
        else:
            res = resolve_long_rest(
                sheet,
                current_hp=cur_hp,
                hit_dice_remaining=hd_rem,
                used_spell_slots=char.used_spell_slots,
                exhaustion=char.exhaustion,
            )
            char.apply_long_rest(res)
            parts = [f"+{res.hp_restored} HP", f"+{res.hit_dice_restored} HD"]
            if res.slots_restored:
                parts.append("spell slots restored")
            if res.exhaustion_removed:
                parts.append("-1 Exhaustion")
            lines.append(f"{char.name}: {', '.join(parts)} -> {char.current_hp}/{sheet.max_hp} HP")
            records.append(
                {
                    "source": "slash_rest",
                    "kind": "long_rest",
                    "actor": char.name,
                    "hp_restored": res.hp_restored,
                    "hit_dice_restored": res.hit_dice_restored,
                    "slots_restored": {str(k): v for k, v in res.slots_restored.items()},
                    "exhaustion_removed": res.exhaustion_removed,
                }
            )

    header = "Short Rest:" if rest_kind == "short" else "Long Rest:"
    body = "\n".join(f"  {line}" for line in lines) if lines else "  No sheets loaded."
    return CommandResult(text=f"{header}\n{body}", log_records=tuple(records))


_HELP_TEXT = (
    "Commands:\n"
    "  /status                 Show party HP, AC, conditions, slots, and clocks\n"
    "  /sheet [name]           Show full D&D 5e sheet (protagonist or companion)\n"
    "  /roll <expr|skill|save> Roll dice, skill, ability, or save (e.g. /roll stealth dc 14 adv)\n"
    "  /rest short [hd]        Take a Short Rest (spend Hit Dice, recover Pact Magic)\n"
    "  /rest long              Take a Long Rest (restore HP, Hit Dice, spell slots, -1 Exhaustion)\n"
    "  /banter                 Switch next beat to party banter (companions talk, GM stays out)\n"
    "  /resume                 Run a session-resume recap on the next beat\n"
    "  /order [name] <order>   Set companion tactical orders during combat ('/order clear' to reset)\n"
    "  /help                   Show this list"
)


def _handle_order_command(arg: str, game_state: GameState) -> CommandResult:
    combat = game_state.combat
    if combat is None or not combat.active:
        return CommandResult("Not currently in combat.")
    raw = arg.strip()
    if not raw:
        if not combat.tactical_orders:
            return CommandResult("No active tactical orders. Usage: /order [name] <instruction>")
        lines = [f"  {k}: {v}" for k, v in combat.tactical_orders.items()]
        return CommandResult("Current tactical orders:\n" + "\n".join(lines))
    if raw.lower() == "clear":
        combat.tactical_orders.clear()
        return CommandResult("Cleared tactical orders.")

    tokens = raw.split(None, 1)
    if len(tokens) == 2:
        matched = _find_character(game_state, tokens[0])
        if matched is not None and matched.id in game_state.characters:
            combat.tactical_orders[matched.id] = tokens[1].strip()
            return CommandResult(f"Tactical order for {matched.name}: {tokens[1].strip()}")
    combat.tactical_orders["party"] = raw
    return CommandResult(f"Party tactical order: {raw}")


def handle_slash_command(
    raw: str,
    game_state: GameState,
    *,
    rng: random.Random | None = None,
) -> CommandResult | None:
    """Execute a slash command, or return None if raw is not a slash command."""
    stripped = raw.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped.split(None, 1)
    cmd = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if cmd in ("/help", "/?"):
        return CommandResult(_HELP_TEXT)
    if cmd == "/status":
        return CommandResult(format_status(game_state))
    if cmd == "/sheet":
        target = _find_character(game_state, arg)
        if target is None:
            return CommandResult(f"No party member matches {arg!r}.")
        return CommandResult(format_sheet(target))
    if cmd == "/roll":
        return _handle_roll_command(arg, game_state, rng=rng)
    if cmd == "/rest":
        return _handle_rest_command(arg, game_state, rng=rng)
    if cmd == "/banter":
        if game_state.combat is not None and game_state.combat.active:
            return CommandResult("You cannot switch to banter during active combat.")
        game_state.scene_type = "banter"
        return CommandResult("Next beat set to party banter — type what you say or press Enter.")
    if cmd == "/resume":
        if game_state.combat is not None and game_state.combat.active:
            return CommandResult("You cannot run a session recap during active combat.")
        game_state.scene_type = "session_resume"
        return CommandResult("Next beat set to session resume recap.")
    if cmd == "/order":
        return _handle_order_command(arg, game_state)
    return CommandResult(f"Unknown command {cmd!r}. Type /help for available commands.")


def run_roll_pause(
    request: RollRequest,
    game_state: GameState,
    *,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], None] | None = None,
    rng: random.Random | None = None,
    on_log: Callable[[dict[str, Any]], None] | None = None,
) -> RollPauseOutcome:
    """Pause for player confirmation before resolving a GM-requested roll.

    Supports rolling directly, asking an active companion for Help (Advantage),
    spending SRD 5.2.1 Heroic Inspiration to reroll after seeing the roll, or
    backing off with a replacement action.
    """
    read_input = input_fn if input_fn is not None else input
    emit_text = print_fn if print_fn is not None else print
    protagonist = game_state.protagonist
    sheet = protagonist.sheet if protagonist is not None else None
    if sheet is None:
        return RollPauseOutcome(status="cancelled")

    # Help applies to ability/skill checks only (SRD 5.2.1), from standing companions.
    helpers = (
        [
            c
            for c in game_state.characters.values()
            if not c.dead and (c.current_hp is None or c.current_hp > 0)
        ]
        if request.kind != "save"
        else []
    )
    gen = rng if rng is not None else random.Random()

    while True:
        emit_text(f"\n[Roll Requested] {request.format_prompt()}")
        emit_text(f"  1. Roll {request.label} (DC {request.dc})")
        opt = 2
        helper_options: dict[int, CharacterState] = {}
        for comp in helpers:
            emit_text(f"  {opt}. Ask {comp.name} for Help (Advantage)")
            helper_options[opt] = comp
            opt += 1
        back_opt = opt
        emit_text(f"  {back_opt}. Back off / try something else")

        try:
            choice = read_input("\n[roll]> ").strip()
        except (EOFError, KeyboardInterrupt):
            return RollPauseOutcome(status="cancelled")

        if choice.startswith("/"):
            if choice.lower().split(None, 1)[0] == "/rest":
                emit_text("\nYou cannot take a rest while a roll is pending.")
                continue
            cmd_res = handle_slash_command(choice, game_state, rng=gen)
            if cmd_res is not None:
                emit_text("\n" + cmd_res.text)
                if on_log is not None:
                    for rec in cmd_res.log_records:
                        on_log(rec)
            continue

        lower = choice.lower()
        helped_by = ""
        do_roll = False

        if choice == "" or choice == "1" or lower in ("roll", "r", "yes", "y"):
            do_roll = True
        elif choice.isdigit() and int(choice) in helper_options:
            helped_by = helper_options[int(choice)].name
            do_roll = True
        elif choice == str(back_opt) or lower in ("back", "back off", "cancel", "no", "n"):
            return RollPauseOutcome(status="cancelled")
        elif lower.startswith("help"):
            query = choice[4:].strip().casefold()
            matched = next(
                (
                    c
                    for c in helpers
                    if not query
                    or query in (c.id.casefold(), c.name.casefold(), c.name.split()[0].casefold())
                ),
                None,
            )
            if matched is not None:
                helped_by = matched.name
                do_roll = True
            else:
                emit_text(f"No active companion matches {choice[4:].strip()!r}.")
                continue
        else:
            # Free-form alternative action cancels the pending roll.
            return RollPauseOutcome(status="cancelled", replacement_input=choice)

        if do_roll:
            result = resolve_roll_request(
                request,
                sheet,
                state=protagonist,
                advantage=bool(helped_by),
                rng=gen,
            )
            emit_text("\n" + result.format_receipt())

            used_inspiration = False
            if protagonist is not None and protagonist.heroic_inspiration:
                try:
                    ans = read_input(
                        "Heroic Inspiration available — reroll d20? (y/N, must use new roll): "
                    ).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    ans = ""
                if ans in ("y", "yes"):
                    protagonist.heroic_inspiration = False
                    used_inspiration = True
                    result = reroll_check_with_inspiration(result, rng=gen)
                    emit_text(result.format_receipt())

            if on_log is not None:
                on_log(
                    {
                        "source": "roll_pause",
                        "actor": protagonist.name if protagonist is not None else sheet.name,
                        "request": request.to_dict(),
                        "helped_by": helped_by,
                        "used_inspiration": used_inspiration,
                        **result.to_dict(),
                    }
                )

            return RollPauseOutcome(
                status="resolved",
                result=result,
                helped_by=helped_by,
                used_inspiration=used_inspiration,
                gm_resolution=format_roll_resolution_for_gm(
                    request, result, helped_by=helped_by
                ),
            )


@dataclass(frozen=True)
class CombatTurnOutcome:
    events: tuple[CombatEvent, ...] = ()
    combat_context: str = ""
    player_summary: str = ""
    ended: bool = False
    outcome: str = ""  # "" | "victory" | "fled" | "defeat"
    quit_requested: bool = False
    awaiting_stunt: bool = False


def _emit_combat_event(
    ev: CombatEvent,
    *,
    print_fn: Callable[[str], None],
    on_log: Callable[[dict[str, Any]], None] | None,
) -> None:
    if ev.callout:
        print_fn(f'{ev.actor_name}: "{ev.callout}"')
    if ev.receipt:
        print_fn(ev.receipt)
    print_fn(f"  -> {ev.summary}")
    if on_log is not None and ev.log_record:
        on_log(ev.log_record)


def _finish_turn_batch(
    encounter: CombatEncounter,
    game_state: GameState,
    events: list[CombatEvent],
    *,
    player_summary: str,
    character_profiles: dict[str, dict[str, Any]] | None,
    llm: Any,
    completion_fn: CompletionFn | None,
    rng: random.Random,
    print_fn: Callable[[str], None],
    record_fn: Callable[[CombatEvent], None],
) -> CombatTurnOutcome:
    if not check_combat_end(encounter, game_state):
        encounter.advance_turn()
        advance_non_player_turns(
            encounter,
            game_state,
            character_profiles=character_profiles,
            llm=llm,
            completion_fn=completion_fn,
            rng=rng,
            on_event=record_fn,
        )

    end_state = check_combat_end(encounter, game_state)
    defeat_note = ""
    if end_state == "defeat":
        defeat_note = apply_costly_defeat(game_state)
        print_fn(f"\n[Costly Defeat] {defeat_note}")

    summary = player_summary or "; ".join(e.summary for e in events) or "Combat continues."
    return CombatTurnOutcome(
        events=tuple(events),
        combat_context=format_combat_context_for_gm(
            encounter, game_state, events, defeat_note=defeat_note
        ),
        player_summary=summary,
        ended=bool(end_state),
        outcome=end_state,
    )


def run_combat_turn(
    encounter: CombatEncounter,
    game_state: GameState,
    *,
    character_profiles: dict[str, dict[str, Any]] | None = None,
    llm: Any = None,
    completion_fn: CompletionFn | None = None,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[[str], None] | None = None,
    rng: random.Random | None = None,
    on_log: Callable[[dict[str, Any]], None] | None = None,
) -> CombatTurnOutcome:
    """Run one player combat turn plus all subsequent non-player turns as one batch."""
    read_input = input_fn if input_fn is not None else input
    emit_text = print_fn if print_fn is not None else print
    gen = rng if rng is not None else random.Random()
    events: list[CombatEvent] = []

    def _record(ev: CombatEvent) -> None:
        events.append(ev)
        _emit_combat_event(ev, print_fn=emit_text, on_log=on_log)

    # Resolve any non-player turns ahead of the player (e.g., enemies winning Round 1 initiative).
    opening = advance_non_player_turns(
        encounter,
        game_state,
        character_profiles=character_profiles,
        llm=llm,
        completion_fn=completion_fn,
        rng=gen,
        on_event=_record,
    )
    end_state = check_combat_end(encounter, game_state)
    if end_state:
        defeat_note = apply_costly_defeat(game_state) if end_state == "defeat" else ""
        if defeat_note:
            emit_text(f"\n[Costly Defeat] {defeat_note}")
        return CombatTurnOutcome(
            events=tuple(events),
            combat_context=format_combat_context_for_gm(
                encounter, game_state, events, defeat_note=defeat_note
            ),
            player_summary="; ".join(e.summary for e in opening) or f"Combat ended ({end_state}).",
            ended=True,
            outcome=end_state,
        )

    player = encounter.current_combatant()
    if player is not None:
        sync_combatant_from_state(player, game_state)
    if player is None or player.side != "player" or not player.is_standing:
        summary = (
            "Unconscious — holding on."
            if (player is not None and player.side == "player")
            else "Hold position."
        )
        return CombatTurnOutcome(
            events=tuple(events),
            combat_context=format_combat_context_for_gm(encounter, game_state, events),
            player_summary=summary,
            ended=not encounter.active,
            outcome=encounter.outcome,
        )

    moves = legal_moves_for_combatant(encounter, player, game_state)
    player_summary = ""
    is_stunt = False

    while True:
        emit_text("\n" + format_combat_hud(encounter, game_state))
        emit_text("\nYour turn — pick a number, '/order <text>', or describe a stunt:")
        for idx, move in enumerate(moves, start=1):
            emit_text(f"  {idx}. {move.label}")

        try:
            raw = read_input("\n[combat]> ").strip()
        except (EOFError, KeyboardInterrupt):
            return CombatTurnOutcome(quit_requested=True)

        if raw.lower() in ("quit", "exit", "q", ":q"):
            return CombatTurnOutcome(quit_requested=True)

        if raw.startswith("/"):
            cmd_res = handle_slash_command(raw, game_state, rng=gen)
            if cmd_res is not None:
                emit_text("\n" + cmd_res.text)
                if on_log is not None:
                    for rec in cmd_res.log_records:
                        on_log(rec)
            continue

        chosen = None
        if raw.isdigit():
            idx = int(raw)
            if 1 <= idx <= len(moves):
                chosen = moves[idx - 1]
            else:
                emit_text(f"Pick a number between 1 and {len(moves)}.")
                continue
        elif raw:
            low = raw.lower()
            if low in ("dodge", "defend"):
                chosen = next((m for m in moves if m.kind == "dodge"), None)
            elif low in ("flee", "run", "escape"):
                chosen = next((m for m in moves if m.kind == "flee"), None)
            elif low in ("closer", "advance", "charge", "move closer"):
                chosen = next((m for m in moves if m.kind == "move_closer"), None)
            elif low in ("back", "retreat", "fall back", "move back"):
                chosen = next((m for m in moves if m.kind == "move_back"), None)

        if chosen is not None:
            def _ask_reroll(failed_atk: AttackResult) -> bool:
                emit_text(failed_atk.format_receipt())
                try:
                    ans = read_input(
                        "Heroic Inspiration available — reroll attack d20? (y/N, must use new roll): "
                    ).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    return False
                return ans in ("y", "yes")

            ev = resolve_combat_move(
                encounter,
                player,
                chosen,
                game_state,
                rng=gen,
                reroll_attack_fn=_ask_reroll,
            )
            _record(ev)
            player_summary = ev.summary
        elif raw:
            # Free-form stunt: pause before advancing turn so the GM can adjudicate or call [ROLL:].
            is_stunt = True
            player_summary = raw
            _record(
                CombatEvent(
                    round_num=encounter.round_num,
                    actor_id=player.id,
                    actor_name=player.name,
                    side="player",
                    kind="narrative",
                    summary=f"{player.name}: {raw}",
                )
            )
        else:
            continue
        break

    if is_stunt:
        return CombatTurnOutcome(
            events=tuple(events),
            combat_context=format_combat_context_for_gm(encounter, game_state, events),
            player_summary=player_summary,
            ended=False,
            outcome="",
            awaiting_stunt=True,
        )

    return _finish_turn_batch(
        encounter,
        game_state,
        events,
        player_summary=player_summary,
        character_profiles=character_profiles,
        llm=llm,
        completion_fn=completion_fn,
        rng=gen,
        print_fn=emit_text,
        record_fn=_record,
    )


def finish_combat_turn_after_stunt(
    encounter: CombatEncounter,
    game_state: GameState,
    *,
    character_profiles: dict[str, dict[str, Any]] | None = None,
    llm: Any = None,
    completion_fn: CompletionFn | None = None,
    print_fn: Callable[[str], None] | None = None,
    rng: random.Random | None = None,
    on_log: Callable[[dict[str, Any]], None] | None = None,
) -> CombatTurnOutcome:
    """Advance past a player stunt turn and resolve subsequent non-player combat turns."""
    emit_text = print_fn if print_fn is not None else print
    gen = rng if rng is not None else random.Random()
    events: list[CombatEvent] = []

    def _record(ev: CombatEvent) -> None:
        events.append(ev)
        _emit_combat_event(ev, print_fn=emit_text, on_log=on_log)

    return _finish_turn_batch(
        encounter,
        game_state,
        events,
        player_summary="",
        character_profiles=character_profiles,
        llm=llm,
        completion_fn=completion_fn,
        rng=gen,
        print_fn=emit_text,
        record_fn=_record,
    )
