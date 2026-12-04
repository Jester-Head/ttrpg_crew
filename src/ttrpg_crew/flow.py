"""Top-level orchestration for a single TTRPG beat."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from pydantic import ValidationError

from ttrpg_crew import session_log
from ttrpg_crew.config_loader import config_section
from ttrpg_crew.game.beat import Beat
from ttrpg_crew.game.combat import format_combat_hud, start_combat
from ttrpg_crew.game.dnd_sheet import build_character_sheet
from ttrpg_crew.game.intent import classify_intent
from ttrpg_crew.game.validator import extract_combat_spec, extract_scene_tags
from ttrpg_crew.game.scene_tracker import (
    SCENE_UPDATE_SCHEMA,
    apply_scene_update,
    format_scene_memory,
    parse_scene_update,
    scene_update_messages,
    tracker_config,
)
from ttrpg_crew.game.schemas import ModeratorSelection
from ttrpg_crew.game.stance import assign_stance, stance_directive
from ttrpg_crew.game.speaker_policy import (
    calculate_soft_speaker_weights,
    select_speakers,
)
from ttrpg_crew.game.state import CharacterState, GameState
from ttrpg_crew.game.transcript import Transcript
from ttrpg_crew.lorebook import (
    Lorebook,
    ScanContext,
    advance_lore_effects,
    load_lorebooks,
    scan_lorebook,
)
from ttrpg_crew.prompts.assembler import LoreItem
from ttrpg_crew.prompts.budget import TokenCounter, load_context_budget_config
from ttrpg_crew.prompts.prompt_loader import load_task_for_game_state
from ttrpg_crew.services.agent_factory import build_agent
from ttrpg_crew.services.beat_runner import PromptBackedBeatRunner
from ttrpg_crew.services.character_registry import (
    build_all_character_prompt_vars,
    load_character_profiles,
)
from ttrpg_crew.services.knowledge import (
    ensure_indexed,
    format_cast,
    format_protagonist,
    load_adversaries,
    load_campaign_cast,
    load_campaign_frame,
    load_latest_session_recap,
    load_opening_situation,
    load_player_character,
    load_premise,
    load_premise_hook,
    require_data_root,
    sample_name_pool,
    sample_style_cues,
    search_knowledge,
)
from ttrpg_crew.services.llm_call import json_completion
from ttrpg_crew.services.vintage_bridge import VintageBridge, load_vintage_config
from ttrpg_crew.tools.knowledge_tool import (
    KNOWLEDGE_TOOL_HANDLERS,
    SEARCH_WORLD_KNOWLEDGE_SPEC,
)


class TTRPGFlow:
    """Orchestrates one session beat per kickoff() call."""

    def __init__(
        self,
        *,
        game_state: GameState | None = None,
        tier: str | None = None,
        llm: Any = None,
        companion_llm: Any = None,
        manager_llm: Any = None,
        editor_llm: Any = None,
        tracker_llm: Any = None,
        vintage_llm: Any = None,
        vintage_scope: str | None = None,
        vintage_mode: str | None = None,
        vintage_api: str | None = None,
        protagonist_name: str = "Player",
        debug: bool = False,
        use_llm_moderator: bool = False,
    ) -> None:
        self.use_llm_moderator = use_llm_moderator
        self.debug = debug
        self.tier = tier
        self.llm = llm
        self.companion_llm = companion_llm or llm
        self.manager_llm = manager_llm or llm
        self.editor_llm = editor_llm or llm
        self.tracker_llm = tracker_llm or self.manager_llm
        self.vintage_llm = vintage_llm
        self.vintage_bridge = (
            VintageBridge(
                vintage_llm,
                brain_llm=self.llm,
                config=load_vintage_config(
                    scope_override=vintage_scope,
                    mode_override=vintage_mode,
                    api_override=vintage_api,
                ),
                debug=debug,
            )
            if vintage_llm is not None
            else None
        )
        self.transcript = Transcript()
        self._token_counter = TokenCounter()
        self._budget_config = load_context_budget_config()
        self._sampled_location: str | None = None
        self._cached_name_pool: str = ""
        self._cached_style_cues: str = ""

        require_data_root()

        pc = load_player_character()
        self.protagonist = format_protagonist(pc)
        self.protagonist_name = (pc.get("name") or "").strip() or protagonist_name

        raw_cast = load_campaign_cast()
        self.cast_brief = format_cast(raw_cast)
        self.public_cast_brief = format_cast(raw_cast, include_secrets=False)
        self.opening_situation = load_opening_situation()
        self.premise_hook = load_premise_hook()
        self.character_profiles = load_character_profiles()
        self.game_state = game_state or self._new_game_state()

        if self.game_state.protagonist is None:
            pc_sheet = build_character_sheet(pc, fallback_name=self.protagonist_name)
            sheet_block = pc.get("sheet") if isinstance(pc.get("sheet"), dict) else {}
            self.game_state.protagonist = CharacterState(
                id="protagonist",
                name=self.protagonist_name,
                sheet=pc_sheet,
                heroic_inspiration=bool(sheet_block.get("heroic_inspiration", False)),
                dreg_stage=int(pc.get("dreg_stage", 0) or 0),
            )
        elif self.game_state.protagonist.sheet is None:
            pc_sheet = build_character_sheet(pc, fallback_name=self.protagonist_name)
            self.game_state.protagonist.sheet = pc_sheet
            if self.game_state.protagonist.current_hp is None:
                self.game_state.protagonist.current_hp = pc_sheet.max_hp
            if self.game_state.protagonist.hit_dice_remaining is None:
                self.game_state.protagonist.hit_dice_remaining = pc_sheet.level

        for character_id, profile in self.character_profiles.items():
            comp_sheet = build_character_sheet(
                profile, fallback_name=str(profile.get("name", character_id))
            )
            existing = self.game_state.characters.get(character_id)
            if existing is None:
                self.game_state.characters[character_id] = CharacterState(
                    id=character_id,
                    name=str(profile.get("name", character_id)),
                    sheet=comp_sheet,
                )
            elif existing.sheet is None:
                existing.sheet = comp_sheet
                if existing.current_hp is None:
                    existing.current_hp = comp_sheet.max_hp
                if existing.hit_dice_remaining is None:
                    existing.hit_dice_remaining = comp_sheet.level

        self.knowledge_ready = False
        try:
            ensure_indexed(verbose=self.debug)
            self.knowledge_ready = True
        except Exception as exc:
            if self.debug:
                print(f"[knowledge] retrieval disabled ({exc})")

    def _new_game_state(self) -> GameState:
        frame = load_campaign_frame()
        opening = frame.get("opening") or {}
        location = str(opening.get("location") or "").strip() or "Gloamvere City"
        clocks: dict[str, dict[str, int]] = {}
        for entry in frame.get("clocks") or []:
            if isinstance(entry, dict) and entry.get("name"):
                clocks[str(entry["name"])] = {
                    "filled": 0,
                    "segments": max(1, int(entry.get("segments", 4))),
                }
        return GameState(
            campaign_premise="",
            location=location,
            scene_type="opening",
            clocks=clocks,
        )

    def _scene_samples(self) -> tuple[str, str]:
        """Cache sampled NPC names and style cues per location to preserve prompt stability."""
        loc = self.game_state.location
        if self._sampled_location != loc:
            self._sampled_location = loc
            self._cached_name_pool = sample_name_pool()
            self._cached_style_cues = sample_style_cues()
        return self._cached_name_pool, self._cached_style_cues

    def _common_vars(
        self, *, player_input: str = "", roll_resolution: str = "", combat_state: str = ""
    ) -> dict[str, Any]:
        gs = self.game_state
        effective_combat = combat_state
        if not effective_combat and gs.combat is not None and gs.combat.active:
            effective_combat = format_combat_hud(gs.combat, gs)
        name_pool, style_cues = self._scene_samples()
        return {
            "campaign_premise": gs.campaign_premise or load_premise(),
            "opening_situation": self.opening_situation,
            "premise_hook": self.premise_hook,
            "protagonist": self.protagonist,
            "cast": self.cast_brief,
            "public_cast": self.public_cast_brief,
            "name_pool": name_pool,
            "style_cues": style_cues,
            "scene_context": gs.location,
            "scene_memory": format_scene_memory(gs),
            "recent_story": self.transcript.tail_tokens(
                self._budget_config.min_history_tokens, counter=self._token_counter
            ),
            "player_input": player_input,
            "campaign_notes": self._grounding_lore(player_input=player_input),
            "session_recap": load_latest_session_recap(),
            "combat_state": effective_combat,
            "roll_resolution": roll_resolution,
            "party_members": ", ".join(
                c.name for c in self.game_state.characters.values()
            ),
            "protagonist_name": self.protagonist_name,
        }

    def _grounding_lore(self, *, player_input: str = "") -> str:
        """Fetch lore chunks up front for medium/small tiers when lore sources are indexed."""
        if self.tier not in ("medium", "small") or not self.knowledge_ready:
            return ""
        sources = config_section("retrieval").get("sources") or ()
        if not any("lore" in str(src).lower() for src in sources):
            return ""
        seed = player_input.strip() or self.game_state.location
        query = (
            f"{seed}. Factions, the memory economy, and key figures of "
            f"Gloamvere City relevant to this scene."
        )
        try:
            return search_knowledge(query, k=3)
        except Exception:
            return ""

    def _select_speakers(
        self,
        common_vars: dict[str, Any],
    ) -> ModeratorSelection:
        available_speakers = list(self.character_profiles.keys())

        if not self.use_llm_moderator:
            return select_speakers(
                character_profiles=self.character_profiles,
                game_state=self.game_state,
                player_input=common_vars["player_input"],
                recent_story=common_vars["recent_story"],
                available_speakers=available_speakers,
                scene_type=self.game_state.scene_type,
                protagonist_name=self.protagonist_name,
            )

        weights = calculate_soft_speaker_weights(
            self.game_state,
            self.transcript.visible_text(),
            available_speakers,
        )

        manager_vars = {
            **common_vars,
            "available_speakers": available_speakers,
            "speaker_weights": weights,
        }

        try:
            manager_agent = build_agent(
                "manager",
                manager_vars,
                tier=self.tier,
            )
            task_config = load_task_for_game_state(
                "manager",
                manager_vars,
                self.game_state.scene_type,
                tier=self.tier,
            )
            user_prompt = task_config["description"].strip()
            expected = str(task_config.get("expected_output") or "").strip()
            if expected:
                user_prompt += "\n\nOutput: " + expected
            raw = json_completion(
                self.manager_llm,
                manager_agent.format_system_prompt(),
                user_prompt,
                schema=ModeratorSelection.model_json_schema(),
                name="moderator_selection",
            )
            selection = self._parse_selection(raw, available_speakers)
        except (ValidationError, ValueError, KeyError):
            selection = None

        if selection is None:
            return ModeratorSelection(
                selected_speakers=[],
                gm_should_frame_first=True,
            )
        return selection

    def _parse_selection(
        self,
        raw: str,
        available_speakers: list[str],
    ) -> ModeratorSelection | None:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None

        data = json.loads(match.group(0))
        selection = ModeratorSelection.model_validate(data)

        allowed = set(available_speakers)
        selection.selected_speakers = [
            speaker_id
            for speaker_id in selection.selected_speakers
            if speaker_id in allowed
        ]
        return selection

    def _scan_lorebook(
        self,
        *,
        player_input: str,
        combat_state: str,
        selected_speakers: list[str],
        gm_should_frame_first: bool,
    ) -> tuple[Lorebook, list[LoreItem], dict[str, list[LoreItem]], set[str]]:
        """Run a read-only lorebook scan for GM and selected companions."""
        book = load_lorebooks()
        if not book.entries:
            return book, [], {}, set()

        gs = self.game_state
        visible_turns = [
            f"{e.speaker}: {e.message}"
            for e in self.transcript.entries
            if e.kind == "visible" and e.message.strip()
        ]
        ctx = ScanContext(
            transcript_turns=visible_turns,
            player_input=player_input,
            location=gs.location,
            party_goal=gs.party_goal or "",
            active_npcs=gs.active_npcs,
            known_facts=gs.known_facts,
            combat_text=combat_state,
            beat_number=gs.beat_count,
        )

        triggered_ids: set[str] = set()

        def _scan_audience(audience: str, label: str) -> list[LoreItem]:
            scan = scan_lorebook(book, ctx, effects=gs.lore_effects, audience=audience)
            sticky_set = set(scan.sticky_ids)
            triggered_ids.update(scan.newly_triggered_ids)
            if scan.entries:
                line = f"[lorebook] {label} activated={[e.id for e in scan.entries]}"
                if self.debug:
                    print(line)
                session_log.diag(line)
            return [e.to_lore_item(sticky=e.id in sticky_set) for e in scan.entries]

        gm_items = _scan_audience("gm", "GM") if gm_should_frame_first else []
        comp_items = {
            speaker_id: _scan_audience(f"companion:{speaker_id}", speaker_id)
            for speaker_id in selected_speakers
        }
        return book, gm_items, comp_items, triggered_ids

    def kickoff(
        self,
        *,
        player_input: str = "",
        on_segment: Any = None,
        roll_resolution: str = "",
        combat_state: str = "",
        force_gm_frame: bool = False,
    ) -> Any:
        beat_start = time.perf_counter()
        common_vars = self._common_vars(
            player_input=player_input,
            roll_resolution=roll_resolution,
            combat_state=combat_state,
        )

        companion_prompt_vars = build_all_character_prompt_vars(
            character_profiles=self.character_profiles,
            common_vars=common_vars,
            game_state=self.game_state,
        )

        moderator_start = time.perf_counter()
        selection = self._select_speakers(common_vars)
        if force_gm_frame or roll_resolution:
            selection.gm_should_frame_first = True
        moderator_secs = time.perf_counter() - moderator_start

        gm_tools: list[dict[str, Any]] = []
        gm_handlers: dict[str, Any] = {}
        if self.tier in (None, "large") and self.knowledge_ready:
            gm_tools.append(SEARCH_WORLD_KNOWLEDGE_SPEC)
            gm_handlers.update(KNOWLEDGE_TOOL_HANDLERS)

        gm_agent = build_agent(
            "gm",
            common_vars,
            tier=self.tier,
            tools=gm_tools,
            tool_handlers=gm_handlers,
        )
        companion_agents = {
            speaker_id: build_agent(
                "companion",
                companion_prompt_vars[speaker_id],
                tier=self.tier,
            )
            for speaker_id in selection.selected_speakers
        }

        runner = PromptBackedBeatRunner(
            gm_agent=gm_agent,
            companion_agents=companion_agents,
            companion_prompt_vars=companion_prompt_vars,
            tier=self.tier,
            llm=self.llm,
            companion_llm=self.companion_llm,
            editor_llm=self.editor_llm,
            vintage_bridge=self.vintage_bridge,
            debug=self.debug,
        )

        beat_intent = classify_intent(
            player_input=player_input,
            character_profiles=self.character_profiles,
            available_speakers=list(self.character_profiles.keys()),
        )

        stance_hints = {
            sid: stance_directive(
                assign_stance(self.character_profiles.get(sid, {}), player_input)
            )
            for sid in selection.selected_speakers
        }

        lore_book, gm_lore_items, comp_lore_items, triggered_lore_ids = self._scan_lorebook(
            player_input=player_input,
            combat_state=common_vars["combat_state"],
            selected_speakers=selection.selected_speakers,
            gm_should_frame_first=selection.gm_should_frame_first,
        )

        use_deferred_vintage = self.vintage_bridge is not None
        beat_call_start = time.perf_counter()
        result = runner.run_beat(
            game_state_name=self.game_state.scene_type,
            common_vars=common_vars,
            selected_speakers=selection.selected_speakers,
            gm_intent=selection.gm_intent,
            gm_should_frame_first=selection.gm_should_frame_first,
            beat_intent=beat_intent,
            stance_hints=stance_hints,
            history_turns=self.transcript.history_turns(self.protagonist_name),
            lore_items=gm_lore_items,
            companion_lore_items=comp_lore_items,
            budget_config=self._budget_config,
            token_counter=self._token_counter,
            on_segment=on_segment,
            defer_vintage=use_deferred_vintage,
        )
        beat_secs = time.perf_counter() - beat_call_start

        if lore_book.entries or self.game_state.lore_effects:
            self.game_state.lore_effects = advance_lore_effects(
                self.game_state.lore_effects,
                entries_by_id={e.id: e for e in lore_book.entries},
                newly_triggered_ids=sorted(triggered_lore_ids),
                beat_number=self.game_state.beat_count,
            )
        self.game_state.beat_count += 1

        self._update_turn_counts(selection.selected_speakers)
        tagged_location = self._advance_scene(result)

        tracker_start = time.perf_counter()
        in_active_combat = self.game_state.combat is not None and self.game_state.combat.active
        if result.roll_request is None and not in_active_combat:
            result.suggested_actions = self._track_scene(
                str(result), player_input, tagged_location=tagged_location
            )
        else:
            result.suggested_actions = []
        tracker_secs = time.perf_counter() - tracker_start

        vintage_secs = 0.0
        if use_deferred_vintage:
            vintage_secs = runner.apply_vintage_pass(result, on_segment=on_segment)

        if player_input.strip():
            self.transcript.append(self.protagonist_name, player_input.strip())
        self.transcript.append("GM", str(result))

        n_speakers = len(selection.selected_speakers)
        gm_calls = 1 if selection.gm_should_frame_first else 0
        vintage_note = f"  vintage={vintage_secs:.1f}s" if use_deferred_vintage else ""
        timing = (
            f"[timing] moderator={moderator_secs:.1f}s  "
            f"beat={beat_secs:.1f}s ({gm_calls} GM + {n_speakers} companions)  "
            f"tracker={tracker_secs:.1f}s{vintage_note}  "
            f"total={time.perf_counter() - beat_start:.1f}s"
        )
        # Always write timing to the debug log for scripts/eval_models.py.
        if self.debug:
            print(timing)
        session_log.diag(timing)

        return result

    def _advance_scene(self, beat: Beat | str) -> bool:
        """Update location, scene_type, and active combat encounter from GM tags."""
        if isinstance(beat, Beat):
            location = beat.location_tag
            combat_event = beat.combat_tag
            combat_spec = beat.combat_adversary
        else:
            combat_spec = extract_combat_spec(beat)
            _, location, combat_event = extract_scene_tags(beat)

        if location:
            self.game_state.location = location
        if combat_event == "start":
            self.game_state.scene_type = "combat"
            if self.game_state.combat is None or not self.game_state.combat.active:
                try:
                    catalog = load_adversaries()
                except Exception:
                    catalog = {}
                self.game_state.combat = start_combat(
                    self.game_state, combat_spec, catalog
                )
        elif combat_event == "end":
            self.game_state.scene_type = "narrative"
            self.game_state.combat = None
        elif self.game_state.scene_type in ("opening", "opening_scene", "session_start", "session_resume", "recap", "banter", "downtime", "camp"):
            self.game_state.scene_type = "narrative"
        return location is not None

    def _track_scene(
        self, beat_text: str, player_input: str, *, tagged_location: bool
    ) -> list[str]:
        """Update scene memory from the finished beat and return suggested actions."""
        cfg = tracker_config()
        self.game_state.suggested_actions = []
        if not cfg["enabled"] or self.tracker_llm is None or not beat_text.strip():
            return []

        party_names = [
            str(profile.get("name", cid)) for cid, profile in self.character_profiles.items()
        ]
        system, user = scene_update_messages(
            beat_text=beat_text,
            state=self.game_state,
            player_input=player_input,
            protagonist_name=self.protagonist_name,
            party_names=party_names,
            suggestions=cfg["suggestions"],
            max_suggestion_chars=cfg["max_suggestion_chars"],
        )
        raw = json_completion(
            self.tracker_llm, system, user, schema=SCENE_UPDATE_SCHEMA, name="scene_update"
        )
        update = parse_scene_update(raw)
        if update is None:
            session_log.diag(f"[tracker] unusable reply: {raw[:200]!r}")
            return []

        apply_scene_update(
            self.game_state,
            update,
            protagonist_name=self.protagonist_name,
            party_names=party_names,
            player_input=player_input,
            tagged_location=tagged_location,
            config=cfg,
        )
        session_log.diag(
            f"[tracker] location={self.game_state.location!r}  "
            f"objective={self.game_state.party_goal!r}  "
            f"facts={len(self.game_state.known_facts)}  "
            f"npcs={len(self.game_state.active_npcs)}  "
            f"suggestions={self.game_state.suggested_actions}"
        )
        return list(self.game_state.suggested_actions)

    def _update_turn_counts(self, spoke_this_beat: list[str]) -> None:
        spoke = set(spoke_this_beat)
        for character_id, state in self.game_state.characters.items():
            if character_id in spoke:
                state.recent_turns += 1
                state.total_turns += 1
            else:
                state.recent_turns = max(0, state.recent_turns - 1)
