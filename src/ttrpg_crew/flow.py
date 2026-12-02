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
from ttrpg_crew.prompts.prompt_loader import load_task_for_game_state
from ttrpg_crew.services.agent_factory import build_agent
from ttrpg_crew.services.beat_runner import PromptBackedBeatRunner
from ttrpg_crew.services.character_registry import (
    build_all_character_prompt_vars,
    load_character_profiles,
)
from ttrpg_crew.services.llm_call import json_completion
from ttrpg_crew.services.knowledge import (
    ensure_indexed,
    format_cast,
    format_protagonist,
    load_adversaries,
    load_campaign_cast,
    load_campaign_frame,
    load_latest_session_recap,
    load_player_character,
    load_premise,
    require_data_root,
    sample_name_pool,
    sample_style_cues,
    search_knowledge,
)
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
        protagonist_name: str = "Player",
        debug: bool = False,
        use_llm_moderator: bool = False,
        use_direct_companions: bool = True,
    ) -> None:
        self.use_llm_moderator = use_llm_moderator
        self.use_direct_companions = use_direct_companions
        self.debug = debug
        self.tier = tier
        self.llm = llm
        self.companion_llm = companion_llm or llm
        self.manager_llm = manager_llm or llm
        self.editor_llm = editor_llm or llm
        self.tracker_llm = tracker_llm or self.manager_llm
        self.transcript = Transcript()

        require_data_root()

        pc = load_player_character()
        self.protagonist = format_protagonist(pc)
        self.protagonist_name = (pc.get("name") or "").strip() or protagonist_name

        self.cast_brief = format_cast(load_campaign_cast())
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

    @staticmethod
    def _recent_story_chars() -> int:
        try:
            return int(config_section("context").get("recent_story_chars", 4000))
        except (TypeError, ValueError):
            return 4000

    def _common_vars(
        self, *, player_input: str = "", roll_resolution: str = "", combat_state: str = ""
    ) -> dict[str, Any]:
        gs = self.game_state
        effective_combat = combat_state
        if not effective_combat and gs.combat is not None and gs.combat.active:
            effective_combat = format_combat_hud(gs.combat, gs)
        return {
            "campaign_premise": gs.campaign_premise or load_premise(),
            "protagonist": self.protagonist,
            "cast": self.cast_brief,
            "name_pool": sample_name_pool(),
            "style_cues": sample_style_cues(),
            "scene_context": gs.location,
            "scene_memory": format_scene_memory(gs),
            "recent_story": self.transcript.tail(self._recent_story_chars()),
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
                llm=self.manager_llm,
                verbose=self.debug,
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

        # Attach native knowledge-lookup tool on large tier when the index is ready.
        gm_tools: list[dict[str, Any]] = []
        gm_handlers: dict[str, Any] = {}
        if self.tier in (None, "large") and self.knowledge_ready:
            gm_tools.append(SEARCH_WORLD_KNOWLEDGE_SPEC)
            gm_handlers.update(KNOWLEDGE_TOOL_HANDLERS)

        gm_agent = build_agent(
            "gm",
            common_vars,
            tier=self.tier,
            llm=self.llm,
            tools=gm_tools,
            tool_handlers=gm_handlers,
            verbose=self.debug,
        )
        companion_agents = {
            speaker_id: build_agent(
                "companion",
                companion_prompt_vars[speaker_id],
                tier=self.tier,
                llm=self.llm,
                verbose=self.debug,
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
            debug=self.debug,
            direct_companions=self.use_direct_companions,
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

        beat_call_start = time.perf_counter()
        result = runner.run_beat(
            game_state_name=self.game_state.scene_type,
            campaign_premise=common_vars["campaign_premise"],
            protagonist=common_vars["protagonist"],
            cast=common_vars["cast"],
            name_pool=common_vars["name_pool"],
            style_cues=common_vars["style_cues"],
            scene_context=common_vars["scene_context"],
            scene_memory=common_vars["scene_memory"],
            recent_story=common_vars["recent_story"],
            player_input=player_input,
            campaign_notes=common_vars["campaign_notes"],
            session_recap=common_vars["session_recap"],
            combat_state=common_vars["combat_state"],
            party_members=common_vars["party_members"],
            protagonist_name=self.protagonist_name,
            selected_speakers=selection.selected_speakers,
            gm_intent=selection.gm_intent,
            gm_should_frame_first=selection.gm_should_frame_first,
            beat_intent=beat_intent,
            stance_hints=stance_hints,
            roll_resolution=roll_resolution,
            on_segment=on_segment,
        )
        beat_secs = time.perf_counter() - beat_call_start

        self._update_turn_counts(selection.selected_speakers)
        if player_input.strip():
            self.transcript.append(self.protagonist_name, player_input.strip())
        self.transcript.append("GM", str(result))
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

        n_speakers = len(selection.selected_speakers)
        gm_calls = 1 if selection.gm_should_frame_first else 0
        timing = (
            f"[timing] moderator={moderator_secs:.1f}s  "
            f"beat={beat_secs:.1f}s ({gm_calls} GM + {n_speakers} companions)  "
            f"tracker={tracker_secs:.1f}s  "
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
        elif self.game_state.scene_type == "opening":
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
