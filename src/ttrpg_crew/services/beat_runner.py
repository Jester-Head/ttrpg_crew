"""Runs GM and companion completions for one beat, then audits and optionally edits outputs."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Mapping, Sequence

from ttrpg_crew import session_log
from ttrpg_crew.game.beat import Beat, BeatSegment
from ttrpg_crew.game.intent import BeatIntent
from ttrpg_crew.game.validator import (
    audit,
    duplicate_companion_line,
    extract_closing_prompt,
    extract_combat_spec,
    extract_roll_tag,
    extract_scene_tags,
    normalize_rewrite,
    strip_companion_prompt,
    strip_speaker_label,
)
from ttrpg_crew.prompts.assembler import (
    AssembledPrompt,
    HistoryTurn,
    LoreItem,
    PromptBlock,
    assemble_prompt,
)
from ttrpg_crew.prompts.budget import ContextBudgetConfig, TokenCounter
from ttrpg_crew.prompts.directives import directive
from ttrpg_crew.prompts.prompt_loader import (
    load_task_config,
    load_task_sections_for_game_state,
)
from ttrpg_crew.services import direct_companions
from ttrpg_crew.services.agent_factory import build_agent, format_system_prompt
from ttrpg_crew.services.llm_call import run_completion
from ttrpg_crew.services.vintage_bridge import VintageBridge, is_observes_only


def _task_user_prompt(task_config: dict[str, Any]) -> str:
    parts = [str(task_config.get("description") or "").strip()]
    expected = str(task_config.get("expected_output") or "").strip()
    if expected:
        parts.append("Output: " + expected)
    return "\n\n".join(p for p in parts if p)


@dataclass
class _PendingVintageItem:
    segment_index: int
    label: str
    raw_text: str
    character_name: str
    protagonist_name: str
    companion_names: tuple[str, ...]
    prior_violations: list
    game_state_name: str = "narrative"


class PromptBackedBeatRunner:
    def __init__(
        self,
        gm_agent: Any,
        companion_agents: dict[str, Any],
        companion_prompt_vars: dict[str, dict[str, Any]],
        *,
        tier: str | None = None,
        llm: Any = None,
        companion_llm: Any = None,
        editor_llm: Any = None,
        vintage_bridge: VintageBridge | None = None,
        auto_retry: bool = True,
        debug: bool = False,
    ):
        self.gm_agent = gm_agent
        self.companion_agents = companion_agents
        self.companion_prompt_vars = companion_prompt_vars
        self.tier = tier
        self.llm = llm
        self.companion_llm = companion_llm if companion_llm is not None else llm
        self.editor_llm = editor_llm if editor_llm is not None else llm
        self.vintage_bridge = vintage_bridge
        self.auto_retry = auto_retry
        self.debug = debug
        self._pending_vintage: list[_PendingVintageItem] = []
        self._pending_timings: list[tuple[str, float]] = []
        self._pending_player_input: str = ""
        self._beat_logged: bool = False

    def _assemble_gm_prompt(
        self,
        *,
        beat_vars: dict[str, Any],
        game_state_name: str,
        history_turns: Sequence[HistoryTurn],
        lore_items: Sequence[LoreItem],
        budget_config: ContextBudgetConfig | None,
        token_counter: TokenCounter | None,
    ) -> AssembledPrompt:
        scene_memory = str(beat_vars.get("scene_memory") or "").strip()
        campaign_notes = str(beat_vars.get("campaign_notes") or "").strip()
        companions_speaking = str(beat_vars.get("companions_speaking") or "").strip()
        name_pool = str(beat_vars.get("name_pool") or "").strip()
        style_cues = str(beat_vars.get("style_cues") or "").strip()

        render_vars = {
            **beat_vars,
            "recent_story": "" if history_turns else str(beat_vars.get("recent_story") or ""),
            "scene_memory": "",
            "campaign_notes": "",
        }
        sections = load_task_sections_for_game_state(
            "gm", render_vars, game_state_name, tier=self.tier
        )

        prefix_blocks = [
            PromptBlock(role="system", content=format_system_prompt(self.gm_agent), bucket="prefix"),
            PromptBlock(role="system", content=sections["static_rules"], bucket="prefix"),
        ]

        scene_blocks: list[PromptBlock] = []
        if name_pool:
            scene_blocks.append(
                PromptBlock(role="system", content=f"Available names — {name_pool}", bucket="scene")
            )
        if style_cues:
            scene_blocks.append(
                PromptBlock(
                    role="system",
                    content=(
                        "Natural phrasings you may reach for where they fit (never forced; "
                        "match each label and adapt full sentences, never paste verbatim): "
                        f"{style_cues}."
                    ),
                    bucket="scene",
                )
            )
        if self.vintage_bridge is not None:
            liaison = self.vintage_bridge.liaison_directive("GM")
            if liaison:
                scene_blocks.append(PromptBlock(role="system", content=liaison, bucket="scene"))

        injections: list[PromptBlock] = []
        if scene_memory:
            injections.append(
                PromptBlock(
                    role="system",
                    content=(
                        "Tracked so far (canon for this session; don't contradict it):\n"
                        + scene_memory
                    ),
                    bucket="injection",
                    depth=1,
                    order=10,
                )
            )

        effective_lore = list(lore_items)
        if campaign_notes:
            effective_lore.append(
                LoreItem(
                    id="campaign_notes",
                    content=(
                        "Canon for this scene (treat as authoritative; keep factions/NPCs accurate):\n"
                        + campaign_notes
                    ),
                    position="at_depth",
                    depth=1,
                    role="system",
                    order=100,
                )
            )

        tail_parts: list[str] = []
        if companions_speaking:
            tail_parts.append(
                f"Speaking this beat, right after you: {companions_speaking}. "
                "Leave their lines and reactions entirely to them."
            )
        if sections["task_body"]:
            tail_parts.append(sections["task_body"])
        if sections["expected_output"]:
            tail_parts.append("Output: " + sections["expected_output"])

        return assemble_prompt(
            prefix_blocks=prefix_blocks,
            scene_blocks=scene_blocks,
            history=history_turns,
            tail_blocks=[PromptBlock(role="user", content="\n\n".join(tail_parts), bucket="tail")],
            injections=injections,
            lore_items=effective_lore,
            budget_config=budget_config,
            counter=token_counter,
            role_label="GM",
        )

    def run_beat(
        self,
        *,
        game_state_name: str,
        common_vars: dict[str, Any],
        selected_speakers: list[str],
        gm_intent: str,
        gm_should_frame_first: bool = True,
        beat_intent: BeatIntent | None = None,
        stance_hints: dict[str, str] | None = None,
        history_turns: Sequence[HistoryTurn] = (),
        lore_items: Sequence[LoreItem] = (),
        companion_lore_items: Mapping[str, Sequence[LoreItem]] | None = None,
        budget_config: ContextBudgetConfig | None = None,
        token_counter: TokenCounter | None = None,
        on_segment: Callable[[BeatSegment], None] | None = None,
        defer_vintage: bool = False,
    ) -> Beat:
        stance_hints = stance_hints or {}
        timings: list[tuple[str, float]] = []
        self._pending_vintage = []
        self._pending_timings = timings
        self._pending_player_input = str(common_vars.get("player_input") or "")
        self._beat_logged = False
        batch_vintage = self.vintage_bridge is not None
        live_on_segment = None if batch_vintage else on_segment

        player_input = str(common_vars.get("player_input") or "")
        protagonist_name = str(common_vars.get("protagonist_name") or "Player")
        companions_speaking = ", ".join(
            str(self.companion_prompt_vars.get(sid, {}).get("character_name", sid))
            for sid in selected_speakers
        )

        beat_vars = {
            "opening_situation": "",
            "premise_hook": "",
            "protagonist": "",
            "cast": "",
            "name_pool": "",
            "style_cues": "",
            "scene_memory": "",
            "roll_resolution": "",
            **common_vars,
            "protagonist_name": protagonist_name,
            "player_input": player_input,
            "selected_speakers": selected_speakers,
            "companions_speaking": companions_speaking,
            "gm_intent": gm_intent,
        }

        companion_names = tuple(
            str(v.get("character_name")).strip()
            for v in self.companion_prompt_vars.values()
            if v.get("character_name")
        )

        beat = Beat()
        prior_companion_lines: list[str] = []
        said: list[str] = []
        companion_said: list[str] = []

        if gm_should_frame_first:
            gm_prompt = self._assemble_gm_prompt(
                beat_vars=beat_vars,
                game_state_name=game_state_name,
                history_turns=history_turns,
                lore_items=lore_items,
                budget_config=budget_config,
                token_counter=token_counter,
            )
            self._diag(gm_prompt.itemization.format_log())
            gm_tools = list(getattr(self.gm_agent, "tools", ()) or ())
            gm_handlers = getattr(self.gm_agent, "tool_handlers", None) or None

            res = run_completion(
                self.llm,
                messages=gm_prompt.messages,
                tools=gm_tools or None,
                tool_handlers=gm_handlers,
                debug=self.debug,
            )
            timings.append(("GM", res.secs))
            tps = (res.completion_tokens / res.secs) if (res.completion_tokens and res.secs) else 0.0
            tool_note = f"  tools={res.tool_calls}" if res.tool_calls else ""
            cache_note = f" (cached {res.cached_prompt_tokens})" if res.cached_prompt_tokens else ""
            self._diag(
                f"[direct] GM  prompt={res.prompt_tokens}{cache_note}  "
                f"completion={res.completion_tokens}  {res.secs:.1f}s  {tps:.1f} tok/s{tool_note}"
            )

            segment = self._process_output(
                "GM",
                res.text,
                beat=beat,
                protagonist_name=protagonist_name,
                companion_names=companion_names,
                prior_companion_lines=prior_companion_lines,
                on_segment=live_on_segment,
                queue_vintage=batch_vintage,
                game_state_name=game_state_name,
            )
            if segment is not None:
                said.append(f"GM: {segment.text}")

        for speaker_id in selected_speakers:
            merged_vars = {
                **beat_vars,
                **self.companion_prompt_vars[speaker_id],
                "party_members": self._party_for(speaker_id, protagonist_name),
                "beat_directives": self._beat_directives(
                    speaker_id,
                    beat_intent,
                    selected_speakers,
                    companion_said,
                    player_input=player_input,
                    stance_hint=stance_hints.get(speaker_id, ""),
                ),
            }
            comp_prompt, name = direct_companions.companion_prompt(
                agent=self.companion_agents[speaker_id],
                merged_vars=merged_vars,
                game_state_name=game_state_name,
                tier=self.tier,
                said_so_far=said,
                history_turns=history_turns,
                lore_items=(companion_lore_items or {}).get(speaker_id, ()),
                budget_config=budget_config,
                counter=token_counter,
                role_label=speaker_id,
            )
            self._diag(comp_prompt.itemization.format_log())
            text, secs, prompt_tokens, completion_tokens = direct_companions.companion_call(
                self.companion_llm, messages=comp_prompt.messages, debug=self.debug
            )
            timings.append((speaker_id, secs))
            tps = (completion_tokens / secs) if (completion_tokens and secs) else 0.0
            self._diag(
                f"[direct] {speaker_id}  prompt={prompt_tokens}  "
                f"completion={completion_tokens}  {secs:.1f}s  {tps:.1f} tok/s"
            )

            segment = self._process_output(
                speaker_id,
                text,
                beat=beat,
                protagonist_name=protagonist_name,
                companion_names=companion_names,
                prior_companion_lines=prior_companion_lines,
                on_segment=live_on_segment,
                queue_vintage=batch_vintage,
                game_state_name=game_state_name,
            )
            if segment is not None and not is_observes_only(segment.text):
                said.append(f"{name}: {segment.text}")
                companion_said.append(f"{name}: {segment.text}")

        if batch_vintage:
            if defer_vintage:
                return beat
            self.apply_vintage_pass(beat, on_segment=on_segment)
            return beat

        if timings:
            parts = "  ".join(f"{label}={secs:.1f}s" for label, secs in timings)
            self._diag(f"[timing] beat breakdown: {parts}")

        self._beat_logged = True
        session_log.beat(player_input.strip() or "Opening", str(beat))
        return beat

    def apply_vintage_pass(
        self,
        beat: Beat,
        *,
        on_segment: Callable[[BeatSegment], None] | None = None,
    ) -> float:
        """Run queued vintage rewrites in one contiguous batch, emit segments, and log the beat."""
        if self._beat_logged:
            return 0.0
        pending = list(self._pending_vintage)
        self._pending_vintage = []
        timings = self._pending_timings
        player_input = self._pending_player_input

        start = time.perf_counter()
        rendered_companion_lines: list[str] = []

        liaison_packets: dict[int, Any] = {}
        if self.vintage_bridge is not None and self.vintage_bridge.uses_liaison:
            # Batch Translate IN (brain), then Stylist, then Fit-Back OUT (brain) to minimize VRAM swaps.
            for idx, item in enumerate(pending):
                if self.vintage_bridge.handles(item.label):
                    pkt = self.vintage_bridge.prepare_liaison(
                        item.raw_text,
                        label=item.label,
                        character_name=item.character_name,
                        profile=self.companion_prompt_vars.get(item.label),
                        protagonist_name=item.protagonist_name,
                        companion_names=item.companion_names,
                        prior_violations=item.prior_violations,
                        game_state_name=item.game_state_name,
                    )
                    liaison_packets[idx] = pkt
                    if not pkt.skip_reason:
                        self._diag(f"[liaison-in] {item.label}: {pkt.period_draft}")
            for idx, pkt in liaison_packets.items():
                liaison_packets[idx] = self.vintage_bridge.run_liaison_stylist(pkt)
                if pkt.styled_text:
                    self._diag(f"[liaison-style] {pkt.label}: {pkt.styled_text}")

        for idx, item in enumerate(pending):
            seg = beat.segments[item.segment_index]
            is_gm = item.label == "GM"
            if self.vintage_bridge is not None and self.vintage_bridge.handles(item.label):
                if idx in liaison_packets:
                    v_res = self.vintage_bridge.finish_liaison(
                        liaison_packets[idx],
                        prior_companion_lines=rendered_companion_lines,
                    )
                elif is_gm:
                    v_res = self.vintage_bridge.render_gm(
                        item.raw_text,
                        protagonist_name=item.protagonist_name,
                        companion_names=item.companion_names,
                        prior_violations=item.prior_violations,
                        game_state_name=item.game_state_name,
                    )
                else:
                    v_res = self.vintage_bridge.render_companion(
                        item.raw_text,
                        label=item.label,
                        character_name=item.character_name,
                        profile=self.companion_prompt_vars.get(item.label),
                        protagonist_name=item.protagonist_name,
                        companion_names=item.companion_names,
                        prior_companion_lines=rendered_companion_lines,
                        prior_violations=item.prior_violations,
                        game_state_name=item.game_state_name,
                    )
                if v_res.applied:
                    if is_gm:
                        visible = strip_speaker_label(v_res.text, "GM")
                        visible, _, _ = extract_scene_tags(visible)
                        visible, _ = extract_roll_tag(visible)
                        visible, prompt = extract_closing_prompt(visible)
                        if prompt and not beat.closing_prompt:
                            beat.closing_prompt = prompt
                        if visible.strip():
                            seg = BeatSegment("GM", "GM", visible.strip())
                            beat.segments[item.segment_index] = seg
                    else:
                        visible = strip_speaker_label(v_res.text, item.character_name).strip()
                        if visible:
                            seg = BeatSegment(item.label, item.character_name, visible)
                            beat.segments[item.segment_index] = seg
                    tps = (
                        v_res.completion_tokens / v_res.secs
                        if (v_res.completion_tokens and v_res.secs)
                        else 0.0
                    )
                    self._diag(
                        f"[vintage] {item.label}  prompt={v_res.prompt_tokens or 0}  "
                        f"completion={v_res.completion_tokens or 0}  {v_res.secs:.1f}s  {tps:.1f} tok/s"
                    )
                    self._diag(f"[vintage-output] {item.label}: {v_res.text}")
                elif v_res.fallback_reason and v_res.fallback_reason not in ("out_of_scope", "observes"):
                    self._diag(f"[vintage] {item.label}  fallback={v_res.fallback_reason}")
                if v_res.secs > 0:
                    timings.append((f"{item.label}:vintage", v_res.secs))

            if not is_gm:
                rendered_companion_lines.append(seg.text)
            if on_segment is not None:
                try:
                    on_segment(seg)
                except Exception as exc:
                    self._diag(f"[segment] on_segment callback failed: {exc}")

        if timings:
            parts = "  ".join(f"{label}={secs:.1f}s" for label, secs in timings)
            self._diag(f"[timing] beat breakdown: {parts}")

        self._beat_logged = True
        session_log.beat(player_input.strip() or "Opening", str(beat))
        return time.perf_counter() - start

    def _process_output(
        self,
        label: str,
        text: str,
        *,
        beat: Beat,
        protagonist_name: str,
        companion_names: tuple[str, ...],
        prior_companion_lines: list[str],
        on_segment: Callable[[BeatSegment], None] | None,
        queue_vintage: bool = False,
        game_state_name: str = "narrative",
    ) -> BeatSegment | None:
        self._diag(f"[output] {label}: {text}")
        is_gm = label == "GM"
        character_name = (
            ""
            if is_gm
            else str(self.companion_prompt_vars.get(label, {}).get("character_name", label))
        )
        if not is_gm:
            text = strip_companion_prompt(text)
        violations = self._audit_output(
            label,
            text,
            protagonist_name=protagonist_name,
            companions=companion_names,
            character_name=character_name,
            prior_companion_lines=prior_companion_lines,
        )
        for v in violations:
            self._diag(f"[audit] {label}: {v.rule} — {v.detail}")

        if violations and self.auto_retry:
            edited = self._edit_output(label, text, violations, protagonist_name)
            if not is_gm:
                edited = strip_companion_prompt(edited)
            if edited.strip():
                tags_preserved = True
                if is_gm:
                    orig_roll = extract_roll_tag(text)[1]
                    orig_combat = extract_scene_tags(text)[2]
                    orig_spec = extract_combat_spec(text)
                    if orig_roll is not None and extract_roll_tag(edited)[1] is None:
                        tags_preserved = False
                    if orig_combat is not None and extract_scene_tags(edited)[2] != orig_combat:
                        tags_preserved = False
                    if orig_spec is not None and extract_combat_spec(edited) != orig_spec:
                        tags_preserved = False
                if not tags_preserved:
                    self._diag(f"[audit] {label}: editor dropped mechanical tag, kept original")
                else:
                    remaining = self._audit_output(
                        label,
                        edited,
                        protagonist_name=protagonist_name,
                        companions=companion_names,
                        character_name=character_name,
                        prior_companion_lines=prior_companion_lines,
                    )
                    if len(remaining) < len(violations):
                        text = edited
                        fixed = len(violations) - len(remaining)
                        violations = remaining
                        self._diag(
                            f"[audit] {label}: editor fixed {fixed}/{fixed + len(remaining)} issue(s)"
                        )
                    else:
                        self._diag(f"[audit] {label}: editor no better, kept original")
            else:
                self._diag(f"[audit] {label}: editor returned empty text, kept original")

        if not is_gm:
            prior_companion_lines.append(text)

        segment = self._build_segment(label, text, beat)
        if segment and queue_vintage:
            self._pending_vintage.append(
                _PendingVintageItem(
                    segment_index=len(beat.segments) - 1,
                    label=label,
                    raw_text=text,
                    character_name=character_name,
                    protagonist_name=protagonist_name,
                    companion_names=companion_names,
                    prior_violations=list(violations),
                    game_state_name=game_state_name,
                )
            )
        if segment and on_segment is not None:
            try:
                on_segment(segment)
            except Exception as exc:
                self._diag(f"[segment] on_segment callback failed: {exc}")
        return segment

    def _audit_output(
        self,
        label: str,
        text: str,
        *,
        protagonist_name: str,
        companions: tuple[str, ...],
        character_name: str,
        prior_companion_lines: list[str],
    ) -> list:
        violations = audit(
            label,
            text,
            protagonist_name=protagonist_name,
            companions=companions,
            character_name=character_name,
        )
        if label != "GM":
            dup = duplicate_companion_line(text, prior_companion_lines)
            if dup:
                violations.append(dup)
        return violations

    def _build_segment(self, label: str, text: str, beat: Beat) -> BeatSegment | None:
        if label == "GM":
            text = strip_speaker_label(text, "GM")
            combat_spec = extract_combat_spec(text)
            text, location_tag, combat_tag = extract_scene_tags(text)
            if location_tag:
                beat.location_tag = location_tag
            if combat_tag:
                beat.combat_tag = combat_tag
            if combat_spec:
                beat.combat_adversary = combat_spec
            had_roll_tag = "[roll:" in text.lower()
            text, roll_request = extract_roll_tag(text)
            if roll_request is not None:
                beat.roll_request = roll_request
            elif had_roll_tag:
                self._diag("[roll] ignored malformed [ROLL: ...] tag in GM output")
            text, prompt = extract_closing_prompt(text)
            if prompt:
                beat.closing_prompt = prompt
            if not text:
                return None
            segment = BeatSegment("GM", "GM", text)
        else:
            name = str(
                self.companion_prompt_vars.get(label, {}).get("character_name", label)
            )
            text = strip_speaker_label(text, name)
            segment = BeatSegment(label, name, text)
        beat.segments.append(segment)
        return segment

    def _diag(self, line: str) -> None:
        if self.debug:
            print(line)
        session_log.diag(line)

    def _party_for(self, speaker_id: str, protagonist_name: str) -> str:
        """Return party roster excluding speaker_id to avoid third-person self-references."""
        others = [
            str(v.get("character_name", sid))
            for sid, v in self.companion_prompt_vars.items()
            if sid != speaker_id
        ]
        return ", ".join([protagonist_name] + others)

    def _beat_directives(
        self,
        speaker_id: str,
        intent: BeatIntent | None,
        selected_speakers: list[str],
        said_lines: list[str] | None = None,
        player_input: str = "",
        stance_hint: str = "",
    ) -> str:
        name = self.companion_prompt_vars.get(speaker_id, {}).get("character_name", speaker_id)
        lines = [directive("header")]
        quoted = player_input.strip()

        if intent is not None:
            if intent.addressed_id == speaker_id:
                key = "direct_question" if intent.kind == "direct_question" else "direct_address"
                lines.append(directive(key, name=name, player_input=quoted))
            elif intent.kind in ("question", "direct_question"):
                lines.append(directive("question"))
            elif intent.kind == "action":
                lines.append(directive("action"))
            if intent.situations:
                lines.append(directive("situation", situations=", ".join(intent.situations)))

        if stance_hint:
            lines.append(stance_hint)

        others = [
            str(self.companion_prompt_vars.get(sid, {}).get("character_name", sid))
            for sid in selected_speakers
            if sid != speaker_id
        ]
        if others:
            lines.append(directive("also_speaking", others=", ".join(others)))
        if others or said_lines:
            lines.append(directive("anti_echo", name=name))
        if self.vintage_bridge is not None:
            liaison = self.vintage_bridge.liaison_directive(speaker_id)
            if liaison:
                lines.append(liaison)
        return "\n".join(lines) if len(lines) > 1 else ""

    def _edit_output(
        self, label: str, flagged_text: str, violations: list, protagonist_name: str
    ) -> str:
        is_gm = label == "GM"
        profile = {} if is_gm else self.companion_prompt_vars.get(label, {})
        character_name = "" if is_gm else profile.get("character_name", label)
        voice_examples = [] if is_gm else list(profile.get("examples") or [])

        fix_lines = []
        for v in violations:
            line = f"- {v.rule}: {v.detail}"
            if getattr(v, "suggestion", ""):
                line += f" → {v.suggestion}"
            fix_lines.append(line)

        from ttrpg_crew.services.knowledge import load_campaign_cast

        cast = load_campaign_cast()
        npc_name = str(cast[0].get("name")) if cast else "the NPC"
        companion_example = next(
            (str(v.get("character_name")) for v in self.companion_prompt_vars.values()
             if v.get("character_name")),
            "the companion",
        )
        editor_vars = {
            "role_kind": "GM" if is_gm else "companion",
            "character_name": character_name or "the companion",
            "npc_name": npc_name,
            "companion_example": companion_example,
            "protagonist_name": protagonist_name,
            "violations": "\n".join(fix_lines),
            "flagged_text": flagged_text,
            "voice_examples": voice_examples,
        }

        editor_agent = build_agent(
            "editor",
            editor_vars,
            tier=self.tier,
        )
        task_config = load_task_config(
            "editor_task.yaml",
            editor_vars,
            tier=self.tier,
            task_key="base",
        )
        res = run_completion(
            self.editor_llm,
            editor_agent.format_system_prompt(),
            _task_user_prompt(task_config),
            debug=self.debug,
        )
        return normalize_rewrite(res.text, character_name)
