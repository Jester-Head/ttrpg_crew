"""Runs GM and companion completions for one beat, then audits and optionally edits outputs."""

from __future__ import annotations

from typing import Any, Callable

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
from ttrpg_crew.prompts.directives import directive
from ttrpg_crew.prompts.prompt_loader import load_task_config, load_task_for_game_state
from ttrpg_crew.services import direct_companions
from ttrpg_crew.services.agent_factory import build_agent
from ttrpg_crew.services.llm_call import run_completion


def _system_prompt(agent: Any) -> str:
    if hasattr(agent, "format_system_prompt"):
        return agent.format_system_prompt()
    return "\n\n".join(
        part
        for part in (
            (getattr(agent, "role", "") or "").strip(),
            (
                "Your goal: " + getattr(agent, "goal", "").strip()
                if (getattr(agent, "goal", "") or "").strip()
                else ""
            ),
            (getattr(agent, "backstory", "") or "").strip(),
        )
        if part
    )


def _task_user_prompt(task_config: dict[str, Any]) -> str:
    parts = [str(task_config.get("description") or "").strip()]
    expected = str(task_config.get("expected_output") or "").strip()
    if expected:
        parts.append("Output: " + expected)
    return "\n\n".join(p for p in parts if p)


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
        auto_retry: bool = True,
        debug: bool = False,
        direct_companions: bool = True,
    ):
        self.gm_agent = gm_agent
        self.companion_agents = companion_agents
        self.companion_prompt_vars = companion_prompt_vars
        self.tier = tier
        self.llm = llm
        self.companion_llm = companion_llm if companion_llm is not None else llm
        self.editor_llm = editor_llm if editor_llm is not None else llm
        self.auto_retry = auto_retry
        self.debug = debug
        self.direct_companions = direct_companions

    def run_beat(
        self,
        *,
        game_state_name: str,
        campaign_premise: str,
        protagonist: str = "",
        cast: str = "",
        name_pool: str = "",
        style_cues: str = "",
        scene_context: str,
        recent_story: str,
        player_input: str,
        scene_memory: str = "",
        campaign_notes: str,
        session_recap: str,
        combat_state: str,
        party_members: str,
        protagonist_name: str = "Player",
        selected_speakers: list[str],
        gm_intent: str,
        gm_should_frame_first: bool = True,
        beat_intent: BeatIntent | None = None,
        stance_hints: dict[str, str] | None = None,
        roll_resolution: str = "",
        on_segment: Callable[[BeatSegment], None] | None = None,
    ) -> Beat:
        stance_hints = stance_hints or {}
        timings: list[tuple[str, float]] = []

        companions_speaking = ", ".join(
            str(self.companion_prompt_vars.get(sid, {}).get("character_name", sid))
            for sid in selected_speakers
        )

        common_vars = {
            "campaign_premise": campaign_premise,
            "protagonist": protagonist,
            "cast": cast,
            "name_pool": name_pool,
            "style_cues": style_cues,
            "scene_context": scene_context,
            "scene_memory": scene_memory,
            "recent_story": recent_story,
            "player_input": player_input,
            "campaign_notes": campaign_notes,
            "session_recap": session_recap,
            "combat_state": combat_state,
            "party_members": party_members,
            "protagonist_name": protagonist_name,
            "selected_speakers": selected_speakers,
            "companions_speaking": companions_speaking,
            "gm_intent": gm_intent,
            "roll_resolution": roll_resolution,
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
            gm_task_config = load_task_for_game_state(
                "gm",
                common_vars,
                game_state_name,
                tier=self.tier,
            )
            gm_system = _system_prompt(self.gm_agent)
            gm_user = _task_user_prompt(gm_task_config)
            gm_tools = list(getattr(self.gm_agent, "tools", ()) or ())
            gm_handlers = getattr(self.gm_agent, "tool_handlers", None) or None

            res = run_completion(
                self.llm,
                gm_system,
                gm_user,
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
                on_segment=on_segment,
            )
            if segment is not None:
                said.append(f"GM: {segment.text}")

        for speaker_id in selected_speakers:
            merged_vars = {
                **common_vars,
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
            system, user, name = direct_companions.companion_messages(
                agent=self.companion_agents[speaker_id],
                merged_vars=merged_vars,
                game_state_name=game_state_name,
                tier=self.tier,
                said_so_far=said,
            )
            text, secs, prompt_tokens, completion_tokens = direct_companions.companion_call(
                self.companion_llm, system, user, debug=self.debug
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
                on_segment=on_segment,
            )
            if segment is not None and not segment.text.lower().startswith("[observes"):
                said.append(f"{name}: {segment.text}")
                companion_said.append(f"{name}: {segment.text}")

        if timings:
            parts = "  ".join(f"{label}={secs:.1f}s" for label, secs in timings)
            self._diag(f"[timing] beat breakdown: {parts}")

        session_log.beat(player_input.strip() or "Opening", str(beat))
        return beat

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
                        self._diag(
                            f"[audit] {label}: editor fixed {fixed}/{len(violations)} issue(s)"
                        )
                    else:
                        self._diag(f"[audit] {label}: editor no better, kept original")
            else:
                self._diag(f"[audit] {label}: editor returned empty text, kept original")

        if not is_gm:
            prior_companion_lines.append(text)

        segment = self._build_segment(label, text, beat)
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
            llm=self.editor_llm,
            verbose=self.debug,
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
