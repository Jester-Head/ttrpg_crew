"""CLI entry point and model setup for ttrpg_crew."""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request

# Windows consoles default to cp1252, which mangles Unicode text in logs and narration.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", line_buffering=True)
    except (AttributeError, ValueError):
        pass

from dotenv import load_dotenv

from ttrpg_crew import session_log
from ttrpg_crew.config_loader import config_section
from ttrpg_crew.flow import TTRPGFlow
from ttrpg_crew.game.commands import (
    finish_combat_turn_after_stunt,
    handle_slash_command,
    run_combat_turn,
    run_roll_pause,
)
from ttrpg_crew.game.scene_tracker import pick_suggestion
from ttrpg_crew.prompts.prompt_loader import resolve_tier_for_model
from ttrpg_crew.services.llm_call import LLMConfig


def _get_json(url: str):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return json.load(response)
    except Exception:
        return None


def detect_loaded_model(base_url: str, *, exclude: str | None = None) -> str | None:
    """Return the chat model currently loaded in the local server, or None.

    Prefers LM Studio's /api/v0/models because /v1/models lists unloaded
    downloaded models too, which triggers a cold load if selected.
    """
    excluded = (exclude or "").strip().casefold()
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    native = _get_json(root + "/api/v0/models")
    if native:
        for entry in native.get("data") or []:
            if not isinstance(entry, dict):
                continue
            model_id = entry.get("id")
            if (
                model_id
                and entry.get("state") == "loaded"
                and entry.get("type") != "embeddings"
                and model_id.casefold() != excluded
            ):
                return model_id

    data = _get_json(base_url.rstrip("/") + "/models")
    if data:
        for entry in data.get("data") or []:
            model_id = entry.get("id") if isinstance(entry, dict) else None
            if model_id and "embed" not in model_id.lower() and model_id.casefold() != excluded:
                return model_id
    return None


def _build_flow() -> TTRPGFlow:
    """Configure local LLMs from environment and models.yaml and return a TTRPGFlow."""
    debug = bool(os.getenv("TTRPG_DEBUG"))

    base_url = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:1234/v1")
    api_key = os.getenv("LOCAL_LLM_API_KEY", "lm-studio")

    llm_cfg = config_section("llm")
    base_params = dict(llm_cfg.get("defaults") or {})

    def _role_params(role: str) -> dict:
        params = dict(base_params)
        params.update(llm_cfg.get(role) or {})
        return params

    def _make_llm(
        model_id: str, params: dict, *, url: str | None = None, key: str | None = None
    ) -> LLMConfig:
        # Always prepend litellm's openai/ provider prefix so IDs like openai/gpt-oss-20b keep their namespace.
        model = model_id if model_id.startswith("openai/openai/") else f"openai/{model_id}"
        allowed = {
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "timeout",
            "max_tokens",
            "reasoning_effort",
        }
        filtered = {k: v for k, v in params.items() if k in allowed}
        return LLMConfig(model=model, base_url=url or base_url, api_key=key or api_key, **filtered)

    vintage_model_id = (os.getenv("LOCAL_VINTAGE_MODEL") or "").strip()
    vintage_scope = (os.getenv("TTRPG_VINTAGE_SCOPE") or "").strip() or None
    vintage_mode = (os.getenv("TTRPG_VINTAGE_MODE") or "").strip() or None
    vintage_api = (os.getenv("TTRPG_VINTAGE_API") or "").strip() or None
    same_server_vintage = (
        vintage_model_id
        if (vintage_model_id and not os.getenv("LOCAL_VINTAGE_BASE_URL"))
        else None
    )

    model_id = (
        os.getenv("LOCAL_LLM_MODEL")
        or detect_loaded_model(base_url, exclude=same_server_vintage)
        or "local-model"
    )
    tier = os.getenv("TTRPG_CREW_MODEL_TIER") or resolve_tier_for_model(model_id)
    llm = _make_llm(model_id, _role_params("gm"))
    companion_llm = _make_llm(model_id, _role_params("companion"))

    manager_model_id = os.getenv("LOCAL_MANAGER_MODEL")
    manager_llm = _make_llm(manager_model_id or model_id, _role_params("manager"))

    editor_model_id = os.getenv("LOCAL_EDITOR_MODEL")
    editor_llm = _make_llm(
        editor_model_id or model_id,
        _role_params("editor"),
        url=os.getenv("LOCAL_EDITOR_BASE_URL"),
        key=os.getenv("LOCAL_EDITOR_API_KEY"),
    )

    tracker_llm = _make_llm(manager_model_id or model_id, _role_params("tracker"))

    vintage_llm = (
        _make_llm(
            vintage_model_id,
            _role_params("vintage"),
            url=os.getenv("LOCAL_VINTAGE_BASE_URL"),
            key=os.getenv("LOCAL_VINTAGE_API_KEY"),
        )
        if vintage_model_id
        else None
    )

    if debug:
        vintage_note = (
            f"  vintage={vintage_model_id} "
            f"(scope={vintage_scope or 'default'}, mode={vintage_mode or 'default'}, api={vintage_api or 'default'})"
            if vintage_model_id
            else ""
        )
        print(
            f"[ttrpg] model={model_id}  tier={tier}  "
            f"manager={manager_model_id or model_id}  "
            f"editor={editor_model_id or model_id}{vintage_note}  base_url={base_url}"
        )

    use_llm_moderator = bool(os.getenv("TTRPG_LLM_MODERATOR"))

    meta: dict[str, str] = {
        "model": model_id,
        "tier": tier,
        "manager_model": manager_model_id or model_id,
        "editor_model": editor_model_id or model_id,
        "runner": "direct",
    }
    if vintage_model_id:
        meta["vintage_model"] = vintage_model_id
        if vintage_scope:
            meta["vintage_scope"] = vintage_scope
        if vintage_mode:
            meta["vintage_mode"] = vintage_mode
        if vintage_api:
            meta["vintage_api"] = vintage_api
    session_log.set_meta(**meta)

    return TTRPGFlow(
        llm=llm,
        companion_llm=companion_llm,
        manager_llm=manager_llm,
        editor_llm=editor_llm,
        tracker_llm=tracker_llm,
        vintage_llm=vintage_llm,
        vintage_scope=vintage_scope,
        vintage_mode=vintage_mode,
        vintage_api=vintage_api,
        tier=tier,
        debug=debug,
        use_llm_moderator=use_llm_moderator,
    )


_QUIT = {"quit", "exit", "q", ":q"}


def _safe_kickoff(flow: TTRPGFlow, **kwargs):
    """Run flow.kickoff, catching connection/LLM errors so the active session survives."""
    try:
        return flow.kickoff(**kwargs)
    except Exception as exc:
        session_log.diag(f"[error] kickoff failed: {exc}")
        print(f"\n[error] Model request failed: {exc}", flush=True)
        print("Check that your LLM server is running, then try your action again.", flush=True)
        return None


def _resolve_roll_pauses(flow: TTRPGFlow, beat, *, on_segment) -> tuple[object, str, bool]:
    """Handle up to 3 chained GM [ROLL: ...] pauses, returning (beat, replacement, cancelled)."""
    pending_replacement = ""
    cancelled = False
    roll_depth = 0
    while beat.roll_request is not None and roll_depth < 3:
        roll_depth += 1
        outcome = run_roll_pause(
            beat.roll_request,
            flow.game_state,
            on_log=session_log.log_resolution,
        )
        if outcome.status == "resolved" and outcome.result is not None:
            receipt = outcome.result.format_receipt()
            if outcome.helped_by:
                receipt += f" (Helped by {outcome.helped_by})"
            print("\nThe world responds… (a moment on a local model)\n", flush=True)
            next_beat = _safe_kickoff(
                flow,
                player_input=receipt,
                roll_resolution=outcome.gm_resolution,
                force_gm_frame=True,
                on_segment=on_segment,
            )
            if next_beat is None:
                break
            beat = next_beat
        else:
            pending_replacement = outcome.replacement_input
            cancelled = not pending_replacement
            break
    return beat, pending_replacement, cancelled


def run():
    """Run the interactive CLI game loop."""
    load_dotenv()

    print("Loading Gloamvere City…  (first load can take a minute)", flush=True)
    flow = _build_flow()

    def _print_segment(segment) -> None:
        print(segment.render() + "\n", flush=True)

    player_input = ""
    first = True
    while True:
        cue = "The party gathers" if first else "The world responds"
        print(f"\n{cue}… (a moment on a local model)\n", flush=True)

        beat = _safe_kickoff(flow, player_input=player_input, on_segment=_print_segment)

        if beat is not None:
            beat, pending_replacement, roll_cancelled = _resolve_roll_pauses(
                flow, beat, on_segment=_print_segment
            )
            if pending_replacement:
                player_input = pending_replacement
                continue
            if roll_cancelled:
                print("\nRoll cancelled — choose a different action.", flush=True)

            while flow.game_state.combat is not None and flow.game_state.combat.active:
                combat_outcome = run_combat_turn(
                    flow.game_state.combat,
                    flow.game_state,
                    character_profiles=flow.character_profiles,
                    llm=flow.manager_llm,
                    on_log=session_log.log_resolution,
                )
                if combat_outcome.quit_requested:
                    print("\nThe gaslight dims. Farewell.")
                    return

                print("\nThe world responds… (a moment on a local model)\n", flush=True)
                next_beat = _safe_kickoff(
                    flow,
                    player_input=combat_outcome.player_summary,
                    combat_state=combat_outcome.combat_context,
                    force_gm_frame=True,
                    on_segment=_print_segment,
                )
                if next_beat is not None:
                    beat = next_beat
                    beat, stunt_replacement, stunt_cancelled = _resolve_roll_pauses(
                        flow, beat, on_segment=_print_segment
                    )
                else:
                    stunt_replacement = ""
                    stunt_cancelled = combat_outcome.awaiting_stunt
                if combat_outcome.ended:
                    flow.game_state.combat = None
                    flow.game_state.scene_type = "narrative"
                    break

                if combat_outcome.awaiting_stunt:
                    if stunt_cancelled and not stunt_replacement:
                        print("\nStunt cancelled — pick another combat action.", flush=True)
                        continue
                    if stunt_replacement and flow.game_state.combat is not None and flow.game_state.combat.active:
                        print("\nThe world responds… (a moment on a local model)\n", flush=True)
                        next_beat = _safe_kickoff(
                            flow,
                            player_input=stunt_replacement,
                            force_gm_frame=True,
                            on_segment=_print_segment,
                        )
                        if next_beat is not None:
                            beat = next_beat
                            beat, _, _ = _resolve_roll_pauses(
                                flow, beat, on_segment=_print_segment
                            )
                    if flow.game_state.combat is not None and flow.game_state.combat.active:
                        follow_up = finish_combat_turn_after_stunt(
                            flow.game_state.combat,
                            flow.game_state,
                            character_profiles=flow.character_profiles,
                            llm=flow.manager_llm,
                            on_log=session_log.log_resolution,
                        )
                        if follow_up.events or follow_up.ended:
                            print("\nThe world responds… (a moment on a local model)\n", flush=True)
                            next_beat = _safe_kickoff(
                                flow,
                                player_input=follow_up.player_summary,
                                combat_state=follow_up.combat_context,
                                force_gm_frame=True,
                                on_segment=_print_segment,
                            )
                            if next_beat is not None:
                                beat = next_beat
                                beat, _, _ = _resolve_roll_pauses(
                                    flow, beat, on_segment=_print_segment
                                )
                        if follow_up.ended:
                            flow.game_state.combat = None
                            flow.game_state.scene_type = "narrative"
                            break

            if beat.closing_prompt:
                print(beat.closing_prompt + "\n", flush=True)

            suggestions = beat.suggested_actions
            for number, action in enumerate(suggestions, start=1):
                print(f"  {number}. {action}", flush=True)

            if first:
                hint = "Pick a number, or type your own action." if suggestions else (
                    "Type your action and press Enter."
                )
                print(f"\n({hint} '/help' for commands, 'quit' to leave.)", flush=True)
                first = False
        else:
            suggestions = []

        while True:
            try:
                player_input = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                player_input = "quit"

            if player_input.lower() in _QUIT:
                print("\nThe gaslight dims. Farewell.")
                return

            cmd_res = handle_slash_command(player_input, flow.game_state)
            if cmd_res is not None:
                print("\n" + cmd_res.text, flush=True)
                for rec in cmd_res.log_records:
                    session_log.log_resolution(rec)
                continue
            break

        picked = pick_suggestion(player_input, suggestions)
        if picked != player_input:
            print(f"> {picked}", flush=True)
            player_input = picked


if __name__ == "__main__":
    run()
