"""Optional post-generation prose bridge backed by a vintage-trained chat LLM."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import time
from typing import Any, Mapping, Sequence

from jinja2 import StrictUndefined
from jinja2.sandbox import SandboxedEnvironment

from ttrpg_crew.config_loader import CONFIG_DIR, config_section, load_yaml_config
from ttrpg_crew.game.validator import (
    _ROLL_TAG_RE,
    _SCENE_TAG_RE,
    Violation,
    audit,
    duplicate_companion_line,
    extract_closing_prompt,
    extract_roll_tag,
    extract_scene_tags,
    normalize_rewrite,
    strip_companion_prompt,
    strip_speaker_label,
)
from ttrpg_crew.services.llm_call import json_completion, run_completion, text_completion

_PROMPTS_PATH = CONFIG_DIR / "vintage_prompts.yaml"
_JINJA_ENV = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)
_TEMPLATE_CACHE: dict[str, Any] = {}

VALID_SCOPES = frozenset({"all", "gm", "companions"})
VALID_MODES = frozenset({"direct", "liaison"})
VALID_APIS = frozenset({"chat", "completion"})

_LIAISON_IN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "period_draft": {"type": "string"},
        "term_map": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "kavath": {"type": "string"},
                    "period": {"type": "string"},
                },
                "required": ["kavath", "period"],
            },
        },
    },
    "required": ["period_draft", "term_map"],
}

_OBSERVES_ONLY_RE = re.compile(r"^\[observes[^\]]*\]\.?$", re.I)
_OBSERVES_PREFIX_RE = re.compile(r"^\[observes[^\]]*\]\s*", re.I)

_PROPER_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-z]+(?:-[A-Z][a-z]+)?(?:\s+(?:of\s+the\s+)?[A-Z][a-z]+(?:-[A-Z][a-z]+)?){1,3})\b"
)
_CASE_SENSITIVE_TERMS = (
    "Council marks",
    "Conclave marks",
    "Clade marks",
    "Clade coin",
    "Veil turn",
    "Dross",
    "Census",
    "Resonant",
    "Threadwright",
    "Smithwright",
    "Reminiscent",
    "Reliquarian",
    "Fellow",
    "Factor",
    "Observer",
    "Probationer",
    "Hollowed",
    "Dreg",
    "Lapsed",
    "Faded",
    "Sound",
    "Temper",
    "Despair",
    "Rage",
    "Bliss",
    "Terror",
)
_CASE_INSENSITIVE_TERMS = (
    "keeping box",
    "stalk-sheet",
    "stalk sheet",
    "wash-spiked",
    "assay",
    "On my fire",
    "Veil take it",
)


def extract_locked_terms(draft: str, *, extra_terms: Sequence[str] = ()) -> tuple[str, ...]:
    """Extract proper names, faction titles, and setting terms present in draft."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        cleaned = " ".join(term.split()).strip(".,;:!?\"'")
        key = cleaned.casefold()
        if cleaned and key not in seen:
            seen.add(key)
            found.append(cleaned)

    for term in extra_terms:
        if term and re.search(rf"\b{re.escape(term)}\b", draft, re.I):
            _add(term)

    for term in _CASE_SENSITIVE_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", draft):
            _add(term)

    for term in _CASE_INSENSITIVE_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", draft, re.I):
            _add(term)

    for match in _PROPER_PHRASE_RE.finditer(draft):
        phrase = match.group(0)
        if not phrase.lower().startswith(("the ", "if ", "when ", "what ", "you ", "your ")):
            _add(phrase)

    return tuple(found[:18])


def _phase_note(game_state_name: str) -> str:
    docs = load_yaml_config(_PROMPTS_PATH)
    guidance = docs.get("phase_guidance")
    if not isinstance(guidance, dict):
        return ""
    key = (game_state_name or "narrative").strip().lower()
    if key in ("opening", "session_start"):
        key = "opening_scene"
    elif key == "recap":
        key = "session_resume"
    elif key in ("downtime", "camp"):
        key = "banter"
    return " ".join(str(guidance.get(key) or guidance.get("narrative") or "").split())


def is_observes_only(text: str) -> bool:
    """Return True when text is solely an [observes...] marker with no spoken line."""
    return bool(_OBSERVES_ONLY_RE.match((text or "").strip()))

_STRUCTURAL_RULES = frozenset(
    {
        "player_puppeteering",
        "gm_speaks_for_companion",
        "option_menu",
        "gm_fabricated_roll",
        "missing_prompt",
        "companion_narrator",
        "duplicate_companion_line",
    }
)


@dataclass(frozen=True)
class VintageConfig:
    scope: str = "all"
    mode: str = "direct"
    stylist_api: str = "chat"
    completion_max_tokens: int = 220
    max_length_ratio: float = 2.5
    max_length_pad: int = 120
    min_length_ratio: float = 0.25
    min_length_floor: int = 80


@dataclass(frozen=True)
class VintageResult:
    text: str
    applied: bool
    fallback_reason: str = ""
    secs: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass
class LiaisonPacket:
    label: str
    is_gm: bool
    draft: str
    body: str
    raw_tags: list[str]
    closing_prompt: str
    character_name: str
    protagonist_name: str
    companion_names: tuple[str, ...]
    prior_violations: list[Violation]
    game_state_name: str
    persona: str = ""
    speech_patterns: str = ""
    locked_terms: tuple[str, ...] = ()
    period_draft: str = ""
    term_map: list[tuple[str, str]] = field(default_factory=list)
    secs_in: float = 0.0
    styled_text: str = ""
    secs_style: float = 0.0
    style_prompt_tokens: int | None = None
    style_completion_tokens: int | None = None
    skip_reason: str = ""


def load_vintage_config(
    *,
    scope_override: str | None = None,
    mode_override: str | None = None,
    api_override: str | None = None,
) -> VintageConfig:
    cfg = config_section("vintage")
    raw_scope = (
        scope_override
        or os.getenv("TTRPG_VINTAGE_SCOPE")
        or str(cfg.get("scope") or "all")
    ).strip().lower()
    scope = raw_scope if raw_scope in VALID_SCOPES else "all"

    raw_mode = (
        mode_override
        or os.getenv("TTRPG_VINTAGE_MODE")
        or str(cfg.get("mode") or "direct")
    ).strip().lower()
    mode = raw_mode if raw_mode in VALID_MODES else "direct"

    raw_api = (
        api_override
        or os.getenv("TTRPG_VINTAGE_API")
        or str(cfg.get("stylist_api") or "chat")
    ).strip().lower()
    stylist_api = raw_api if raw_api in VALID_APIS else "chat"

    return VintageConfig(
        scope=scope,
        mode=mode,
        stylist_api=stylist_api,
        completion_max_tokens=max(32, int(cfg.get("completion_max_tokens", 220))),
        max_length_ratio=float(cfg.get("max_length_ratio", 2.5)),
        max_length_pad=int(cfg.get("max_length_pad", 120)),
        min_length_ratio=float(cfg.get("min_length_ratio", 0.25)),
        min_length_floor=int(cfg.get("min_length_floor", 80)),
    )


def _parse_liaison_in(raw: str) -> tuple[str, list[tuple[str, str]]]:
    match = re.search(r"\{.*\}", raw or "", re.S)
    if not match:
        return "", []
    try:
        data = json.loads(match.group(0))
    except (ValueError, TypeError):
        return "", []
    if not isinstance(data, dict):
        return "", []
    period_draft = str(data.get("period_draft") or "").strip()
    pairs: list[tuple[str, str]] = []
    for item in data.get("term_map") or ():
        if isinstance(item, dict):
            k = str(item.get("kavath") or "").strip()
            p = str(item.get("period") or "").strip()
            if k and p:
                pairs.append((k, p))
    return period_draft, pairs


def _format_term_map(term_map: Sequence[tuple[str, str]]) -> str:
    if not term_map:
        return "(no setting terms swapped)"
    return "\n".join(f"- {k} -> {p}" for k, p in term_map)


_LIAISON_PLACEHOLDERS = (
    "cinder-fuel",
    "foundry coin",
    "stamped coin",
    "bell-turn",
    "shift bell",
    "cheap damp paper",
    "iron keepsake box",
    "smelter's works",
)


def _restore_mapped_terms(
    text: str,
    original: str,
    term_map: Sequence[tuple[str, str]],
) -> str:
    """Deterministically swap any remaining multi-word or distinctive period terms back to Kavath."""
    if not text or not term_map:
        return text
    ordered = sorted(
        ((k, p) for k, p in term_map if k and p and k.casefold() != p.casefold()),
        key=lambda pair: len(pair[1]),
        reverse=True,
    )
    out = text
    for kavath, period in ordered:
        # Skip overly short generic single words unless absent from original and clearly distinct.
        if " " not in period and len(period) < 5:
            continue
        pattern = re.compile(rf"\b{re.escape(period)}s?\b", re.I)
        if not pattern.search(original):
            def _sub(match: re.Match, target: str = kavath) -> str:
                matched = match.group(0)
                if matched[:1].isupper() and target[:1].islower():
                    return target[0].upper() + target[1:]
                return target
            out = pattern.sub(_sub, out)
    return out


def _placeholder_leak(
    fitted: str,
    original: str,
    term_map: Sequence[tuple[str, str]],
) -> str:
    """Return fallback reason if a liaison period-world substitute leaked into fitted output."""
    candidates = list(_LIAISON_PLACEHOLDERS)
    for kavath, period in term_map:
        if period and period.casefold() != kavath.casefold() and (" " in period or "-" in period):
            candidates.append(period)
    leaked: list[str] = []
    seen: set[str] = set()
    for term in candidates:
        key = term.casefold()
        if key in seen or len(term) < 4:
            continue
        seen.add(key)
        pattern = rf"\b{re.escape(term)}s?\b"
        if re.search(pattern, fitted, re.I) and not re.search(pattern, original, re.I):
            leaked.append(term)
    if leaked:
        return f"liaison_placeholder_leak ({', '.join(leaked[:4])})"
    return ""


def _render_prompt(key: str, variables: dict[str, Any]) -> str:
    docs = load_yaml_config(_PROMPTS_PATH)
    raw = str(docs.get(key) or "")
    if not raw:
        raise ValueError(f"Missing '{key}' template in {_PROMPTS_PATH}")
    template = _TEMPLATE_CACHE.get(raw)
    if template is None:
        template = _JINJA_ENV.from_string(raw)
        _TEMPLATE_CACHE[raw] = template
    return template.render(**variables).strip()


def _strip_gm_envelope(text: str) -> tuple[str, list[str], str]:
    """Detach tags and closing prompt verbatim so the prose model cannot mutate them."""
    cleaned = strip_speaker_label(text, "GM")
    scene_tags = [m.group(0) for m in _SCENE_TAG_RE.finditer(cleaned)]
    roll_tags = [m.group(0) for m in _ROLL_TAG_RE.finditer(cleaned)]
    raw_tags = scene_tags + roll_tags

    body, _, _ = extract_scene_tags(cleaned)
    body, _ = extract_roll_tag(body)
    body, closing_prompt = extract_closing_prompt(body)
    return body.strip(), raw_tags, closing_prompt


def _restore_gm_envelope(body: str, raw_tags: list[str], closing_prompt: str) -> str:
    parts = [body.strip()]
    if closing_prompt:
        parts.append(closing_prompt)
    if raw_tags:
        parts.append(" ".join(raw_tags))
    return "\n\n".join(p for p in parts if p)


def _length_rejection(source: str, rendered: str, config: VintageConfig) -> str:
    src_len = len(source.strip())
    out_len = len(rendered.strip())
    if out_len == 0:
        return "empty_output"
    max_allowed = int(src_len * config.max_length_ratio) + config.max_length_pad
    if out_len > max_allowed:
        return f"length_blowup ({out_len} > {max_allowed})"
    if src_len >= config.min_length_floor:
        min_allowed = int(src_len * config.min_length_ratio)
        if out_len < min_allowed:
            return f"length_truncation ({out_len} < {min_allowed})"
    return ""


def _audit_regression(
    new_violations: Sequence[Violation],
    prior_violations: Sequence[Violation],
) -> str:
    prior_structural = {v.rule for v in prior_violations if v.rule in _STRUCTURAL_RULES}
    new_structural = {v.rule for v in new_violations if v.rule in _STRUCTURAL_RULES}
    added_structural = sorted(new_structural - prior_structural)
    if added_structural:
        return f"audit_regression ({', '.join(added_structural)})"
    if len(new_violations) > len(prior_violations):
        rules = ", ".join(v.rule for v in new_violations)
        return f"audit_regression ({rules})"
    return ""


def _format_speech_patterns(raw: Any) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, (list, tuple)):
        return "; ".join(str(item).strip() for item in raw if str(item).strip())
    return ""


class VintageBridge:
    def __init__(
        self,
        llm: Any,
        *,
        brain_llm: Any = None,
        config: VintageConfig | None = None,
        debug: bool = False,
    ) -> None:
        self.llm = llm
        self.brain_llm = brain_llm
        self.config = config or load_vintage_config()
        self.debug = debug

    @property
    def uses_liaison(self) -> bool:
        return self.config.mode == "liaison" and self.brain_llm is not None

    def handles(self, label: str) -> bool:
        if self.config.scope == "all":
            return True
        if label == "GM":
            return self.config.scope == "gm"
        return self.config.scope == "companions"

    def liaison_directive(self, label: str) -> str:
        """Return the liaison-mode prompt cue for the modern brain, or '' if out of scope."""
        if not self.handles(label):
            return ""
        key = "liaison_gm_directive" if label == "GM" else "liaison_companion_directive"
        docs = load_yaml_config(_PROMPTS_PATH)
        return str(docs.get(key) or "").strip()

    def _finalize_gm(
        self,
        *,
        draft: str,
        body: str,
        raw_tags: list[str],
        closing_prompt: str,
        raw_rendered: str,
        protagonist_name: str,
        companion_names: tuple[str, ...],
        prior_violations: Sequence[Violation],
        secs: float,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> VintageResult:
        cleaned = normalize_rewrite(raw_rendered, "")
        cleaned, _, _ = extract_scene_tags(cleaned)
        cleaned, _ = extract_roll_tag(cleaned)
        if closing_prompt:
            cleaned, _ = extract_closing_prompt(cleaned)
        cleaned = cleaned.strip()

        length_err = _length_rejection(body, cleaned, self.config)
        if length_err:
            return VintageResult(
                text=draft,
                applied=False,
                fallback_reason=length_err,
                secs=secs,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        restored = _restore_gm_envelope(cleaned, raw_tags, closing_prompt)
        new_violations = audit(
            "GM",
            restored,
            protagonist_name=protagonist_name,
            companions=companion_names,
        )
        reg_err = _audit_regression(new_violations, prior_violations)
        if reg_err:
            return VintageResult(
                text=draft,
                applied=False,
                fallback_reason=reg_err,
                secs=secs,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        return VintageResult(
            text=restored,
            applied=True,
            secs=secs,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def _finalize_companion(
        self,
        *,
        draft: str,
        spoken: str,
        raw_rendered: str,
        label: str,
        character_name: str,
        protagonist_name: str,
        companion_names: tuple[str, ...],
        prior_companion_lines: Sequence[str],
        prior_violations: Sequence[Violation],
        secs: float,
        prompt_tokens: int | None,
        completion_tokens: int | None,
    ) -> VintageResult:
        cleaned = normalize_rewrite(raw_rendered, character_name)
        cleaned = strip_companion_prompt(cleaned).strip()

        length_err = _length_rejection(spoken, cleaned, self.config)
        if length_err:
            return VintageResult(
                text=draft,
                applied=False,
                fallback_reason=length_err,
                secs=secs,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        new_violations = list(
            audit(
                label,
                cleaned,
                protagonist_name=protagonist_name,
                companions=companion_names,
                character_name=character_name,
            )
        )
        dup = duplicate_companion_line(cleaned, list(prior_companion_lines))
        if dup is not None:
            new_violations.append(dup)

        reg_err = _audit_regression(new_violations, prior_violations)
        if reg_err:
            return VintageResult(
                text=draft,
                applied=False,
                fallback_reason=reg_err,
                secs=secs,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        return VintageResult(
            text=cleaned,
            applied=True,
            secs=secs,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def prepare_liaison(
        self,
        draft: str,
        *,
        label: str,
        character_name: str = "",
        profile: Mapping[str, Any] | None = None,
        protagonist_name: str = "Player",
        companion_names: tuple[str, ...] = (),
        prior_violations: Sequence[Violation] = (),
        game_state_name: str = "narrative",
        locked_terms: Sequence[str] = (),
    ) -> LiaisonPacket:
        """Step 1 (Brain): translate Kavath draft into period-native terms + term map."""
        is_gm = label == "GM"
        if not self.handles(label):
            return LiaisonPacket(
                label=label,
                is_gm=is_gm,
                draft=draft,
                body="",
                raw_tags=[],
                closing_prompt="",
                character_name=character_name,
                protagonist_name=protagonist_name,
                companion_names=companion_names,
                prior_violations=list(prior_violations),
                game_state_name=game_state_name,
                skip_reason="out_of_scope",
            )

        if is_gm:
            body, raw_tags, closing_prompt = _strip_gm_envelope(draft)
            skip = "empty_body" if not body else ""
            persona = ""
            speech_patterns = ""
        else:
            stripped = draft.strip()
            raw_tags, closing_prompt = [], ""
            if not stripped:
                body, skip = "", "empty_draft"
            elif is_observes_only(stripped):
                body, skip = "", "observes"
            else:
                body = _OBSERVES_PREFIX_RE.sub("", stripped).strip()
                skip = "observes" if not body else ""
            prof = profile or {}
            persona = str(prof.get("persona") or prof.get("role") or "").strip()
            speech_patterns = _format_speech_patterns(prof.get("speech_patterns"))

        terms = extract_locked_terms(body, extra_terms=locked_terms) if body else ()
        packet = LiaisonPacket(
            label=label,
            is_gm=is_gm,
            draft=draft,
            body=body,
            raw_tags=raw_tags,
            closing_prompt=closing_prompt,
            character_name=character_name,
            protagonist_name=protagonist_name,
            companion_names=companion_names,
            prior_violations=list(prior_violations),
            game_state_name=game_state_name,
            persona=persona,
            speech_patterns=speech_patterns,
            locked_terms=terms,
            skip_reason=skip,
        )
        if skip:
            return packet

        t0 = time.perf_counter()
        try:
            system = _render_prompt("liaison_translate_in_system", {})
            user = _render_prompt(
                "liaison_translate_in_user",
                {
                    "speaker_label": "Game Master" if is_gm else character_name,
                    "game_state_name": game_state_name,
                    "phase_note": _phase_note(game_state_name),
                    "persona": persona,
                    "draft": body,
                },
            )
            raw = json_completion(
                self.brain_llm,
                system,
                user,
                schema=_LIAISON_IN_SCHEMA,
                name="liaison_translate_in",
            )
            period_draft, term_map = _parse_liaison_in(raw)
        except Exception:
            period_draft, term_map = "", []
        packet.secs_in = time.perf_counter() - t0
        packet.period_draft = period_draft or body
        packet.term_map = term_map
        return packet

    def run_liaison_stylist(self, packet: LiaisonPacket) -> LiaisonPacket:
        """Step 2 (Stylist): render the period-native draft via chat or completion API."""
        if packet.skip_reason:
            return packet
        try:
            if self.config.stylist_api == "completion":
                tpl = "liaison_completion_gm" if packet.is_gm else "liaison_completion_companion"
                prompt = _render_prompt(
                    tpl,
                    {
                        "character_name": packet.character_name,
                        "speech_patterns": packet.speech_patterns,
                        "period_draft": packet.period_draft,
                    },
                )
                res = text_completion(
                    self.llm,
                    prompt,
                    max_tokens=self.config.completion_max_tokens,
                    stop=["\n\n", "Plain note:", "---"],
                )
            elif packet.is_gm:
                system = _render_prompt("liaison_stylist_gm_system", {})
                user = _render_prompt(
                    "liaison_stylist_gm_user",
                    {
                        "game_state_name": packet.game_state_name,
                        "phase_note": _phase_note(packet.game_state_name),
                        "period_draft": packet.period_draft,
                    },
                )
                res = run_completion(self.llm, system, user, debug=self.debug)
            else:
                system = _render_prompt(
                    "liaison_stylist_companion_system",
                    {"character_name": packet.character_name},
                )
                user = _render_prompt(
                    "liaison_stylist_companion_user",
                    {
                        "character_name": packet.character_name,
                        "speech_patterns": packet.speech_patterns,
                        "game_state_name": packet.game_state_name,
                        "phase_note": _phase_note(packet.game_state_name),
                        "period_draft": packet.period_draft,
                    },
                )
                res = run_completion(self.llm, system, user, debug=self.debug)
            packet.styled_text = res.text.strip()
            packet.secs_style = res.secs
            packet.style_prompt_tokens = res.prompt_tokens
            packet.style_completion_tokens = res.completion_tokens
        except Exception as exc:
            packet.skip_reason = f"llm_error: {exc}"
        return packet

    def finish_liaison(
        self,
        packet: LiaisonPacket,
        *,
        prior_companion_lines: Sequence[str] = (),
    ) -> VintageResult:
        """Step 3 (Brain): fit the stylist's period prose back into Kavath canon."""
        if packet.skip_reason:
            return VintageResult(
                text=packet.draft,
                applied=False,
                fallback_reason=packet.skip_reason,
                secs=packet.secs_in + packet.secs_style,
            )
        if not packet.styled_text:
            return VintageResult(
                text=packet.draft,
                applied=False,
                fallback_reason="empty_output",
                secs=packet.secs_in + packet.secs_style,
            )

        term_map_text = _format_term_map(packet.term_map)
        try:
            if packet.is_gm:
                system = _render_prompt("liaison_fit_back_gm_system", {})
                user = _render_prompt(
                    "liaison_fit_back_gm_user",
                    {
                        "original_draft": packet.body,
                        "term_map_text": term_map_text,
                        "locked_terms": ", ".join(packet.locked_terms),
                        "styled_draft": packet.styled_text,
                        "protagonist_name": packet.protagonist_name,
                        "companion_names": ", ".join(packet.companion_names),
                    },
                )
            else:
                system = _render_prompt(
                    "liaison_fit_back_companion_system",
                    {"character_name": packet.character_name},
                )
                user = _render_prompt(
                    "liaison_fit_back_companion_user",
                    {
                        "character_name": packet.character_name,
                        "speech_patterns": packet.speech_patterns,
                        "original_draft": packet.body,
                        "term_map_text": term_map_text,
                        "locked_terms": ", ".join(packet.locked_terms),
                        "styled_draft": packet.styled_text,
                    },
                )
            res = run_completion(self.brain_llm, system, user, debug=self.debug)
        except Exception as exc:
            return VintageResult(
                text=packet.draft,
                applied=False,
                fallback_reason=f"llm_error: {exc}",
                secs=packet.secs_in + packet.secs_style,
            )

        total_secs = packet.secs_in + packet.secs_style + res.secs
        pt = (packet.style_prompt_tokens or 0) + (res.prompt_tokens or 0) or None
        ct = (packet.style_completion_tokens or 0) + (res.completion_tokens or 0) or None

        fitted_text = _restore_mapped_terms(res.text, packet.body, packet.term_map)
        leak_err = _placeholder_leak(fitted_text, packet.body, packet.term_map)
        if leak_err:
            return VintageResult(
                text=packet.draft,
                applied=False,
                fallback_reason=leak_err,
                secs=total_secs,
                prompt_tokens=pt,
                completion_tokens=ct,
            )

        if packet.is_gm:
            return self._finalize_gm(
                draft=packet.draft,
                body=packet.body,
                raw_tags=packet.raw_tags,
                closing_prompt=packet.closing_prompt,
                raw_rendered=fitted_text,
                protagonist_name=packet.protagonist_name,
                companion_names=packet.companion_names,
                prior_violations=packet.prior_violations,
                secs=total_secs,
                prompt_tokens=pt,
                completion_tokens=ct,
            )
        return self._finalize_companion(
            draft=packet.draft,
            spoken=packet.body,
            raw_rendered=fitted_text,
            label=packet.label,
            character_name=packet.character_name,
            protagonist_name=packet.protagonist_name,
            companion_names=packet.companion_names,
            prior_companion_lines=prior_companion_lines,
            prior_violations=packet.prior_violations,
            secs=total_secs,
            prompt_tokens=pt,
            completion_tokens=ct,
        )

    def render_gm(
        self,
        draft: str,
        *,
        protagonist_name: str,
        companion_names: tuple[str, ...] = (),
        prior_violations: Sequence[Violation] = (),
        game_state_name: str = "narrative",
        locked_terms: Sequence[str] = (),
    ) -> VintageResult:
        if not self.handles("GM"):
            return VintageResult(text=draft, applied=False, fallback_reason="out_of_scope")

        if self.uses_liaison:
            packet = self.prepare_liaison(
                draft,
                label="GM",
                protagonist_name=protagonist_name,
                companion_names=companion_names,
                prior_violations=prior_violations,
                game_state_name=game_state_name,
                locked_terms=locked_terms,
            )
            packet = self.run_liaison_stylist(packet)
            return self.finish_liaison(packet)

        body, raw_tags, closing_prompt = _strip_gm_envelope(draft)
        if not body:
            return VintageResult(text=draft, applied=False, fallback_reason="empty_body")

        terms = extract_locked_terms(body, extra_terms=locked_terms)

        try:
            if self.config.stylist_api == "completion":
                prompt = _render_prompt("liaison_completion_gm", {"period_draft": body})
                res = text_completion(
                    self.llm,
                    prompt,
                    max_tokens=self.config.completion_max_tokens,
                    stop=["\n\n", "Plain note:", "---"],
                )
            else:
                system = _render_prompt("gm_system", {})
                user = _render_prompt(
                    "gm_user",
                    {
                        "protagonist_name": protagonist_name,
                        "companion_names": ", ".join(companion_names),
                        "game_state_name": game_state_name,
                        "phase_note": _phase_note(game_state_name),
                        "locked_terms": ", ".join(terms),
                        "draft": body,
                    },
                )
                res = run_completion(self.llm, system, user, debug=self.debug)
        except Exception as exc:
            return VintageResult(text=draft, applied=False, fallback_reason=f"llm_error: {exc}")

        return self._finalize_gm(
            draft=draft,
            body=body,
            raw_tags=raw_tags,
            closing_prompt=closing_prompt,
            raw_rendered=res.text,
            protagonist_name=protagonist_name,
            companion_names=companion_names,
            prior_violations=prior_violations,
            secs=res.secs,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
        )

    def render_companion(
        self,
        draft: str,
        *,
        label: str,
        character_name: str,
        profile: Mapping[str, Any] | None = None,
        protagonist_name: str = "Player",
        companion_names: tuple[str, ...] = (),
        prior_companion_lines: Sequence[str] = (),
        prior_violations: Sequence[Violation] = (),
        game_state_name: str = "narrative",
        locked_terms: Sequence[str] = (),
    ) -> VintageResult:
        if not self.handles(label):
            return VintageResult(text=draft, applied=False, fallback_reason="out_of_scope")

        if self.uses_liaison:
            packet = self.prepare_liaison(
                draft,
                label=label,
                character_name=character_name,
                profile=profile,
                protagonist_name=protagonist_name,
                companion_names=companion_names,
                prior_violations=prior_violations,
                game_state_name=game_state_name,
                locked_terms=locked_terms,
            )
            packet = self.run_liaison_stylist(packet)
            return self.finish_liaison(packet, prior_companion_lines=prior_companion_lines)

        stripped = draft.strip()
        if not stripped:
            return VintageResult(text=draft, applied=False, fallback_reason="empty_draft")
        if is_observes_only(stripped):
            return VintageResult(text=draft, applied=False, fallback_reason="observes")
        spoken = _OBSERVES_PREFIX_RE.sub("", stripped).strip()
        if not spoken:
            return VintageResult(text=draft, applied=False, fallback_reason="observes")

        prof = profile or {}
        persona = str(prof.get("persona") or prof.get("role") or "").strip()
        speech_patterns = _format_speech_patterns(prof.get("speech_patterns"))
        raw_examples = prof.get("examples") or ()
        examples = [str(ex).strip() for ex in raw_examples if str(ex).strip()][:4]
        terms = extract_locked_terms(spoken, extra_terms=locked_terms)

        try:
            if self.config.stylist_api == "completion":
                prompt = _render_prompt(
                    "liaison_completion_companion",
                    {
                        "character_name": character_name,
                        "speech_patterns": speech_patterns,
                        "period_draft": spoken,
                    },
                )
                res = text_completion(
                    self.llm,
                    prompt,
                    max_tokens=self.config.completion_max_tokens,
                    stop=["\n\n", "Plain note:", "---"],
                )
            else:
                system = _render_prompt("companion_system", {"character_name": character_name})
                user = _render_prompt(
                    "companion_user",
                    {
                        "character_name": character_name,
                        "game_state_name": game_state_name,
                        "phase_note": _phase_note(game_state_name),
                        "locked_terms": ", ".join(terms),
                        "persona": persona,
                        "speech_patterns": speech_patterns,
                        "examples": examples,
                        "draft": spoken,
                    },
                )
                res = run_completion(self.llm, system, user, debug=self.debug)
        except Exception as exc:
            return VintageResult(text=draft, applied=False, fallback_reason=f"llm_error: {exc}")

        return self._finalize_companion(
            draft=draft,
            spoken=spoken,
            raw_rendered=res.text,
            label=label,
            character_name=character_name,
            protagonist_name=protagonist_name,
            companion_names=companion_names,
            prior_companion_lines=prior_companion_lines,
            prior_violations=prior_violations,
            secs=res.secs,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
        )
