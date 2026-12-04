"""Optional post-generation prose bridge backed by a vintage-trained chat LLM."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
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
from ttrpg_crew.services.llm_call import run_completion

_PROMPTS_PATH = CONFIG_DIR / "vintage_prompts.yaml"
_JINJA_ENV = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False)
_TEMPLATE_CACHE: dict[str, Any] = {}

VALID_SCOPES = frozenset({"all", "gm", "companions"})

_OBSERVES_ONLY_RE = re.compile(r"^\[observes[^\]]*\]\.?$", re.I)
_OBSERVES_PREFIX_RE = re.compile(r"^\[observes[^\]]*\]\s*", re.I)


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


def load_vintage_config(*, scope_override: str | None = None) -> VintageConfig:
    cfg = config_section("vintage")
    raw_scope = (
        scope_override
        or os.getenv("TTRPG_VINTAGE_SCOPE")
        or str(cfg.get("scope") or "all")
    ).strip().lower()
    scope = raw_scope if raw_scope in VALID_SCOPES else "all"
    return VintageConfig(
        scope=scope,
        max_length_ratio=float(cfg.get("max_length_ratio", 2.5)),
        max_length_pad=int(cfg.get("max_length_pad", 120)),
        min_length_ratio=float(cfg.get("min_length_ratio", 0.25)),
        min_length_floor=int(cfg.get("min_length_floor", 80)),
    )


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
        config: VintageConfig | None = None,
        debug: bool = False,
    ) -> None:
        self.llm = llm
        self.config = config or load_vintage_config()
        self.debug = debug

    def handles(self, label: str) -> bool:
        if self.config.scope == "all":
            return True
        if label == "GM":
            return self.config.scope == "gm"
        return self.config.scope == "companions"

    def render_gm(
        self,
        draft: str,
        *,
        protagonist_name: str,
        companion_names: tuple[str, ...] = (),
        prior_violations: Sequence[Violation] = (),
    ) -> VintageResult:
        if not self.handles("GM"):
            return VintageResult(text=draft, applied=False, fallback_reason="out_of_scope")

        body, raw_tags, closing_prompt = _strip_gm_envelope(draft)
        if not body:
            return VintageResult(text=draft, applied=False, fallback_reason="empty_body")

        try:
            system = _render_prompt("gm_system", {})
            user = _render_prompt(
                "gm_user",
                {
                    "protagonist_name": protagonist_name,
                    "companion_names": ", ".join(companion_names),
                    "draft": body,
                },
            )
            res = run_completion(self.llm, system, user, debug=self.debug)
        except Exception as exc:
            return VintageResult(text=draft, applied=False, fallback_reason=f"llm_error: {exc}")

        cleaned = normalize_rewrite(res.text, "")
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
                secs=res.secs,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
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
                secs=res.secs,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
            )

        return VintageResult(
            text=restored,
            applied=True,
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
    ) -> VintageResult:
        if not self.handles(label):
            return VintageResult(text=draft, applied=False, fallback_reason="out_of_scope")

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

        try:
            system = _render_prompt("companion_system", {"character_name": character_name})
            user = _render_prompt(
                "companion_user",
                {
                    "character_name": character_name,
                    "persona": persona,
                    "speech_patterns": speech_patterns,
                    "examples": examples,
                    "draft": spoken,
                },
            )
            res = run_completion(self.llm, system, user, debug=self.debug)
        except Exception as exc:
            return VintageResult(text=draft, applied=False, fallback_reason=f"llm_error: {exc}")

        cleaned = normalize_rewrite(res.text, character_name)
        cleaned = strip_companion_prompt(cleaned).strip()

        length_err = _length_rejection(spoken, cleaned, self.config)
        if length_err:
            return VintageResult(
                text=draft,
                applied=False,
                fallback_reason=length_err,
                secs=res.secs,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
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
                secs=res.secs,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
            )

        return VintageResult(
            text=cleaned,
            applied=True,
            secs=res.secs,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
        )
