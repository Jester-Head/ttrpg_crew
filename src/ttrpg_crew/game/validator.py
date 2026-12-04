"""Rule-based output auditor and text normalizer for GM and companion beats."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ttrpg_crew.config_loader import config_section, load_text_lines
from ttrpg_crew.game.roll_request import RollRequest, parse_roll_tag

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

_DEFAULT_AUDIT = {
    "companion_bloat_words": 35,
    "em_dash_max": 3,
    "cluster_min": 2,
    "density_min": 3,
    "duplicate_similarity": 0.8,
}


def _audit_cfg() -> dict:
    cfg = config_section("audit")
    out = dict(_DEFAULT_AUDIT)
    for key, default in out.items():
        if key in cfg:
            try:
                out[key] = type(default)(cfg[key])
            except (TypeError, ValueError):
                pass
    return out


def _config_terms(filename: str) -> list[str]:
    return load_text_lines(_CONFIG_DIR / filename)


@dataclass
class Violation:
    rule: str
    detail: str
    suggestion: str = ""


# Excludes stative and perception verbs (stand, see, hear) so GM scene framing passes.
_AGENCY_VERBS = (
    r"(?:feels?|felt|thinks?|thought|knows?|knew|remembers?|realizes?|decides?|"
    r"wants?|wishes?|grabs?|grips?|gripped|draws?|drew|swings?|strikes?|runs?|ran|"
    r"walks?|steps?|reaches?|says?|said|repl(?:y|ies)|shouts?|whispers?|murmurs?|"
    r"mutters?|asks?|answers?|charges?|lunges?|attacks?|dodges?|chooses?|refuses?|"
    r"agrees?|stares?|stared|gazes?|gazed|sighs?|sighed|exhales?|exhaled|"
    r"lets?\s+out|makes?\s+your\s+choice)"
)

_GM_PUPPET_VERB_RE = re.compile(r"\byou\s+(?:\w+\s+){0,1}" + _AGENCY_VERBS + r"\b", re.I)
# Inner-life nouns only; physical nouns like "blood on your hands" are allowed.
_GM_PUPPET_POSS_RE = re.compile(
    r"\byour\s+(?:\w+\s+){0,2}"
    r"(?:mind|memor(?:y|ies)|thoughts?|feelings?|resolve|courage|will|"
    r"conscience|soul|guilt|fear|dread)\b",
    re.I,
)
CLOSING_PROMPT_WORDS = (
    r"(?:what\s+(?:do|will)\s+you\s+do|what\s+do\s+you\s+say"
    r"|how\s+do\s+you\s+respond|what'?s\s+your\s+(?:move|next\s+move))"
)
_PROMPT_RE = re.compile(CLOSING_PROMPT_WORDS + r"\s*\??", re.I)

_OPTION_RE = re.compile(r"\(\s*[A-Da-d]\s*\)|(?:^|\n)\s*[A-D1-4][.)]\s+\S", re.M)

_MECH_RE = re.compile(
    r"\b\d+d\d+\b|\bDC\s*\d+|\broll(?:s|ed|ing)?\b|"
    r"\bd(?:4|6|8|10|12|20|100)\b|\bAC\s*\d+\b|\bhit\s+(?:points?|dice)\b|(?-i:\bHP\b)|"
    r"\bsaving\s+throws?\b|\bspell\s+slots?\b|\bproficiency\s+bonus\b|"
    r"\bability\s+checks?\b|\bheroic\s+inspiration\b|"
    r"\bspend(?:s|ing)?\s+(?:my\s+|your\s+)?inspiration\b",
    re.I,
)

# Flags GM narration that invents dice rolls, totals, or HP/damage numbers.
# Does not flag plain DC references in stakes or stripped [ROLL: ...] tags.
_GM_FABRICATED_MECH_RE = re.compile(
    r"\b\d+d\d+\b"
    r"|\b(?:you\s+)?roll(?:s|ed)?\s+(?:a\s+)?(?:natural\s+)?\d+\b"
    r"|\bnatural\s+(?:1|20)\b"
    r"|\b\d+\s*[+-]\s*\d+\s*=\s*\d+\b"
    r"|\b(?:take|takes|took|lose|loses|lost|deal|deals|dealt|regain|regains|heal|heals)\s+\d+\s+(?:points?\s+of\s+)?(?:damage|HP|hit\s+points?)\b"
    r"|(?-i:\b\d+\s+HP\b)",
    re.I,
)


def _snippet(match: re.Match) -> str:
    text = match.string
    start = max(0, match.start() - 20)
    end = min(len(text), match.end() + 20)
    return "…" + text[start:end].strip() + "…"


# Excludes static presence verbs (stands, waits, is, remains) so the GM can note presence.
_COMPANION_VOICE_VERBS = (
    r"(?:says?|said|murmurs?|murmured|whispers?|whispered|mutters?|muttered|"
    r"asks?|asked|repl(?:y|ies|ied)|answers?|answered|adds?|added|growls?|"
    r"sighs?|hisses?|snaps?|calls?|shouts?|leans?|nods?|grins?|smiles?|"
    r"warns?|offers?|insists?|scoffs?|watches?|shifts?|considers?|studies?|"
    r"glances?|darts?|hardens?|tenses?|stiffens?|frowns?|winces?|tilts?|"
    r"regards?|flinches?|bristles?|perch(?:es|ed)?|readies|eyes)"
)
_COMPANION_BODY_NOUNS = (
    r"(?:face|eyes|gaze|voice|hands?|expression|jaw|shoulders?|brow|lips|"
    r"fingers?|head|mouth|features?)"
)


def _name_aliases(name: str) -> tuple[str, ...]:
    """Return full name and first token (3+ chars), ordered longest first."""
    cleaned = " ".join((name or "").split())
    if not cleaned:
        return ()
    parts = cleaned.split()
    aliases = [cleaned]
    if len(parts) > 1 and len(parts[0]) >= 3 and parts[0].casefold() != cleaned.casefold():
        aliases.append(parts[0])
    return tuple(aliases)


@lru_cache(maxsize=None)
def _companion_voice_res(name: str) -> tuple[re.Pattern, ...]:
    aliases = _name_aliases(name)
    if not aliases:
        return ()
    n = "(?:" + "|".join(re.escape(alias) for alias in aliases) + ")"
    return (
        re.compile(rf"\b{n}\b[,\s]+(?:\w+\s+){{0,3}}{_COMPANION_VOICE_VERBS}\b", re.I),
        re.compile(
            rf"(?:^|[.!?\n])\s*{n},\s+[^.!?\n,]{{1,80}},\s+(?:\w+\s+){{0,2}}{_COMPANION_VOICE_VERBS}\b",
            re.M | re.I,
        ),
        re.compile(rf"\b{n}['’]s\s+(?:\w+\s+){{0,2}}{_COMPANION_BODY_NOUNS}\b", re.I),
        re.compile(rf"\b{n}\b[^.!?\n]{{0,40}}[\"“]", re.I),
        re.compile(rf"^\s*{n}\s*:", re.M | re.I),
    )


@lru_cache(maxsize=None)
def _self_narrate_res(character_name: str) -> tuple[re.Pattern, ...]:
    cleaned = " ".join((character_name or "").split())
    if not cleaned:
        return ()
    parts = cleaned.split()
    patterns = [
        re.compile(rf"\b{re.escape(cleaned)}\b(?:['’]s\s+\w|\s+\w)", re.I),
    ]
    if len(parts) > 1 and len(parts[0]) >= 3:
        # Exclude the second name token so self-introductions ("I'm First Last.") pass.
        patterns.append(
            re.compile(
                rf"\b{re.escape(parts[0])}\b(?:['’]s\s+\w|\s+(?!{re.escape(parts[1])}\b)\w)",
                re.I,
            )
        )
    return tuple(patterns)


@lru_cache(maxsize=None)
def _player_narrate_re(protagonist_name: str) -> re.Pattern | None:
    aliases = _name_aliases(protagonist_name)
    if not aliases:
        return None
    n = "(?:" + "|".join(re.escape(alias) for alias in aliases) + ")"
    return re.compile(rf"\b{n}\b\s+{_AGENCY_VERBS}\b", re.I)


def audit_gm(
    text: str,
    *,
    protagonist_name: str = "Player",
    companions: tuple[str, ...] = (),
) -> list[Violation]:
    violations: list[Violation] = []

    voiced = []
    for name in companions:
        name = (name or "").strip()
        if not name:
            continue
        if any(pattern.search(text) for pattern in _companion_voice_res(name)):
            voiced.append(name)
    if voiced:
        violations.append(
            Violation(
                "gm_speaks_for_companion",
                f"voices/acts the companion(s): {', '.join(voiced)}",
                suggestion=(
                    "never speak or act for companions; note their presence at "
                    "most and let them respond as their own characters"
                ),
            )
        )

    # Blank out the closing prompt so "what do you do" does not match agency verbs.
    scannable = _PROMPT_RE.sub(" ", text)

    m = _GM_PUPPET_VERB_RE.search(scannable) or _GM_PUPPET_POSS_RE.search(scannable)
    if m:
        violations.append(
            Violation(
                "player_puppeteering",
                f"narrates the player: {_snippet(m)}",
                suggestion=(
                    "describe only the world and NPCs reacting; cut any line that "
                    "decides the player's action, speech, thought, or feeling"
                ),
            )
        )

    m = _OPTION_RE.search(text)
    if m:
        violations.append(
            Violation(
                "option_menu",
                f"lists explicit choices: {_snippet(m)}",
                suggestion="remove the labeled options; imply the paths through the fiction",
            )
        )

    visible_text, _, _ = extract_scene_tags(text)
    visible_text, roll_request = extract_roll_tag(visible_text)

    m = _GM_FABRICATED_MECH_RE.search(visible_text)
    if m:
        violations.append(
            Violation(
                "gm_fabricated_roll",
                f"invents dice, totals, or HP math: {_snippet(m)}",
                suggestion=(
                    "never roll dice or invent roll totals or HP numbers; frame the "
                    "stakes and emit [ROLL: skill=<Skill> dc=<N>] so the engine resolves it"
                ),
            )
        )

    if roll_request is None and "?" not in visible_text[-120:]:
        violations.append(
            Violation(
                "missing_prompt",
                "does not end by handing the turn back (no '?')",
                suggestion="end on the present moment and hand the turn back (e.g. 'What do you do?')",
            )
        )

    return violations


_SCENE_TAG_RE = re.compile(
    r"\[(?:"
    r"LOCATION:\s*(?P<location>[^\]]+)"
    r"|(?P<combat_end>COMBAT_END|END_COMBAT|COMBAT:\s*end)"
    r"|(?P<combat_start>COMBAT(?::[^\]]*)?)"
    r")\]",
    re.I,
)


def extract_scene_tags(text: str) -> tuple[str, str | None, str | None]:
    """Parse and strip [LOCATION:], [COMBAT:], and [COMBAT_END] tags from GM text.

    Returns (cleaned_text, location, combat_event) where combat_event is
    "start", "end", or None. When multiple tags appear, the last one wins.
    """
    location: str | None = None
    combat_event: str | None = None

    for match in _SCENE_TAG_RE.finditer(text):
        if match.group("location"):
            loc = match.group("location").strip()
            if loc:
                location = loc
        elif match.group("combat_end"):
            combat_event = "end"
        elif match.group("combat_start"):
            combat_event = "start"

    if location is None and combat_event is None:
        return text, None, None

    cleaned = _SCENE_TAG_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" ?\n ?", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, location, combat_event


def extract_combat_spec(text: str) -> str | None:
    """Return the adversary payload from the last [COMBAT: <spec>] start tag, if any."""
    spec: str | None = None
    for match in _SCENE_TAG_RE.finditer(text):
        if match.group("combat_end"):
            spec = None
        elif match.group("combat_start"):
            raw = match.group("combat_start")
            if ":" in raw:
                payload = raw.split(":", 1)[1].strip()
                spec = payload or None
            else:
                spec = None
    return spec


_ROLL_TAG_RE = re.compile(r"\[ROLL:\s*(?P<body>[^\]]+)\]", re.I)


def extract_roll_tag(text: str) -> tuple[str, RollRequest | None]:
    """Parse and strip [ROLL: ...] tags from GM text.

    Returns (cleaned_text, roll_request). When multiple valid tags appear, the
    last one wins.
    """
    request: RollRequest | None = None
    found_any = False
    for match in _ROLL_TAG_RE.finditer(text):
        found_any = True
        parsed = parse_roll_tag(match.group("body"))
        if parsed is not None:
            request = parsed

    if not found_any:
        return text, None

    cleaned = _ROLL_TAG_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" ?\n ?", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, request


# Leading wrapper requires whitespace or start-of-string so closing dialogue quotes stay intact.
_CLOSING_PROMPT_END_RE = re.compile(
    r'(?:(?<=\s)["*_]+|^["*_]+|(?<=\s)|^)'
    + CLOSING_PROMPT_WORDS
    + r'[?!.]*["*_]*\s*$',
    re.I,
)


def extract_closing_prompt(text: str) -> tuple[str, str]:
    """Split a trailing turn-handoff prompt off text, returning (body, prompt)."""
    m = _CLOSING_PROMPT_END_RE.search(text)
    if not m:
        return text, ""
    return text[: m.start()].rstrip(), m.group(0).strip(' "*_\n')


def strip_companion_prompt(text: str) -> str:
    return extract_closing_prompt(text)[0]


def strip_speaker_label(text: str, *labels: str) -> str:
    """Strip leading speaker labels (e.g. 'GM:', 'Name:') using full and first-name aliases."""
    expanded: list[str] = []
    seen: set[str] = set()
    for label in labels:
        for alias in _name_aliases(label):
            key = alias.casefold()
            if key not in seen:
                seen.add(key)
                expanded.append(alias)
    if not expanded:
        return text
    changed = True
    while changed:
        changed = False
        for alias in expanded:
            updated = re.sub(rf"^\s*{re.escape(alias)}\s*:\s*", "", text, flags=re.I)
            if updated != text:
                text = updated
                changed = True
    return text


# "Here is" form requires a rewrite keyword so dialogue like "Here is the key: take it." passes.
_REWRITE_LEADIN_RE = re.compile(
    r"^(?:here(?:'s| is)[^\n:]{0,40}?"
    r"(?:rewrit\w*|correct\w*|revis\w*|edit\w*|fix\w*|version|text|output)[^\n:]{0,20}:"
    r"|(?:the )?(?:rewritten|corrected|revised|edited|fixed)[^\n:]{0,40}:"
    r"|rewrite:|output:)\s*\n?",
    re.I,
)


def normalize_rewrite(text: str, character_name: str = "") -> str:
    """Strip code fences, lead-in labels, and speaker prefixes from an editor rewrite.

    Surrounding quotes are preserved because companion lines may be quoted speech.
    """
    t = text.strip()
    fence = re.match(r"^```[^\n]*\n(.*?)\n?```\s*$", t, re.S)
    if fence:
        t = fence.group(1).strip()
    t = _REWRITE_LEADIN_RE.sub("", t).strip()
    return strip_speaker_label(t, "GM", character_name).strip()


def audit_companion(
    text: str,
    *,
    protagonist_name: str = "Player",
    character_name: str = "",
) -> list[Violation]:
    violations: list[Violation] = []

    if character_name:
        if any(p.search(text) for p in _self_narrate_res(character_name)):
            violations.append(
                Violation(
                    "companion_narrator",
                    f"narrates themselves in third person ('{character_name} ...')",
                    suggestion=(
                        "speak in first person as the character; never describe "
                        "yourself by name or set the scene — that is the GM's job"
                    ),
                )
            )
    if _PROMPT_RE.search(text):
        violations.append(
            Violation(
                "companion_narrator",
                "hands the turn back to the player (GM behavior)",
                suggestion="never prompt the player; say your line and stop",
            )
        )

    m = _MECH_RE.search(text)
    if m:
        violations.append(
            Violation(
                "mechanics_leak",
                f"references mechanics: {_snippet(m)}",
                suggestion="describe the intent in fiction only; drop dice, rolls, DCs, HP, AC, saves, spell slots",
            )
        )

    player_re = _player_narrate_re(protagonist_name)
    m = player_re.search(text) if player_re else None
    if m:
        violations.append(
            Violation(
                "speaks_for_player",
                f"narrates the player: {_snippet(m)}",
                suggestion="react to the player instead; never describe what they do or say",
            )
        )

    stripped = text.strip()
    has_dialogue = any(q in text for q in ('"', "“", "”"))
    word_count = len(stripped.split())
    if (
        stripped
        and not stripped.lower().startswith("[observes")
        and not has_dialogue
        and word_count > _audit_cfg()["companion_bloat_words"]
    ):
        violations.append(
            Violation(
                "companion_bloat",
                f"{word_count} words of self-narration with no spoken line",
                suggestion=(
                    "replace with one short spoken line in their voice; drop the "
                    "self-description. e.g. turn '(I lean in, my voice dropping to "
                    "a hum)' into '\"Easy now. We've carried worse than this.\"'"
                ),
            )
        )

    return violations


_NAME_TOKEN_RE = re.compile(r"\b([A-Z][a-z]{2,})\b")
_EM_DASH = "—"


def _cliche_names() -> set[str]:
    return {t.lower() for t in _config_terms("cliche_names.txt")}


# Hold a reference to the cached list so its identity cannot be reused after a reload.
_word_re_cache: dict[str, tuple[list[str], re.Pattern]] = {}


def _word_list_re(filename: str) -> re.Pattern | None:
    terms = _config_terms(filename)
    if not terms:
        return None
    cached = _word_re_cache.get(filename)
    if cached and cached[0] is terms:
        return cached[1]
    pattern = re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.I)
    _word_re_cache[filename] = (terms, pattern)
    return pattern


def _cliche_diction_re() -> re.Pattern | None:
    return _word_list_re("cliche_diction.txt")


_REVERSAL_RES = (
    re.compile(r"\bnot (?:just|only|merely)\b[^.?!\n]{0,50}?\bbut\b", re.I),
    re.compile(r"\b(?:it'?s not|it is not|isn'?t)\b[^.?!\n]{2,50}?,\s*it'?s\b", re.I),
)
_COPULA_RE = re.compile(r"\b(serves as|stands as a testament|boasts)\b", re.I)
_RHETORICAL_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:but what\b|so why\b|what does (?:this|that) mean|why does (?:this|that) matter)",
    re.I,
)
_CALIBRATION_RE = re.compile(r"\b(it'?s worth noting|interestingly|notably)\b", re.I)


def audit_style(text: str) -> list[Violation]:
    """Flag cliche names, AI diction, structural tells, em-dash overuse, and register breaks."""
    violations: list[Violation] = []
    ac = _audit_cfg()

    cliche_names = _cliche_names()
    for match in _NAME_TOKEN_RE.finditer(text):
        if match.group(1).lower() in cliche_names:
            violations.append(
                Violation(
                    "cliche_name",
                    f"AI-default name '{match.group(1)}'",
                    suggestion=(
                        "rename this NPC using a name from the campaign name bank "
                        "listed in your prompt (matched to their ancestry)"
                    ),
                )
            )
            break

    diction_re = _cliche_diction_re()
    m = diction_re.search(text) if diction_re else None
    if m:
        violations.append(
            Violation(
                "cliche_diction",
                f"AI-cliché wording: {_snippet(m)}",
                suggestion=(
                    "drop the formulaic 'a ___ of' template; use one concrete, "
                    "grounded image in the campaign's gothic register instead"
                ),
            )
        )

    tier2_re = _word_list_re("cliche_tier2.txt")
    if tier2_re:
        hits = sorted({m.group(1).lower() for m in tier2_re.finditer(text)})
        if len(hits) >= ac["cluster_min"]:
            violations.append(
                Violation(
                    "cliche_cluster",
                    f"AI-register word cluster: {', '.join(hits)}",
                    suggestion="these stack into AI voice; replace the weakest with plain words or a concrete detail",
                )
            )

    tier3_re = _word_list_re("cliche_tier3.txt")
    if tier3_re:
        count = len(tier3_re.findall(text))
        if count >= ac["density_min"]:
            violations.append(
                Violation(
                    "cliche_density",
                    f"{count} vague-intensifier words in one beat",
                    suggestion="replace some with specifics — a number, a name, or a concrete image",
                )
            )

    for reversal_re in _REVERSAL_RES:
        m = reversal_re.search(text)
        if m:
            violations.append(
                Violation(
                    "reversal_cliche",
                    f"'not X, but Y' construction: {_snippet(m)}",
                    suggestion="state it directly as one positive claim",
                )
            )
            break

    m = _COPULA_RE.search(text)
    if m:
        violations.append(
            Violation(
                "copula_avoidance",
                f"press-release phrasing: {_snippet(m)}",
                suggestion="use 'is'/'has' or a concrete verb",
            )
        )

    m = _RHETORICAL_RE.search(text)
    if m:
        violations.append(
            Violation(
                "rhetorical_opener",
                f"rhetorical-question filler: {_snippet(m)}",
                suggestion="cut the question; state the point or its consequence",
            )
        )

    m = _CALIBRATION_RE.search(text)
    if m:
        violations.append(
            Violation(
                "calibration_filler",
                f"telling the reader how to feel: {_snippet(m)}",
                suggestion="cut it; let the fact land on its own",
            )
        )

    em = text.count(_EM_DASH)
    if em >= ac["em_dash_max"]:
        violations.append(
            Violation(
                "em_dash_overuse",
                f"{em} em-dashes in one beat",
                suggestion="use commas, colons, or full stops instead of em-dashes",
            )
        )

    register_re = _word_list_re("register_breaks.txt")
    if register_re:
        m = register_re.search(text)
        if m:
            violations.append(
                Violation(
                    "register_break",
                    f"too-casual/modern phrasing breaks the period tone: '{m.group(1)}'",
                    suggestion=(
                        "reword in the campaign's register; this reads as out-of-"
                        "character or anachronistic for the setting"
                    ),
                )
            )

    return violations


def duplicate_companion_line(text: str, prior_lines: list[str]) -> Violation | None:
    """Flag a companion line whose similarity to a prior line meets audit.duplicate_similarity."""
    from difflib import SequenceMatcher

    def _norm(s: str) -> str:
        s = re.sub(r"\[[^\]]*\]", " ", s)
        return " ".join(s.lower().split())

    threshold = _audit_cfg()["duplicate_similarity"]
    mine = _norm(text)
    if not mine:
        return None
    for prior in prior_lines:
        other = _norm(prior)
        if other and SequenceMatcher(None, mine, other).ratio() >= threshold:
            return Violation(
                "duplicate_companion_line",
                f"echoes another companion's line: {prior[:60]!r}",
                suggestion=(
                    "say something different, in this character's OWN voice and "
                    "manner — react to the same moment from their angle, or stay "
                    "silent with [observes]"
                ),
            )
    return None


def audit(
    label: str,
    text: str,
    *,
    protagonist_name: str = "Player",
    companions: tuple[str, ...] = (),
    character_name: str = "",
) -> list[Violation]:
    if label == "GM":
        base = audit_gm(text, protagonist_name=protagonist_name, companions=companions)
    else:
        base = audit_companion(
            text, protagonist_name=protagonist_name, character_name=character_name
        )
    return base + audit_style(text)
