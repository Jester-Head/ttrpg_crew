"""Anonymize session transcripts into a self-contained blind evaluation packet."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import random
import re
import string
import sys
from typing import Sequence

_DEFAULT_RUBRIC_PATH = Path(__file__).resolve().parents[1] / "docs" / "evaluation_rubric.md"
_META_LINE_RE = re.compile(
    r"^\s*-\s*(?P<key>model|tier|manager_model|editor_model|vintage_model|vintage_scope|runner)\s*:\s*(?P<val>.+?)\s*$",
    re.I,
)
_COMBO_TITLE_RE = re.compile(
    r"^#\s+Combo Playtest:\s*`(?P<model>[^`]+)`\s*\+\s*`(?P<vintage>[^`]+)`(?:\s*\(scope=(?P<scope>[^)]+)\))?",
    re.I,
)
_SESSION_TITLE_RE = re.compile(r"^#\s+Session\b.*$", re.I)
_BEAT_HEADING_TIME_RE = re.compile(r"^(##\s+Beat\s+.+?)\s*\(\d+(?:\.\d+)?s\)\s*$")
_DIAG_LINE_RE = re.compile(
    r"^(?:\s*-\s*(?:Tags:|Vintage applied:|`\[(?:audit|lorebook|timing|vintage|direct|budget)\])|\*\*Total wall time:\*\*)",
    re.I,
)


@dataclass(frozen=True)
class CandidateRecord:
    candidate: str
    source_file: str
    model: str
    vintage_model: str
    vintage_scope: str
    tier: str


def _candidate_label(index: int) -> str:
    letters = string.ascii_uppercase
    if index < len(letters):
        return f"Candidate {letters[index]}"
    first = letters[(index // len(letters)) - 1]
    second = letters[index % len(letters)]
    return f"Candidate {first}{second}"


def _expand_context_paths(entries: Sequence[Path]) -> list[Path]:
    resolved: list[Path] = []
    for entry in entries:
        p = Path(entry)
        if p.is_dir():
            files = sorted(
                f for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in (".md", ".yaml", ".yml", ".txt")
            )
            resolved.extend(files)
        elif p.is_file():
            resolved.append(p)
        else:
            raise FileNotFoundError(f"Context path not found: {p}")
    return resolved


def anonymize_transcript(raw_text: str) -> tuple[str, dict[str, str]]:
    """Strip model/tier/timestamp metadata and telemetry lines from one transcript."""
    meta: dict[str, str] = {
        "model": "",
        "vintage_model": "",
        "vintage_scope": "",
        "tier": "",
    }
    secret_tokens: list[str] = []
    out_lines: list[str] = []

    for line in raw_text.splitlines():
        if m := _COMBO_TITLE_RE.match(line):
            meta["model"] = m.group("model").strip()
            vintage = m.group("vintage").strip()
            meta["vintage_model"] = "" if vintage.lower() == "none" else vintage
            meta["vintage_scope"] = (m.group("scope") or "").strip()
            secret_tokens.extend(t for t in (meta["model"], meta["vintage_model"]) if t)
            continue

        if _SESSION_TITLE_RE.match(line):
            continue

        if m := _META_LINE_RE.match(line):
            key = m.group("key").lower()
            val = m.group("val").strip().strip("`")
            if key in meta:
                meta[key] = val
            if key.endswith("model") and val and val.lower() != "none":
                secret_tokens.append(val)
            continue

        if _DIAG_LINE_RE.match(line):
            continue

        line = _BEAT_HEADING_TIME_RE.sub(r"\1", line)
        out_lines.append(line)

    cleaned = "\n".join(out_lines)
    for token in sorted({t for t in secret_tokens if len(t) >= 3}, key=len, reverse=True):
        cleaned = re.sub(re.escape(token), "[REDACTED_MODEL]", cleaned, flags=re.I)

    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned, meta


def _load_rubric_text(rubric_path: Path | None) -> str:
    if rubric_path is None or not rubric_path.is_file():
        return ""
    text = rubric_path.read_text(encoding="utf-8").strip()
    # Strip the standalone template section because each candidate gets its own score sheet.
    cut = re.split(r"(?m)^##\s+5\.\s+Evaluation Sheet Template\b", text, maxsplit=1)[0]
    return cut.strip()


def _scoring_sheet(label: str) -> str:
    return (
        f"### {label} — Score Sheet\n\n"
        "**Hard Gates:** PASS / FAIL  \n"
        "- Failed gates (if any): \n\n"
        "| Dimension | Score (0–3) | Exact Quote / Evidence |\n"
        "| --- | --- | --- |\n"
        "| D1. Premise & Continuity | /3 | |\n"
        "| D2. Setting & Lorebook Fidelity | /3 | |\n"
        "| D3. Agency & Role Discipline | /3 | |\n"
        "| D4. Sentence Craft & Coherence | /3 | |\n"
        "| D5. Register & Companion Voice | /3 | |\n"
        "| D6. Stylist Fidelity *(if dual)* | /3 | |\n"
        "| **Text Total** | **/15** *(or **/18**)* | |\n\n"
        "**Specific Defects Found (verbatim quotes):**\n"
        "- Beat 1: \n"
        "- Beat 2: \n"
        "- Beat 3: \n"
    )


def build_blind_eval(
    transcript_paths: Sequence[Path],
    *,
    out_dir: Path,
    context_paths: Sequence[Path] = (),
    rubric_path: Path | None = _DEFAULT_RUBRIC_PATH,
    seed: int | None = None,
    shuffle: bool = True,
) -> tuple[Path, Path, list[CandidateRecord]]:
    """Write a standalone blind_packet.md and separate answer_key.json."""
    paths = [Path(p) for p in transcript_paths]
    if not paths:
        raise ValueError("Provide at least one transcript file.")

    order = list(paths)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(order)

    out_dir.mkdir(parents=True, exist_ok=True)
    packet_sections: list[str] = [
        "# Blind Evaluation Packet",
        "",
        "Evaluate each candidate below strictly against the embedded rubric and ground-truth "
        "reference. Cite exact beat numbers and verbatim quotes for every deduction. Do not "
        "guess model identities.",
        "",
    ]

    rubric_text = _load_rubric_text(rubric_path)
    if rubric_text:
        packet_sections.append(f"---\n\n{rubric_text}\n")

    resolved_context = _expand_context_paths(context_paths)
    if resolved_context:
        ctx_blocks = ["---\n\n# Ground-Truth Reference (Premise, Cast, Lorebook)\n"]
        for ref_path in resolved_context:
            content = ref_path.read_text(encoding="utf-8").strip()
            if not content:
                continue
            fence = "yaml" if ref_path.suffix.lower() in (".yaml", ".yml") else "markdown"
            ctx_blocks.append(f"## {ref_path.name}\n\n```{fence}\n{content}\n```\n")
        packet_sections.append("\n".join(ctx_blocks))

    records: list[CandidateRecord] = []
    for idx, path in enumerate(order):
        label = _candidate_label(idx)
        raw = path.read_text(encoding="utf-8")
        body, meta = anonymize_transcript(raw)
        records.append(
            CandidateRecord(
                candidate=label,
                source_file=str(path),
                model=meta["model"],
                vintage_model=meta["vintage_model"],
                vintage_scope=meta["vintage_scope"],
                tier=meta["tier"],
            )
        )
        packet_sections.append(f"---\n\n# {label}\n\n{body}\n\n{_scoring_sheet(label)}")

    packet_path = out_dir / "blind_packet.md"
    key_path = out_dir / "answer_key.json"
    packet_path.write_text("\n".join(packet_sections).rstrip() + "\n", encoding="utf-8")
    key_path.write_text(
        json.dumps([asdict(r) for r in records], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return packet_path, key_path, records


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a standalone blind evaluation packet with no model names or repo paths."
    )
    parser.add_argument(
        "transcripts",
        nargs="+",
        help="Paths to session_*.md or playtest report markdown files.",
    )
    parser.add_argument(
        "-c",
        "--context",
        action="append",
        default=[],
        help="File or directory of ground-truth premise/cast/lorebook files to embed (repeatable).",
    )
    parser.add_argument(
        "--rubric",
        default="",
        help="Path to rubric markdown to embed (default: docs/evaluation_rubric.md).",
    )
    parser.add_argument(
        "--no-rubric",
        action="store_true",
        help="Omit the embedded rubric from blind_packet.md.",
    )
    parser.add_argument(
        "-o",
        "--out-dir",
        default="",
        help="Output directory (default: logs/blind_eval_<timestamp>).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible candidate shuffling.",
    )
    parser.add_argument(
        "--no-shuffle",
        action="store_true",
        help="Keep input order instead of shuffling candidates.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    paths: list[Path] = []
    for raw in args.transcripts:
        p = Path(raw)
        if not p.is_file():
            print(f"[blind_eval] file not found: {p}", file=sys.stderr)
            return 2
        paths.append(p)

    rubric_path: Path | None
    if args.no_rubric:
        rubric_path = None
    elif args.rubric:
        rubric_path = Path(args.rubric)
        if not rubric_path.is_file():
            print(f"[blind_eval] rubric not found: {rubric_path}", file=sys.stderr)
            return 2
    else:
        rubric_path = _DEFAULT_RUBRIC_PATH

    context_paths = [Path(c) for c in args.context]
    for cp in context_paths:
        if not cp.exists():
            print(f"[blind_eval] context path not found: {cp}", file=sys.stderr)
            return 2

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("logs") / f"blind_eval_{stamp}"
    packet_path, key_path, records = build_blind_eval(
        paths,
        out_dir=out_dir,
        context_paths=context_paths,
        rubric_path=rubric_path,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )
    print(f"[blind_eval] wrote {len(records)} candidates -> {packet_path}")
    print(f"[blind_eval] answer key (keep separate until scored) -> {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
