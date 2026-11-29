"""Hybrid knowledge access for the TTRPG.

Two halves, by design (see the project's "hybrid" knowledge decision):

1. Direct injection — small, high-value files are read straight into prompt
   variables every beat: the campaign premise and the latest session recap.

2. Retrieval (RAG) — the large reference corpora (lore + SRD rules) are indexed
   into a persistent chromadb collection, embedded by the LOCAL LM Studio
   embedding model. The GM reaches them through a search tool, so each beat only
   pays a cheap query. The index rebuilds itself only when the sources (or the
   embedding model) change.

Everything here is local: embeddings go to the LM Studio OpenAI-compatible
endpoint, nothing leaves the machine.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from pathlib import Path
from typing import Any

from ttrpg_crew.config_loader import config_section, load_yaml_config

_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
# Optional override for tests (monkeypatch.setattr(knowledge, "_KNOWLEDGE_DIR", ...)).
_KNOWLEDGE_DIR: Path | None = None


def data_root() -> Path:
    """Resolve the folder that holds ``knowledge/`` (reads TTRPG_CREW_ROOT live)."""
    override = os.getenv("TTRPG_CREW_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "knowledge").is_dir():
            return parent
    return here.parents[3]


def _knowledge_dir() -> Path:
    return _KNOWLEDGE_DIR if _KNOWLEDGE_DIR is not None else data_root() / "knowledge"


def _store_dir() -> Path:
    return data_root() / ".knowledge_store"


def _name_bank_dir() -> Path:
    return _knowledge_dir() / "name_banks"


def require_data_root() -> None:
    """Raise a clear error if the knowledge or config directories are missing."""
    root = data_root()
    knowledge_dir = _knowledge_dir()
    missing = [
        name
        for name, path in (
            ("knowledge/", knowledge_dir),
            ("knowledge/campaign/", knowledge_dir / "campaign"),
            ("config/", _CONFIG_DIR),
        )
        if not path.is_dir()
    ]
    if missing:
        raise RuntimeError(
            f"TTRPG data not found under {root} (missing: {', '.join(missing)}). "
            "The campaign, lore, and SRD files live at the project root. Either run "
            "from a cloned source checkout after `pip install -e .`, or set "
            "TTRPG_CREW_ROOT to the folder that contains `knowledge/`."
        )

# The `retrieval:` section of models.yaml. Frozen at import on purpose: the
# collection/chunking must stay consistent with the on-disk index for a run.
_rc = config_section("retrieval")

# Retrieval knobs — sourced from config/models.yaml (see `retrieval:`), so the
# corpora and chunk sizes are curated in config, not hardcoded here. Name banks
# (generation) and sessions (direct-injected) are intentionally not listed.
_COLLECTION = _rc.get("collection", "ttrpg_knowledge")
_RAG_GLOBS = tuple(_rc.get("sources") or ("lore/*.md", "rules/srd/*.md"))
_CHUNK_CHARS = int(_rc.get("chunk_chars", 1000))
_CHUNK_OVERLAP = int(_rc.get("chunk_overlap", 150))


# --------------------------------------------------------------------------- #
# Direct injection (no embeddings)
# --------------------------------------------------------------------------- #
def load_premise() -> str:
    """Return the campaign premise text from the campaign frame, or ''.

    The premise lives inside the campaign frame (frame.yaml `premise:`), not a
    separate file — mirroring the old version, where the campaign details
    carried the premise.
    """
    return str(load_campaign_frame().get("premise") or "").strip()


def load_latest_session_recap() -> str:
    """Return the most recent session summary, or '' if there are none."""
    session_dir = _knowledge_dir() / "sessions"
    if not session_dir.is_dir():
        return ""
    files = sorted(session_dir.glob("*.md"))
    if not files:
        return ""
    return files[-1].read_text(encoding="utf-8").strip()


_GENDER_LABELS = {
    "male": "he/him",
    "female": "she/her",
    "neutral": "they/them",
    "unsorted": "",
}


def load_name_banks() -> dict[str, dict[str, list[str]]]:
    """Curated NPC names keyed by ancestry, then by gender group."""
    banks: dict[str, dict[str, list[str]]] = {}
    bank_dir = _name_bank_dir()
    if not bank_dir.is_dir():
        return banks
    for path in sorted(bank_dir.glob("*_names.yaml")):
        data = load_yaml_config(path)
        # Keep only known gender groups, in canonical order, with list values.
        groups = {
            g: [str(n) for n in data[g]]
            for g in _GENDER_LABELS
            if isinstance(data.get(g), list) and data[g]
        }
        if groups:
            banks[path.stem.replace("_names", "")] = groups
    return banks


def _sampling_count(key: str, default: int) -> int:
    """Per-beat injection count from models.yaml `sampling:`, with a default."""
    try:
        return int(config_section("sampling").get(key, default))
    except (TypeError, ValueError):
        return default


def sample_name_pool(per_ancestry: int | None = None) -> str:
    """A fresh per-beat sample of curated NPC names, grouped by ancestry+gender.

    Injected into the GM prompt so new NPCs are named from the campaign's own
    banks instead of generic AI defaults (Elara, Kael, …), and so the name suits
    the NPC's pronouns. Re-sampled each beat for variety; names already in the
    transcript persist on their own.

    `per_ancestry` names are sampled from EACH gender group present, so a fully
    gendered ancestry (e.g. human) shows he/him + she/her + they/them options
    while an unclassified one stays a single flat list. Format per ancestry:
        Human [he/him: A, B; she/her: C, D; they/them: E, F]
        Clank [Zizi, Zenn]
    """
    if per_ancestry is None:
        per_ancestry = _sampling_count("names_per_ancestry", 2)
    banks = load_name_banks()
    entries = []
    for ancestry, groups in banks.items():
        # Bare list when the only group is the unclassified bucket; otherwise
        # tag each group with its pronoun hint so the GM can match the NPC.
        only_unsorted = set(groups) == {"unsorted"}
        parts = []
        for group, names in groups.items():
            picks = random.sample(names, min(per_ancestry, len(names)))
            label = _GENDER_LABELS[group]
            if only_unsorted or not label:
                parts.append(", ".join(picks))
            else:
                parts.append(f"{label}: {', '.join(picks)}")
        entries.append(f"{ancestry.capitalize()} [{'; '.join(parts)}]")
    return " ".join(entries)


def _palette_leaves(node: Any, label: str):
    """Yield (category_label, groups) for each leaf category of the palette.

    Categories nest arbitrarily (e.g. sensory -> sound/smell/...); the leaf
    key is the label injected with the cue so the model knows where a word
    belongs. A leaf's value is a list whose items are synonym groups (lists)
    or single phrases (strings).
    """
    if isinstance(node, dict):
        for key, child in node.items():
            yield from _palette_leaves(child, str(key))
    elif isinstance(node, list):
        groups: list[list[str]] = []
        for group in node:
            if isinstance(group, list):
                options = [str(x).strip() for x in group if str(x).strip()]
                if options:
                    groups.append(options)
            elif isinstance(group, str) and group.strip():
                groups.append([group.strip()])
        if groups and label:
            yield label, groups


def sample_style_cues(per_category: int | None = None) -> str:
    """A fresh per-beat sample of register cues (config/style_palette.yaml).

    The palette is categorized groups of interchangeable words/short phrases
    (synonyms), NOT rare words with definitions. Each beat we sample a few
    groups per leaf category and render them WITH their category label
    ("sound: tolling / creak; smell: tar / river rot") so the model can't
    apply a word in the wrong lane (the "dirge-like scent" failure).
    Returns '' when the palette is empty, so the GM just writes plainly.
    """
    if per_category is None:
        per_category = _sampling_count("style_cues_per_category", 2)
    data = load_yaml_config(_CONFIG_DIR / "style_palette.yaml")
    if not data:
        return ""

    cues: list[str] = []
    for label, groups in _palette_leaves(data, ""):
        for options in random.sample(groups, min(per_category, len(groups))):
            cues.append(f"{label}: " + " / ".join(options))
    return "; ".join(cues)


def load_campaign_frame() -> dict[str, Any]:
    """Load the campaign frame (knowledge/campaign/frame.yaml), or {} if absent."""
    import yaml

    path = _knowledge_dir() / "campaign" / "frame.yaml"
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_campaign_cast() -> list[dict[str, Any]]:
    """Load the recurring NPC cast (knowledge/campaign/cast.yaml)."""
    import yaml

    path = _knowledge_dir() / "campaign" / "cast.yaml"
    if not path.is_file():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cast = data.get("cast") if isinstance(data, dict) else None
    return [m for m in cast if isinstance(m, dict)] if isinstance(cast, list) else []


def format_cast(cast: list[dict[str, Any]]) -> str:
    """Compact one-line-per-NPC brief for the GM prompt (keeps them consistent)."""
    def _flat(value: Any) -> str:
        return " ".join(str(value).split())

    lines = []
    for m in cast:
        name = _flat(m.get("name", "")).strip()
        if not name:
            continue
        faction = _flat(m.get("faction", "")).strip()
        role = _flat(m.get("role", "")).strip()
        goal = _flat(m.get("goal", "")).strip()
        voice = _flat(m.get("voice", "")).strip()
        head = f"{name} ({faction})" if faction else name
        if role:
            head += f" [{role}]"
        tail = []
        if goal:
            tail.append(f"wants {goal}")
        if voice:
            tail.append(f"voice: {voice}")
        line = f"- {head}"
        if tail:
            line += ": " + "; ".join(tail)
        lines.append(line)
    return "\n".join(lines)


def load_player_character() -> dict[str, Any]:
    """Load the protagonist definition (config/player_character.yaml)."""
    import yaml

    path = _CONFIG_DIR / "player_character.yaml"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def format_protagonist(pc: dict[str, Any]) -> str:
    """Render the protagonist as a compact one-paragraph brief for prompts."""
    if not pc:
        return "An unnamed newcomer to Gloamvere City."
    name = str(pc.get("name", "")).strip() or "The protagonist"
    tags = [str(pc.get(f, "")).strip() for f in ("pronouns", "ancestry")]
    tags = [t for t in tags if t]
    head = f"{name} ({', '.join(tags)})" if tags else name
    parts = [head]
    for field in ("concept", "stake", "ties"):
        value = str(pc.get(field, "")).strip()
        if value:
            parts.append(f"{field.capitalize()}: {value}")
    return " ".join(parts)


# --------------------------------------------------------------------------- #
# Retrieval (RAG) over lore + rules
# --------------------------------------------------------------------------- #
def _embed_model_name() -> str:
    return os.getenv("LOCAL_EMBED_MODEL", "text-embedding-nomic-embed-text-v1.5")


def _embedding_fn():
    """chromadb embedding function pointed at the LOCAL LM Studio embed model."""
    from chromadb.utils.embedding_functions.openai_embedding_function import (
        OpenAIEmbeddingFunction,
    )

    base_url = os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:1234/v1")
    api_key = os.getenv("LOCAL_LLM_API_KEY", "lm-studio")

    return OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=_embed_model_name(),
        api_base=base_url,
    )


def _client():
    """The persistent chromadb client over the on-disk store."""
    import chromadb
    from chromadb.config import Settings

    store_dir = _store_dir()
    store_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(
        path=str(store_dir),
        settings=Settings(anonymized_telemetry=False),
    )


def _collection():
    """Get-or-create the persistent knowledge collection."""
    return _client().get_or_create_collection(
        _COLLECTION, embedding_function=_embedding_fn()
    )


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading-trail, body) sections.

    The trail is the chain of enclosing headings (e.g. "Old Blood Council ▸
    Patriarch Thorne Blackwater"), so each chunk knows where it lives and never
    fuses content from unrelated sections.
    """
    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    trail = ""
    body: list[str] = []

    for line in text.split("\n"):
        match = _HEADING_RE.match(line)
        if not match:
            body.append(line)
            continue
        joined = "\n".join(body).strip()
        if joined:
            sections.append((trail, joined))
        body = []
        level = len(match.group(1))
        title = match.group(2).strip()
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        trail = " > ".join(t for _, t in stack)

    joined = "\n".join(body).strip()
    if joined:
        sections.append((trail, joined))
    return sections


def _overlap_tail(text: str, overlap: int) -> str:
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text
    tail = text[-overlap:]
    if not text[-overlap - 1].isspace():
        space = tail.find(" ")
        if 0 <= space < len(tail) - 1:
            tail = tail[space + 1 :]
    return tail.lstrip()


def _split_oversized_line(line: str, limit: int, overlap: int) -> list[str]:
    tokens: list[str] = []
    for word in line.split():
        if len(word) <= limit:
            tokens.append(word)
        else:
            for i in range(0, len(word), limit):
                tokens.append(word[i : i + limit])
    return _pack_units(tokens, " ", limit, overlap)


def _pack_units(units: list[str], sep: str, limit: int, overlap: int) -> list[str]:
    eff_overlap = min(max(0, overlap), max(0, limit // 2))
    pieces: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        if len(current) + len(sep) + len(unit) <= limit:
            current = f"{current}{sep}{unit}"
            continue
        pieces.append(current)
        max_tail = min(eff_overlap, limit - len(sep) - len(unit))
        tail = _overlap_tail(current, max_tail) if max_tail > 0 else ""
        current = f"{tail}{sep}{unit}" if tail else unit
    if current:
        pieces.append(current)
    return pieces


def _split_long(body: str) -> list[str]:
    """Pack paragraphs into chunks bounded by _CHUNK_CHARS.

    Paragraphs larger than the budget (e.g. tables or glossaries without blank
    lines) fall back to line and word splitting so chunks stay within the
    embedding model's context window.
    """
    limit = max(1, _CHUNK_CHARS)
    overlap = max(0, _CHUNK_OVERLAP)
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    if not paragraphs:
        return [body] if len(body) <= limit else _split_oversized_line(body, limit, overlap)

    pieces: list[str] = []
    para_run: list[str] = []

    def _flush_paras() -> None:
        if para_run:
            pieces.extend(_pack_units(para_run, "\n\n", limit, overlap))
            para_run.clear()

    for para in paragraphs:
        if len(para) <= limit:
            para_run.append(para)
            continue
        _flush_paras()
        line_run: list[str] = []
        for raw_line in para.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if len(line) <= limit:
                line_run.append(line)
            else:
                if line_run:
                    pieces.extend(_pack_units(line_run, "\n", limit, overlap))
                    line_run.clear()
                pieces.extend(_split_oversized_line(line, limit, overlap))
        if line_run:
            pieces.extend(_pack_units(line_run, "\n", limit, overlap))

    _flush_paras()
    return pieces or [body]


def _iter_doc_chunks(rel: str, text: str):
    """Yield (id, doc_text) heading-aware chunks for one source file."""
    for trail, body in _split_sections(text):
        label = f"{rel} > {trail}" if trail else rel
        for piece in _split_long(body):
            doc = f"[{label}]\n{piece}"
            yield hashlib.sha256(f"{label}::{piece}".encode()).hexdigest(), doc


def _iter_source_files():
    knowledge_dir = _knowledge_dir()
    for pattern in _RAG_GLOBS:
        yield from sorted(knowledge_dir.glob(pattern))


def _corpus_chunks() -> tuple[list[str], list[str]]:
    """(ids, docs) for every unique chunk of the current source files."""
    knowledge_dir = _knowledge_dir()
    ids: list[str] = []
    docs: list[str] = []
    seen: set[str] = set()
    for path in _iter_source_files():
        rel = path.relative_to(knowledge_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        for chunk_id, doc in _iter_doc_chunks(rel, text):
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            ids.append(chunk_id)
            docs.append(doc)
    return ids, docs


def _corpus_fingerprint(ids: list[str]) -> str:
    """Identity of what the index should hold: the chunk ids (content hashes,
    so they change with any edit, rename, or chunking knob) plus the embedding
    model, whose vectors are not interchangeable with another model's."""
    digest = hashlib.sha256(_embed_model_name().encode())
    for chunk_id in ids:
        digest.update(chunk_id.encode())
    return digest.hexdigest()


def ensure_indexed(*, verbose: bool = True) -> int:
    """Make the collection match the current lore + rules. Returns chunk count.

    Safe to call every run: when the stored fingerprint and chunk count match
    the sources, this is a no-op (no re-embedding). Otherwise (sources edited,
    files swapped, embedding model changed, or an earlier run died mid-index)
    the collection is rebuilt. Embedding errors propagate to the caller, which
    may choose to disable retrieval and continue.
    """
    ids, docs = _corpus_chunks()
    fingerprint = _corpus_fingerprint(ids)

    client = _client()
    collection = client.get_or_create_collection(
        _COLLECTION, embedding_function=_embedding_fn()
    )
    existing = collection.count()
    stored = (collection.metadata or {}).get("corpus_fingerprint")
    if existing and stored == fingerprint and existing == len(set(ids)):
        if verbose:
            print(f"[knowledge] collection ready ({existing} chunks, cached)")
        return existing

    # Stale or partial: start from an empty collection stamped with the new
    # fingerprint. A run that dies mid-add leaves a short count, caught above.
    client.delete_collection(_COLLECTION)
    collection = client.create_collection(
        _COLLECTION,
        embedding_function=_embedding_fn(),
        metadata={"corpus_fingerprint": fingerprint},
    )

    if not docs:
        if verbose:
            print("[knowledge] no source files found to index")
        return 0

    if verbose:
        reason = "sources changed, re-indexing" if existing else "indexing"
        print(f"[knowledge] {reason} {len(docs)} chunks (embedding locally)...")
    # Batch to keep request sizes sane for the local embedding server.
    for start in range(0, len(docs), 64):
        collection.add(
            ids=ids[start : start + 64],
            documents=docs[start : start + 64],
        )
    if verbose:
        print(f"[knowledge] indexed {len(docs)} chunks")
    return len(docs)


def search_knowledge(query: str, k: int | None = None) -> str:
    """Return the top-k lore/rules chunks for a query, formatted for a prompt."""
    if k is None:
        try:
            k = int(config_section("retrieval").get("top_k", 5))
        except (TypeError, ValueError):
            k = 5
    collection = _collection()
    count = collection.count()
    if count == 0 or k <= 0:
        return "No world knowledge has been indexed."

    result = collection.query(query_texts=[query], n_results=min(k, count))
    docs = (result.get("documents") or [[]])[0]
    if not docs:
        return "No relevant world knowledge found."
    return "\n\n---\n\n".join(docs)
