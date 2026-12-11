"""Paths, JSONL helpers, users and corpus access shared by the RAGSys scripts.

Kept free of API clients so the artifact builders run offline.
"""
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB_DIR = HERE.parent / "database"
if str(DB_DIR) not in sys.path:
    sys.path.insert(0, str(DB_DIR))

from paths import CHUNKS_PATH, DATA_DIR as PROJECT_DATA_DIR, EVAL_QUESTIONS_PATH, MANIFEST_PATH  # noqa: E402

COMPANY = "MyCompany"
DATA_DIR = HERE / "data"                       # RAG-system outputs (artifacts, run logs)
ARTIFACT_DIR = DATA_DIR / "generated_eval_artifacts"
RUNS_DIR = DATA_DIR / "runs"
CORPUS_PATH = CHUNKS_PATH                      # data/chunks.jsonl, written by ingest

# Users and the access groups they belong to. Read from eval_questions.json
# ("users"), with this as the fallback. A chunk is visible to a user when its
# `allowed` list shares a group with the user's groups.
DEFAULT_USER_GROUPS = {
    "customer": ["anyone"],
    "support_agent": ["anyone", "group:support", "group:staff"],
}


def load_user_groups(path=EVAL_QUESTIONS_PATH):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f).get("users") or DEFAULT_USER_GROUPS
    except FileNotFoundError:
        return DEFAULT_USER_GROUPS


USER_GROUPS = load_user_groups()


def today():
    return date.today().isoformat()


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def stable_id(prefix, text):
    return f"{prefix}_{hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]}"


def load_corpus(path=CORPUS_PATH):
    """chunk_id -> chunk (text, title, section, source file, version, validity,
    access groups) from the chunk store the ingest scripts write."""
    corpus = {}
    for record in read_jsonl(path):
        meta = record["metadata"]
        corpus[record["id"]] = {
            "chunk_id": record["id"],
            "text": record["text"],
            "title": meta.get("title"),
            "section": meta.get("section") or "",
            "source": Path(meta.get("source") or "").name,
            "url": meta.get("url"),
            "category": meta.get("category"),
            "chunk_index": meta.get("chunk_index"),
            "doc_id": meta.get("doc_id"),
            "version": meta.get("version"),
            "version_id": meta.get("version_id"),
            "effective_from": meta.get("effective_from"),
            "effective_until": meta.get("effective_until"),
            "is_current": meta.get("is_current"),
            "allowed": list(meta.get("allowed") or []),
        }
    return corpus


class UnresolvedReference(KeyError):
    pass


def _heading_levels(section):
    """'A > B.' -> ['a', 'b']: lowercased levels without trailing '.' or ':'."""
    return [" ".join(level.lower().split()).rstrip(".:") for level in section.split(">") if level.strip()]


def section_matches(chunk_section, ref_section):
    """True when the reference names the chunk's last heading level(s) exactly.

    "Fees" matches "Return and Refund Policy > 2. Fees" only if written "2. Fees";
    "Limitations" does not match "Its Limitations"."""
    chunk_levels, ref_levels = _heading_levels(chunk_section), _heading_levels(ref_section)
    return bool(ref_levels) and chunk_levels[-len(ref_levels):] == ref_levels


def resolve_ref(ref, corpus):
    """Chunk ids matching an evidence reference, in document order.

    A reference names a document version (and optionally narrows it) instead
    of a chunk id, because chunk ids change when the chunking does:
        {"version_id": "returns-refunds@3.0", "contains": "30 days"}
        {"source": "warranty_v2.0_2025-08-01.pdf", "section": "...", "contains": "..."}
    `contains` keeps only chunks whose text includes it (case-insensitive)."""
    contains = (ref.get("contains") or "").lower()
    matches = [
        c for c in corpus.values()
        if (not ref.get("version_id") or c["version_id"] == ref["version_id"])
        and (not ref.get("source") or c["source"] == ref["source"])
        and (not ref.get("section") or section_matches(c["section"], ref["section"]))
        and (not contains or contains in c["text"].lower())
    ]
    if not matches:
        raise UnresolvedReference(f"no chunk matches {ref}")
    return [c["chunk_id"] for c in sorted(matches, key=lambda c: (c["source"], c["chunk_index"]))]


def resolve_refs(refs, corpus):
    ids = []
    for ref in refs or []:
        for chunk_id in resolve_ref(ref, corpus):
            if chunk_id not in ids:
                ids.append(chunk_id)
    return ids


def anchor(ref, corpus):
    """The first chunk a reference resolves to, with its display fields."""
    chunk = corpus[resolve_ref(ref, corpus)[0]]
    return {k: chunk[k] for k in ("chunk_id", "title", "section", "source", "version_id")}
