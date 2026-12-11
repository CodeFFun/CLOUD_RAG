"""Shared result type, filter helpers and rank fusion for the search modules.

Every search function in vector_similar_search, bm_search and hybrid_search
returns list[SearchResult], best first, whichever database it runs on.

filters is an optional {field: condition} dict on chunk metadata; all must match.
A condition is
    a value                  equality:       {"category": "policy"}
    a list                   any of:         {"allowed": ["anyone", "group:support"]}
                             (on a list field such as `allowed`, matches when the
                             chunk's list shares any value with this one)
    a dict of gt/gte/lt/lte  range:          {"valid_from": {"lte": 20261211}}
Lists and ranges are supported on Qdrant and Pinecone; pgvector supports
equality only.
"""
from dataclasses import dataclass, field

from qdrant_client import models

# Metadata columns of the pgvector table (and fields of chunking_data.metadata).
META_FIELDS = (
    "chunk_id", "source_id", "chunk_index", "title", "publication_date", "author",
    "category", "source", "url", "permission", "section", "file_type",
    "content_hash", "source_hash",
)
# Versioning and access fields, stored in the Qdrant payload / Pinecone metadata.
VERSION_FIELDS = (
    "doc_id", "version", "version_id", "effective_from", "effective_until",
    "is_current", "allowed", "valid_from", "valid_until",
)
FILTER_FIELDS = META_FIELDS + VERSION_FIELDS
RANGE_OPS = {"gt", "gte", "lt", "lte"}

RRF_K = 60           # standard Reciprocal Rank Fusion constant
CANDIDATES = 50      # results taken from each retriever before fusing


@dataclass
class SearchResult:
    chunk_id: str
    score: float
    text: str
    metadata: dict = field(default_factory=dict)


def _is_range(value):
    return isinstance(value, dict) and value and set(value) <= RANGE_OPS


def check_filters(filters, allowed_fields=FILTER_FIELDS):
    """Only known metadata fields may be filtered on (field names go into SQL),
    and every condition must be a value, a list or a range dict."""
    filters = filters or {}
    unknown = set(filters) - set(allowed_fields)
    if unknown:
        raise ValueError(f"cannot filter on {sorted(unknown)}; allowed: {allowed_fields}")
    for name, value in filters.items():
        if isinstance(value, dict) and not _is_range(value):
            raise ValueError(f"filter {name!r}: a dict condition must use only {sorted(RANGE_OPS)}")
    return filters


def sql_where(filters, alias="c"):
    """(' AND alias.f = %s ...', [values]) for a pgvector WHERE clause (equality only)."""
    filters = check_filters(filters, META_FIELDS)
    if any(isinstance(v, (list, tuple, dict)) for v in filters.values()):
        raise ValueError("pgvector filters support equality only (no lists or ranges)")
    return "".join(f" AND {alias}.{f} = %s" for f in filters), list(filters.values())


def _qdrant_condition(name, value):
    if _is_range(value):
        return models.FieldCondition(key=name, range=models.Range(**value))
    if isinstance(value, (list, tuple, set)):
        return models.FieldCondition(key=name, match=models.MatchAny(any=list(value)))
    return models.FieldCondition(key=name, match=models.MatchValue(value=value))


def qdrant_filter(filters):
    filters = check_filters(filters)
    if not filters:
        return None
    return models.Filter(must=[_qdrant_condition(f, v) for f, v in filters.items()])


def pinecone_filter(filters):
    filters = check_filters(filters)
    out = {}
    for name, value in filters.items():
        if _is_range(value):
            out[name] = {f"${op}": v for op, v in value.items()}
        elif isinstance(value, (list, tuple, set)):
            out[name] = {"$in": list(value)}
        else:
            out[name] = {"$eq": value}
    return out or None


def from_payload(chunk_id, score, payload):
    """SearchResult from a Qdrant payload / Pinecone metadata dict."""
    payload = dict(payload or {})
    text = payload.pop("text", "")
    return SearchResult(str(chunk_id), float(score), text, payload)


def rrf_fuse(*ranked_lists, k=10, rrf_k=RRF_K):
    """Reciprocal Rank Fusion: score = sum of 1 / (rrf_k + rank) over the lists.

    Rank-based, so BM25 scores and cosine similarities need no normalising.
    """
    scores, best = {}, {}
    for results in ranked_lists:
        for rank, r in enumerate(results, start=1):
            scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            best.setdefault(r.chunk_id, r)
    # Ties are common in RRF (ranks 1+3 == ranks 3+1): break them by chunk_id
    # so the order is deterministic and the same as the pgvector SQL.
    order = sorted(scores, key=lambda cid: (-scores[cid], cid))[:k]
    return [SearchResult(cid, scores[cid], best[cid].text, best[cid].metadata) for cid in order]
