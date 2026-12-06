"""Shared result type, filter helpers and rank fusion for the search modules.

Every search function in vector_similar_search, bm_search and hybrid_search
returns list[SearchResult], best first, whichever database it runs on.

filters is an optional {field: value} dict of equality conditions on chunk
metadata, e.g. {"category": "research", "source_id": "..."}; all must match.
"""
from dataclasses import dataclass, field

from qdrant_client import models

# Metadata fields stored with every chunk (same as chunking_data.metadata).
META_FIELDS = (
    "chunk_id", "source_id", "chunk_index", "title", "publication_date", "author",
    "category", "source", "url", "permission", "section", "file_type",
    "content_hash", "source_hash",
)

RRF_K = 60           # standard Reciprocal Rank Fusion constant
CANDIDATES = 50      # results taken from each retriever before fusing


@dataclass
class SearchResult:
    chunk_id: str
    score: float
    text: str
    metadata: dict = field(default_factory=dict)


def check_filters(filters):
    """Only known metadata fields may be filtered on (field names go into SQL)."""
    filters = filters or {}
    unknown = set(filters) - set(META_FIELDS)
    if unknown:
        raise ValueError(f"cannot filter on {sorted(unknown)}; allowed: {META_FIELDS}")
    return filters


def sql_where(filters, alias="c"):
    """(' AND alias.f = %s ...', [values]) for a pgvector WHERE clause."""
    filters = check_filters(filters)
    return "".join(f" AND {alias}.{f} = %s" for f in filters), list(filters.values())


def qdrant_filter(filters):
    filters = check_filters(filters)
    if not filters:
        return None
    return models.Filter(must=[
        models.FieldCondition(key=f, match=models.MatchValue(value=v)) for f, v in filters.items()
    ])


def pinecone_filter(filters):
    filters = check_filters(filters)
    return {f: {"$eq": v} for f, v in filters.items()} or None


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
