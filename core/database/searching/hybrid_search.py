"""Hybrid search: dense vector + BM25, fused with Reciprocal Rank Fusion.

Each retriever returns its top CANDIDATES chunks; a chunk's hybrid score is
sum(1 / (RRF_K + rank)) over the lists it appears in. RRF uses ranks only, so
cosine similarities and BM25 scores need no normalising.

- pgvector: both rankings and the fusion run in one SQL query.
- Qdrant:   native, one query with two prefetches and an RRF fusion query.
- Pinecone: dense and sparse indexes are queried in parallel, fused here.

Scores are RRF scores (max 2 / (RRF_K + 1) ≈ 0.033), not similarities.
"""
from concurrent.futures import ThreadPoolExecutor

from qdrant_client import models

from searching.bm_search import pgvector_bm25_sql, pinecone_bm25_search
from searching.common import (
    CANDIDATES, META_FIELDS, RRF_K, SearchResult, from_payload, qdrant_filter, rrf_fuse, sql_where,
)
from searching.vector_similar_search import pinecone_vector_search
from bm25 import query_sparse_vector, query_terms


def pgvector_hybrid_search(conn, query, query_vector, k=5, filters=None,
                           candidates=CANDIDATES, rrf_k=RRF_K):
    bm25_cte, bm25_params = pgvector_bm25_sql(filters, alias="c")
    dense_where, dense_params = sql_where(filters, alias="d")
    cols = ", ".join(f"c.{f}" for f in META_FIELDS)
    sql = f"""
        WITH {bm25_cte},
        sparse AS (
            SELECT chunk_id, row_number() OVER (ORDER BY score DESC, chunk_id) AS rank
            FROM bm25 ORDER BY score DESC, chunk_id LIMIT %s
        ),
        dense AS (
            SELECT chunk_id, row_number() OVER (ORDER BY d.embedding <=> %s) AS rank
            FROM chunks d WHERE TRUE{dense_where}
            ORDER BY d.embedding <=> %s LIMIT %s
        ),
        fused AS (
            SELECT chunk_id,
                   COALESCE(1.0 / ({rrf_k} + dense.rank), 0)
                 + COALESCE(1.0 / ({rrf_k} + sparse.rank), 0) AS score
            FROM dense FULL OUTER JOIN sparse USING (chunk_id)
        )
        SELECT {cols}, c.content, f.score
        FROM fused f JOIN chunks c USING (chunk_id)
        ORDER BY f.score DESC, c.chunk_id LIMIT %s
    """
    params = (
        query_terms(query), *bm25_params, candidates,
        query_vector, *dense_params, query_vector, candidates,
        k,
    )
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    n = len(META_FIELDS)
    return [
        SearchResult(row[0], float(row[n + 1]), row[n], dict(zip(META_FIELDS, row[:n])))
        for row in rows
    ]


def qdrant_hybrid_search(client, query, query_vector, k=5, filters=None,
                         candidates=CANDIDATES, rrf_k=RRF_K):
    from qdrant_db import COLLECTION, SPARSE
    flt = qdrant_filter(filters)
    prefetch = [models.Prefetch(query=list(map(float, query_vector)), limit=candidates, filter=flt)]
    indices, values = query_sparse_vector(query)
    if indices:
        prefetch.append(models.Prefetch(
            query=models.SparseVector(indices=indices, values=values), using=SPARSE,
            limit=candidates, filter=flt,
        ))
    # Qdrant breaks RRF ties (ranks 1+3 == ranks 3+1) in no fixed order, so
    # fetch the whole fused list without payloads, order ties by chunk_id,
    # then load payloads for the top k only.
    fused = client.query_points(
        COLLECTION, prefetch=prefetch, query=models.RrfQuery(rrf=models.Rrf(k=rrf_k)),
        limit=candidates * len(prefetch), query_filter=flt, with_payload=False,
    ).points
    top = sorted(fused, key=lambda p: (-p.score, str(p.id)))[:k]
    payloads = {str(p.id): p.payload for p in client.retrieve(
        COLLECTION, ids=[p.id for p in top], with_payload=True)}
    return [from_payload(p.id, p.score, payloads.get(str(p.id))) for p in top]


_pool = ThreadPoolExecutor(max_workers=4)


def pinecone_hybrid_search(index, sparse_index, query, query_vector, k=5, filters=None,
                           candidates=CANDIDATES, rrf_k=RRF_K, stats=None):
    """index: the dense index; sparse_index: the BM25 index (pinecone_db.get_sparse_index())."""
    dense = _pool.submit(pinecone_vector_search, index, query_vector, candidates, filters)
    sparse = _pool.submit(pinecone_bm25_search, sparse_index, query, candidates, filters, stats)
    return rrf_fuse(dense.result(), sparse.result(), k=k, rrf_k=rrf_k)
