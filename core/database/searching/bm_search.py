"""BM25 keyword search on pgvector, Qdrant and Pinecone.

All three use the same tokenizer and BM25 formula (see bm25.py), so a query
matches the same terms everywhere:
- pgvector: exact BM25 computed in SQL from the chunk_terms inverted index.
- Qdrant:   sparse "bm25" vector; Qdrant applies IDF (Modifier.IDF).
- Pinecone: sparse index; IDF from corpus stats is put in the query vector.

Corpus statistics (N, document frequencies, average length) are over the
whole corpus, so filters narrow the results without changing the scores.
"""
from qdrant_client import models

from bm25 import B, K1, load_corpus_stats, query_sparse_vector, query_terms
from searching.common import (
    META_FIELDS, SearchResult, from_payload, pinecone_filter, qdrant_filter, sql_where,
)


def pgvector_bm25_sql(filters=None, alias="c"):
    """SQL for the BM25 ranking: (cte_sql, params).

    The CTE 'bm25' yields (chunk_id, score) for every chunk containing at least
    one query term. Its first parameter is the text[] of query terms.
    """
    where, params = sql_where(filters, alias)
    sql = f"""
        q AS (SELECT DISTINCT unnest(%s::text[]) AS term),
        stats AS (SELECT count(*)::float AS n, avg(doc_len)::float AS avgdl FROM chunks),
        df AS (
            SELECT t.term, count(*)::float AS df
            FROM chunk_terms t JOIN q USING (term) GROUP BY t.term
        ),
        bm25 AS (
            SELECT t.chunk_id,
                   sum(ln((s.n - df.df + 0.5) / (df.df + 0.5) + 1)
                       * t.tf * ({K1} + 1)
                       / (t.tf + {K1} * (1 - {B} + {B} * {alias}.doc_len / s.avgdl))) AS score
            FROM chunk_terms t
            JOIN q USING (term)
            JOIN df USING (term)
            JOIN chunks {alias} ON {alias}.chunk_id = t.chunk_id
            CROSS JOIN stats s
            WHERE TRUE{where}
            GROUP BY t.chunk_id
        )"""
    return sql, params


def pgvector_bm25_search(conn, query, k=5, filters=None):
    terms = query_terms(query)
    if not terms:
        return []
    cte, params = pgvector_bm25_sql(filters)
    cols = ", ".join(f"c.{f}" for f in META_FIELDS)
    with conn.cursor() as cur:
        cur.execute(
            f"WITH {cte} "
            f"SELECT {cols}, c.content, b.score FROM bm25 b JOIN chunks c USING (chunk_id) "
            f"ORDER BY b.score DESC, c.chunk_id LIMIT %s",
            (terms, *params, k),
        )
        rows = cur.fetchall()
    n = len(META_FIELDS)
    return [
        SearchResult(row[0], float(row[n + 1]), row[n], dict(zip(META_FIELDS, row[:n])))
        for row in rows
    ]


def qdrant_bm25_search(client, query, k=5, filters=None):
    from qdrant_db import COLLECTION, SPARSE
    indices, values = query_sparse_vector(query)  # weight 1 per term; Qdrant adds IDF
    if not indices:
        return []
    points = client.query_points(
        COLLECTION, query=models.SparseVector(indices=indices, values=values), using=SPARSE,
        limit=k, query_filter=qdrant_filter(filters), with_payload=True,
    ).points
    return [from_payload(p.id, p.score, p.payload) for p in points]


def pinecone_bm25_search(sparse_index, query, k=5, filters=None, stats=None):
    """stats: bm25.CorpusStats for IDF; defaults to the local chunks.jsonl."""
    from pinecone_db import NAMESPACE
    indices, values = query_sparse_vector(query, stats or load_corpus_stats())
    if not indices:
        return []
    res = sparse_index.query(
        sparse_vector={"indices": indices, "values": values}, top_k=k,
        filter=pinecone_filter(filters), include_metadata=True, namespace=NAMESPACE,
    )
    return [from_payload(m.metadata["chunk_id"], m.score, m.metadata) for m in res.matches]
