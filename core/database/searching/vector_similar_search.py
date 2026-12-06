"""Dense vector similarity search (cosine) on pgvector, Qdrant and Pinecone.

query_vector must come from the same model as the stored chunks, embedded as
a query: embeddings.embed_texts([question], input_type="search_query")[0].
"""
from searching.common import (
    META_FIELDS, SearchResult, from_payload, pinecone_filter, qdrant_filter, sql_where,
)


def pgvector_vector_search(conn, query_vector, k=5, filters=None):
    """Nearest chunks by cosine distance (<=>), using the HNSW index."""
    where, params = sql_where(filters)
    cols = ", ".join(f"c.{f}" for f in META_FIELDS)
    with conn.cursor() as cur:
        cur.execute(
            f"SELECT {cols}, c.content, 1 - (c.embedding <=> %s) AS score "
            f"FROM chunks c WHERE TRUE{where} "
            f"ORDER BY c.embedding <=> %s LIMIT %s",
            (query_vector, *params, query_vector, k),
        )
        rows = cur.fetchall()
    n = len(META_FIELDS)
    return [
        SearchResult(row[0], float(row[n + 1]), row[n], dict(zip(META_FIELDS, row[:n])))
        for row in rows
    ]


def qdrant_vector_search(client, query_vector, k=5, filters=None):
    from qdrant_db import COLLECTION
    points = client.query_points(
        COLLECTION, query=list(map(float, query_vector)), limit=k,
        query_filter=qdrant_filter(filters), with_payload=True,
    ).points
    return [from_payload(p.id, p.score, p.payload) for p in points]


def pinecone_vector_search(index, query_vector, k=5, filters=None):
    from pinecone_db import NAMESPACE
    res = index.query(
        vector=list(map(float, query_vector)), top_k=k, filter=pinecone_filter(filters),
        include_metadata=True, namespace=NAMESPACE,
    )
    return [from_payload(m.metadata["chunk_id"], m.score, m.metadata) for m in res.matches]
