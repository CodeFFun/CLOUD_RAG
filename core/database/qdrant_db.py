import os

from qdrant_client import QdrantClient, models

from bm25 import doc_sparse_vector
from embeddings import EMBED_DIM, HERE, load_records, sync_store

COLLECTION = os.getenv("QDRANT_COLLECTION", "chunks")


def get_client():
    """Connect to Qdrant. QDRANT_URL / QDRANT_API_KEY come from .env, with the
    local Docker instance as fallback."""
    return QdrantClient(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        api_key=os.getenv("QDRANT_API_KEY") or None,
    )


SPARSE = "bm25"  # name of the sparse (BM25) vector; the dense vector is the unnamed default


def _new_collection(client, dim):
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        # Qdrant multiplies each stored term weight by its live IDF -> BM25.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )


def _point_vectors(text, dense):
    indices, values = doc_sparse_vector(text)
    return {"": list(dense), SPARSE: models.SparseVector(indices=indices, values=values)}


def _migrate_add_bm25(client, dim):
    """Collections made before BM25 have no sparse vector, and Qdrant cannot
    add one to an existing collection. Copy every point (with its stored dense
    vector, so nothing is re-embedded), recreate the collection, write back."""
    points, offset = [], None
    while True:
        batch, offset = client.scroll(COLLECTION, limit=256, offset=offset,
                                      with_payload=True, with_vectors=True)
        points.extend(batch)
        if offset is None:
            break
    print(f"Qdrant: adding BM25 to '{COLLECTION}', re-writing {len(points)} points")
    client.delete_collection(COLLECTION)
    _new_collection(client, dim)
    for i in range(0, len(points), 256):
        client.upsert(COLLECTION, wait=True, points=[
            models.PointStruct(
                id=p.id,
                vector=_point_vectors(p.payload["text"], p.vector if not isinstance(p.vector, dict) else p.vector[""]),
                payload=p.payload,
            )
            for p in points[i:i + 256]
        ])


def rebuild_bm25(client):
    """Recompute every point's BM25 vector from its stored text (after a
    tokenizer or AVG_DOC_LEN change). Dense vectors are left untouched."""
    offset, total = None, 0
    while True:
        points, offset = client.scroll(COLLECTION, limit=256, offset=offset,
                                       with_payload=["text"], with_vectors=False)
        client.update_vectors(COLLECTION, wait=True, points=[
            models.PointVectors(id=p.id, vector={SPARSE: _point_vectors(p.payload["text"], [])[SPARSE]})
            for p in points
        ])
        total += len(points)
        if offset is None:
            print(f"Qdrant: rebuilt BM25 vectors for {total} points")
            return total


def create_collection(client, dim=EMBED_DIM):
    if not client.collection_exists(COLLECTION):
        _new_collection(client, dim)
    elif SPARSE not in (client.get_collection(COLLECTION).config.params.sparse_vectors or {}):
        _migrate_add_bm25(client, dim)
    # Index source_id so finding a document's chunks does not scan the whole collection.
    client.create_payload_index(
        collection_name=COLLECTION,
        field_name="source_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def sync_records(client, records):
    """Insert new chunks and delete stale ones (see embeddings.sync_store).

    Each point's ID is the chunk_id (a UUID, which Qdrant accepts as a point
    ID), its vectors are the dense embedding plus the BM25 sparse vector, and
    its payload is the chunk metadata plus the chunk text.
    """

    def existing_ids(source_ids):
        ids, offset = set(), None
        source_filter = models.Filter(must=[
            models.FieldCondition(key="source_id", match=models.MatchAny(any=list(source_ids)))
        ])
        while True:
            points, offset = client.scroll(
                collection_name=COLLECTION,
                scroll_filter=source_filter,
                limit=1000,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            ids.update(str(p.id) for p in points)
            if offset is None:
                return ids

    def insert_batch(batch, embeddings):
        client.upsert(
            collection_name=COLLECTION,
            points=[
                models.PointStruct(
                    id=r["id"],
                    vector=_point_vectors(r["text"], emb.tolist()),
                    payload={**r["metadata"], "text": r["text"]},
                )
                for r, emb in zip(batch, embeddings)
            ],
            wait=True,
        )

    def delete_ids(chunk_ids):
        client.delete(
            collection_name=COLLECTION,
            points_selector=models.PointIdsList(points=chunk_ids),
            wait=True,
        )

    return sync_store(records, existing_ids, insert_batch, delete_ids)


def ingest_folder(folder, category="", permission=None):
    """PDF folder -> sections -> chunks with stable IDs -> JSONL + Qdrant."""
    records = load_records(folder, category, permission)

    client = get_client()
    try:
        create_collection(client)
        inserted, deleted = sync_records(client, records)
    finally:
        client.close()

    print(f"Qdrant: {inserted} chunks inserted, {deleted} stale chunks deleted, "
          f"{len(records) - inserted} already up to date")


if __name__ == "__main__":
    ingest_folder(HERE / "dummy_data", category="research", permission="everyone")
