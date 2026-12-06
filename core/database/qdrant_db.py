import os

from qdrant_client import QdrantClient, models

from embeddings import EMBED_DIM, HERE, load_records, sync_store

COLLECTION = os.getenv("QDRANT_COLLECTION", "chunks")


def get_client():
    """Connect to Qdrant. QDRANT_URL / QDRANT_API_KEY come from .env, with the
    local Docker instance as fallback."""
    return QdrantClient(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        api_key=os.getenv("QDRANT_API_KEY") or None,
    )


def create_collection(client, dim=EMBED_DIM):
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
    # Index source_id so finding a document's chunks does not scan the whole collection.
    client.create_payload_index(
        collection_name=COLLECTION,
        field_name="source_id",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def sync_records(client, records):
    """Insert new chunks and delete stale ones (see embeddings.sync_store).

    Each point's ID is the chunk_id (a UUID, which Qdrant accepts as a point
    ID), and its payload is the chunk metadata plus the chunk text.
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
                    vector=emb.tolist(),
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
