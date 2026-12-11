import os
from pathlib import Path

from qdrant_client import QdrantClient, models

from bm25 import doc_sparse_vector
from embeddings import EMBED_DIM, load_records, sync_store
from paths import MANIFEST_PATH, PDF_DIR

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
    # Payload indexes for every field the system filters on, so filters are
    # applied inside the index instead of scanning the collection.
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(collection_name=COLLECTION, field_name=field, field_schema=schema)


PAYLOAD_INDEXES = {
    "source_id": models.PayloadSchemaType.KEYWORD,    # find a document's chunks (ingest sync)
    "doc_id": models.PayloadSchemaType.KEYWORD,       # restrict to one document
    "category": models.PayloadSchemaType.KEYWORD,     # policy / catalog / faq / internal
    "allowed": models.PayloadSchemaType.KEYWORD,      # access groups (permission filter)
    "valid_from": models.PayloadSchemaType.INTEGER,   # version validity (as-of date filter)
    "valid_until": models.PayloadSchemaType.INTEGER,
    "is_current": models.PayloadSchemaType.BOOL,
}


def purge_other_sources(client, keep_source_ids):
    """Delete every point whose document is not in keep_source_ids, so the
    collection mirrors the ingested folder exactly (old or removed documents go)."""
    selector = models.FilterSelector(filter=models.Filter(must_not=[
        models.FieldCondition(key="source_id", match=models.MatchAny(any=list(keep_source_ids)))
    ]))
    before = client.count(COLLECTION, exact=True).count
    client.delete(collection_name=COLLECTION, points_selector=selector, wait=True)
    return before - client.count(COLLECTION, exact=True).count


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


def ingest_folder(folder=PDF_DIR, category="", permission=None, manifest_path=MANIFEST_PATH,
                  replace_all=True):
    """PDF folder + manifest -> sections -> chunks with stable IDs -> JSONL + Qdrant.

    replace_all=True (default) treats the folder as the whole corpus: points
    from documents that are not in it (old corpora, deleted PDFs) are removed.
    """
    records = load_records(folder, category, permission, manifest_path=manifest_path)
    if not records:
        raise SystemExit(f"No chunks built from {folder}; nothing ingested.")

    client = get_client()
    try:
        create_collection(client)
        inserted, deleted = sync_records(client, records)
        purged = purge_other_sources(client, {r["metadata"]["source_id"] for r in records}) if replace_all else 0
        total = client.count(COLLECTION, exact=True).count
    finally:
        client.close()

    print(f"Qdrant: {inserted} chunks inserted, {deleted} stale chunks deleted, "
          f"{len(records) - inserted} already up to date, {purged} points from other documents removed; "
          f"collection now holds {total} points")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Ingest the PDF folder into Qdrant.")
    parser.add_argument("--folder", type=Path, default=PDF_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--keep-others", action="store_true",
                        help="Keep points from documents that are not in this folder.")
    args = parser.parse_args()
    ingest_folder(args.folder, manifest_path=args.manifest, replace_all=not args.keep_others)
