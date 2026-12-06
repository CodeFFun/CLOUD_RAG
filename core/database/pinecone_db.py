import os

from pinecone import Pinecone, ServerlessSpec

from bm25 import doc_sparse_vector
from embeddings import EMBED_DIM, HERE, load_records, sync_store

INDEX_NAME = os.getenv("PINECONE_INDEX", "cloud-rag")
SPARSE_INDEX_NAME = os.getenv("PINECONE_SPARSE_INDEX", f"{INDEX_NAME}-sparse")
NAMESPACE = os.getenv("PINECONE_NAMESPACE", "")
CLOUD = os.getenv("PINECONE_CLOUD", "aws")
REGION = os.getenv("PINECONE_REGION", "us-east-1")   # the free plan's region


def vector_id(source_id: str, chunk_id: str) -> str:
    """Pinecone ID '<source_id>#<chunk_id>'.

    Serverless Pinecone can only list IDs by prefix (no listing by metadata),
    so the source_id prefix is what lets a re-ingest find a document's chunks.
    The plain chunk_id is also kept in the metadata.
    """
    return f"{source_id}#{chunk_id}"


def _client():
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in .env")
    return Pinecone(api_key=api_key)


def get_sparse_index():
    """Open the BM25 sparse index, creating it on first use.

    It is separate from the dense index because one Pinecone index can only
    hold dense + sparse values together with the dotproduct metric, and the
    dense index uses cosine.
    """
    pc = _client()
    if not pc.has_index(SPARSE_INDEX_NAME):
        print(f"Creating Pinecone sparse index '{SPARSE_INDEX_NAME}' (dotproduct, {CLOUD}/{REGION})")
        pc.create_index(
            name=SPARSE_INDEX_NAME,
            metric="dotproduct",
            vector_type="sparse",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )
    return pc.Index(SPARSE_INDEX_NAME)


def _list_ids(index, source_ids):
    """chunk_id -> source_id for every vector of these sources in an index."""
    found = {}
    for source_id in source_ids:
        for page in index.list(prefix=f"{source_id}#", namespace=NAMESPACE):
            page_ids = page if isinstance(page, list) else [v.id for v in page.vectors]
            for vid in page_ids:
                found[vid.split("#", 1)[1]] = source_id
    return found


def sync_sparse(sparse_index, records, rebuild=False):
    """Make the sparse index match the records (same rules as the dense sync).
    BM25 vectors come from the text, so no API calls are needed.

    rebuild=True re-writes every vector, e.g. after a tokenizer or
    AVG_DOC_LEN change (upsert overwrites vectors with the same ID).

    Returns:
        (inserted, deleted) counts
    """
    stored = _list_ids(sparse_index, {r["metadata"]["source_id"] for r in records})
    new_ids = {r["id"] for r in records}

    vectors = []
    for r in records:
        if r["id"] in stored and not rebuild:
            continue
        indices, values = doc_sparse_vector(r["text"])
        if not indices:  # Pinecone rejects empty sparse vectors
            continue
        vectors.append({
            "id": vector_id(r["metadata"]["source_id"], r["id"]),
            "sparse_values": {"indices": indices, "values": values},
            "metadata": _pinecone_metadata(r),
        })
    for i in range(0, len(vectors), 96):
        sparse_index.upsert(vectors=vectors[i:i + 96], namespace=NAMESPACE, show_progress=False)

    to_delete = [vector_id(sid, cid) for cid, sid in stored.items() if cid not in new_ids]
    for i in range(0, len(to_delete), 1000):
        sparse_index.delete(ids=to_delete[i:i + 1000], namespace=NAMESPACE)
    return len(vectors), len(to_delete)


def get_index(dim=EMBED_DIM):
    """Open the dense index, creating it on first use."""
    pc = _client()
    if not pc.has_index(INDEX_NAME):
        print(f"Creating Pinecone index '{INDEX_NAME}' ({dim} dims, cosine, {CLOUD}/{REGION})")
        pc.create_index(
            name=INDEX_NAME,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )  # waits until the index is ready
    return pc.Index(INDEX_NAME)


def _pinecone_metadata(record) -> dict:
    """Chunk metadata plus text. Pinecone rejects null values, so they are dropped."""
    meta = {k: v for k, v in record["metadata"].items() if v is not None}
    meta["text"] = record["text"]
    return meta


def sync_records(index, records):
    """Insert new chunks and delete stale ones (see embeddings.sync_store)."""
    id_to_source = {}  # chunk_id -> source_id, to rebuild Pinecone IDs for deletes

    def existing_ids(source_ids):
        id_to_source.update(_list_ids(index, source_ids))
        return set(id_to_source)

    def insert_batch(batch, embeddings):
        index.upsert(
            vectors=[
                {
                    "id": vector_id(r["metadata"]["source_id"], r["id"]),
                    "values": emb.tolist(),
                    "metadata": _pinecone_metadata(r),
                }
                for r, emb in zip(batch, embeddings)
            ],
            namespace=NAMESPACE,
            show_progress=False,
        )

    def delete_ids(chunk_ids):
        ids = [vector_id(id_to_source[c], c) for c in chunk_ids]
        for i in range(0, len(ids), 1000):  # Pinecone deletes at most 1000 IDs per call
            index.delete(ids=ids[i:i + 1000], namespace=NAMESPACE)

    return sync_store(records, existing_ids, insert_batch, delete_ids)


def ingest_folder(folder, category="", permission=None):
    """PDF folder -> sections -> chunks with stable IDs -> JSONL + Pinecone."""
    records = load_records(folder, category, permission)
    inserted, deleted = sync_records(get_index(), records)
    print(f"Pinecone dense: {inserted} chunks inserted, {deleted} stale chunks deleted, "
          f"{len(records) - inserted} already up to date")
    inserted, deleted = sync_sparse(get_sparse_index(), records)
    print(f"Pinecone sparse (BM25): {inserted} chunks inserted, {deleted} stale chunks deleted, "
          f"{len(records) - inserted} already up to date")


if __name__ == "__main__":
    ingest_folder(HERE / "dummy_data", category="research", permission="everyone")
