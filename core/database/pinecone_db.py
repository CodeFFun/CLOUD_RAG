import os

from pinecone import Pinecone, ServerlessSpec

from embeddings import EMBED_DIM, HERE, load_records, sync_store

INDEX_NAME = os.getenv("PINECONE_INDEX", "cloud-rag")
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


def get_index(dim=EMBED_DIM):
    """Open the index, creating it on first use."""
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise RuntimeError("PINECONE_API_KEY is not set in .env")
    pc = Pinecone(api_key=api_key)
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
        ids = set()
        for source_id in source_ids:
            for page in index.list(prefix=f"{source_id}#", namespace=NAMESPACE):
                page_ids = page if isinstance(page, list) else [v.id for v in page.vectors]
                for vid in page_ids:
                    chunk_id = vid.split("#", 1)[1]
                    ids.add(chunk_id)
                    id_to_source[chunk_id] = source_id
        return ids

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
    index = get_index()
    inserted, deleted = sync_records(index, records)
    print(f"Pinecone: {inserted} chunks inserted, {deleted} stale chunks deleted, "
          f"{len(records) - inserted} already up to date")


if __name__ == "__main__":
    ingest_folder(HERE / "dummy_data", category="research", permission="everyone")
