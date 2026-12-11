"""Cohere embeddings and the ingest steps shared by the pgvector, Qdrant and Pinecone stores."""
import os
import time
from pathlib import Path

import cohere
import numpy as np
from cohere.errors import TooManyRequestsError
from dotenv import load_dotenv

from read_pdf_data import get_data_from_file
from chunking_data import build_chunk_records, store_chunks
from paths import CHUNKS_PATH, MANIFEST_PATH, PDF_DIR, PROJECT_ROOT

HERE = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

EMBED_MODEL = "embed-v4.0"
EMBED_DIM = 1536            # embed-v4.0 supports 256 / 512 / 1024 / 1536
EMBED_BATCH = 96            # Cohere accepts at most 96 texts per call
MAX_RETRIES = 5
RATE_LIMIT_WAIT = 60        # seconds; Cohere's rate limit window is one minute


def embed_texts(texts, input_type="search_document"):
    """Embed texts with Cohere. Use input_type="search_query" for queries."""
    api_key = os.getenv("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("COHERE_API_KEY is not set in .env")
    client = cohere.ClientV2(api_key=api_key)

    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = client.embed(
                    model=EMBED_MODEL,
                    input_type=input_type,
                    texts=batch,
                    embedding_types=["float"],
                    output_dimension=EMBED_DIM,
                )
                break
            except TooManyRequestsError:
                # Trial keys allow 100k tokens/minute: wait for the window to reset.
                if attempt == MAX_RETRIES:
                    raise
                print(f"Cohere rate limit hit, waiting {RATE_LIMIT_WAIT}s (retry {attempt}/{MAX_RETRIES - 1})")
                time.sleep(RATE_LIMIT_WAIT)
        floats = response.embeddings.float_
        if floats is None:
            raise RuntimeError("Cohere returned no float embeddings")
        vectors.extend(floats)
    return np.array(vectors, dtype=np.float32)


def load_records(folder=PDF_DIR, category="", permission=None, manifest_path=MANIFEST_PATH):
    """PDF folder -> sections -> chunks with stable IDs and manifest metadata
    (version, effective dates, access groups), saved to data/chunks.jsonl.

    The folder is treated as the whole corpus: the chunk store is rewritten to
    match it exactly, so a PDF deleted from the folder leaves the store too."""
    documents = get_data_from_file(folder, manifest_path=manifest_path)
    print(f"Read {len(documents)} documents from {folder}")
    records = build_chunk_records(documents, category=category, permission=permission)
    print(f"Built {len(records)} chunks")
    store_chunks(records, CHUNKS_PATH, replace_all=True)
    return records


def sync_store(records, existing_ids, insert_batch, delete_ids):
    """Make a vector store match the records for every source in this batch.

    The store-specific parts are passed in as functions:
        existing_ids(source_ids) -> set of chunk_ids the store has for these sources
        insert_batch(records, embeddings) -> writes one batch
        delete_ids(chunk_ids) -> removes chunks

    - Chunks already stored (same chunk_id = same source, position and text)
      are not embedded again, so re-running costs no API calls.
    - New chunks are embedded and written one batch at a time: if a later
      batch fails, the batches already paid for stay stored.
    - Stale chunks of these sources are deleted last, after every new chunk
      is in, so a source never has fewer chunks than it should.

    Returns:
        (inserted, deleted) counts
    """
    if not records:
        return 0, 0

    source_ids = {r["metadata"]["source_id"] for r in records}
    new_ids = {r["id"] for r in records}
    stored = existing_ids(source_ids)

    to_insert = [r for r in records if r["id"] not in stored]
    to_delete = sorted(stored - new_ids)

    for i in range(0, len(to_insert), EMBED_BATCH):
        batch = to_insert[i:i + EMBED_BATCH]
        insert_batch(batch, embed_texts([r["text"] for r in batch]))
        print(f"Embedded and inserted {i + len(batch)}/{len(to_insert)} chunks")

    if to_delete:
        delete_ids(to_delete)

    return len(to_insert), len(to_delete)
