import os
from collections import Counter

import psycopg2
from pgvector.psycopg2 import register_vector
from psycopg2.extras import execute_values

from bm25 import tokenize
from embeddings import EMBED_DIM, HERE, load_records, sync_store

# Same columns as chunking_data.metadata, plus the chunk text and its vector.
COLUMNS = [
    "chunk_id", "source_id", "chunk_index", "title", "publication_date", "author",
    "category", "source", "url", "permission", "section", "file_type",
    "content_hash", "source_hash", "content", "embedding",
]


def get_connection():
    """Connect to Postgres. Settings come from .env (PG_HOST, PG_DATABASE,
    PG_USER, PG_PASSWORD, PG_PORT), with the local defaults as fallback."""
    conn = psycopg2.connect(
        host=os.getenv("PG_HOST", "localhost"),
        port=os.getenv("PG_PORT", "5432"),
        database=os.getenv("PG_DATABASE", "postgres"),
        user=os.getenv("PG_USER", "postgres"),
        password=os.getenv("PG_PASSWORD", "admin123"),
    )
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def create_table(conn, dim=EMBED_DIM):
    with conn.cursor() as cur:
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id         TEXT PRIMARY KEY,   -- stable ID, same as the JSONL/vector-DB ID
                source_id        TEXT NOT NULL,      -- stable ID of the source document
                chunk_index      INTEGER NOT NULL,
                title            TEXT,
                publication_date TEXT,
                author           TEXT,
                category         TEXT,
                source           TEXT,
                url              TEXT,               -- link back to the source file
                permission       TEXT,
                section          TEXT,               -- heading path inside the source
                file_type        TEXT,
                content_hash     TEXT,
                source_hash      TEXT,
                content          TEXT NOT NULL,
                embedding        vector({dim}) NOT NULL
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_source_id_idx ON chunks (source_id)")
        cur.execute("""
            CREATE INDEX IF NOT EXISTS chunks_embedding_idx
            ON chunks USING hnsw (embedding vector_cosine_ops)
        """)
        # BM25: token count per chunk + an inverted index of (term, chunk, tf).
        cur.execute("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS doc_len INTEGER")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunk_terms (
                term     TEXT NOT NULL,
                chunk_id TEXT NOT NULL REFERENCES chunks (chunk_id) ON DELETE CASCADE,
                tf       INTEGER NOT NULL,
                PRIMARY KEY (term, chunk_id)
            )
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS chunk_terms_chunk_id_idx ON chunk_terms (chunk_id)")
    conn.commit()
    backfill_terms(conn)


def _write_terms(cur, chunk_texts):
    """Store doc_len and the term frequencies of (chunk_id, text) pairs."""
    term_rows, len_rows = [], []
    for chunk_id, text in chunk_texts:
        tokens = tokenize(text)
        len_rows.append((len(tokens), chunk_id))
        term_rows.extend((term, chunk_id, tf) for term, tf in Counter(tokens).items())
    execute_values(cur, "UPDATE chunks SET doc_len = v.len FROM (VALUES %s) AS v(len, id) "
                        "WHERE chunks.chunk_id = v.id", len_rows)
    execute_values(cur, "INSERT INTO chunk_terms (term, chunk_id, tf) VALUES %s "
                        "ON CONFLICT DO NOTHING", term_rows, page_size=5000)


def backfill_terms(conn):
    """Index chunks stored before BM25 existed (doc_len is NULL). No embedding needed."""
    with conn.cursor() as cur:
        cur.execute("SELECT chunk_id, content FROM chunks WHERE doc_len IS NULL")
        rows = cur.fetchall()
        if rows:
            _write_terms(cur, rows)
            print(f"pgvector: built BM25 terms for {len(rows)} existing chunks")
    conn.commit()


def sync_records(conn, records):
    """Insert new chunks and delete stale ones (see embeddings.sync_store)."""

    def existing_ids(source_ids):
        with conn.cursor() as cur:
            cur.execute("SELECT chunk_id FROM chunks WHERE source_id = ANY(%s)", (list(source_ids),))
            return {row[0] for row in cur.fetchall()}

    def insert_batch(batch, embeddings):
        rows = [
            tuple(r["metadata"][c] for c in COLUMNS[:-2]) + (r["text"], emb)
            for r, emb in zip(batch, embeddings)
        ]
        with conn.cursor() as cur:
            execute_values(
                cur,
                f"INSERT INTO chunks ({', '.join(COLUMNS)}) VALUES %s "
                "ON CONFLICT (chunk_id) DO NOTHING",
                rows,
            )
            _write_terms(cur, [(r["id"], r["text"]) for r in batch])
        conn.commit()

    def delete_ids(chunk_ids):
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE chunk_id = ANY(%s)", (chunk_ids,))
        conn.commit()

    return sync_store(records, existing_ids, insert_batch, delete_ids)


def ingest_folder(folder, category="", permission=None):
    """PDF folder -> sections -> chunks with stable IDs -> JSONL + pgvector."""
    records = load_records(folder, category, permission)

    conn = get_connection()
    try:
        create_table(conn)
        inserted, deleted = sync_records(conn, records)
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

    print(f"pgvector: {inserted} chunks inserted, {deleted} stale chunks deleted, "
          f"{len(records) - inserted} already up to date")


if __name__ == "__main__":
    ingest_folder(HERE / "dummy_data", category="research", permission="everyone")
