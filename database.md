# Database decisions

This file records the decisions behind CLOUD_RAG's data and retrieval layer (`core/database`): what was chosen, the alternatives considered, and why. Each decision lists what it is, the alternatives, and the reason it was taken.

For the question-answering layer, see [RAG.md](RAG.md).

---

## 1. Vector database: Qdrant

**Chosen:** Qdrant, self-hosted in Docker (collection `chunks`).
**Considered:** pgvector (Postgres 19 + pgvector 0.8.7) and Pinecone (serverless).

All three were built and loaded with the same chunks and embeddings, then evaluated with the same 15 test queries in three search modes. This comparison was run during the project's first phase, on a corpus of 5 research papers (259 chunks):

| | Qdrant | pgvector | Pinecone |
|---|---|---|---|
| Top-1 accuracy (vector / BM25 / hybrid) | 100% / 93% / 100% | 100% / 93% / 100% | 100% / 93% / 100% |
| p50 latency (vector / BM25 / hybrid) | **7.5 / 6.0 / 12.5 ms** | 52 / 23 / 67 ms | 290 / 289 / 303 ms |
| Metadata filtering | Inside the vector index | SQL `WHERE` on top of an approximate index scan | During search |
| BM25 | Native sparse vectors; IDF computed by Qdrant | Hand-written BM25 SQL over a terms table | Separate sparse index; IDF supplied in the query |
| Hybrid search | Native, one request with RRF fusion | One large SQL query | Two indexes, fused in application code |

**Why Qdrant:**
- **Same quality, lowest latency.** All three returned the same results, so speed decided. Pinecone's latency is mostly the network round trip to its cloud servers.
- **Filtering inside the index.** Every customer question is filtered by access group and document date (section 8). Qdrant applies these filters while it searches, so a filtered query still returns the requested number of results. pgvector filters after an approximate scan, which can return fewer.
- **Native BM25 and hybrid fusion.** Dense and keyword vectors live on the same point and are fused server-side.
- **Self-hosted or managed with the same code.** Moving to Qdrant Cloud only takes `QDRANT_URL` and `QDRANT_API_KEY`.

The pgvector and Pinecone code is still in the repository but is not used by the system.

---

## 2. Deployment: Docker with published ports and a volume

**Chosen:**
```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_data:/qdrant/storage qdrant/qdrant
```
**Why:**
- `-p` publishes the ports to the host. A container started without it listened only internally and refused every connection.
- `-v` keeps the data when the container is recreated.

---

## 3. Data layout: one folder, one manifest

**Chosen:** everything under `data/`, with every path defined once in `core/database/paths.py`:
- `pdfs/`: one PDF per document **version**;
- `corpus.json`: the manifest;
- `eval_questions.json`;
- `chunks.jsonl`: the chunk store written by ingest.

**Why:** the corpus is versioned and access-controlled, and those facts aren't in the PDFs. A manifest makes them explicit: `doc_id`, `version`, `version_id`, `effective_from`, `effective_until`, `is_current`, `category`, and `allowed` access groups.

**Decision:** a PDF missing from the manifest is **skipped**, not ingested with default access. A document without access groups is not safe to serve.

---

## 4. PDF parsing: sections from font size and bold text

**Chosen:** PyMuPDF. The body font size is the size covering the most characters. A heading is a short line that is bold and at least body size, or at least 2 pt larger than body text. Heading levels come from font size.

**Considered:** plain page text, or fixed-size windows.

**Why:** chunks that carry their section path (e.g. `Return and Refund Policy > 2. Fees`) give both the embedding and the keyword search context, and make citations readable.

**Rules added after real failures:**
- **Rotated text is skipped.** An arXiv margin ID once became the top heading of every section.
- **Captions and single letters are not headings** ("Figure 1", panel labels "a"/"b").
- **Unicode NFKC normalisation.** PDF ligatures (ﬁ, ﬂ, ﬀ) were splitting words ("aﬀine" became "a" and "ine"), which broke keyword search for 28% of the earlier corpus.
- **NUL characters are removed** (Postgres rejects them).

---

## 5. Chunking: section-aware, sentence-based

**Chosen:**
- sections under 100 words are merged into the next one;
- sentences are grouped up to 500 words;
- a chunk never splits a sentence or crosses a section boundary;
- every chunk starts with `Title > Section path`.

**Considered:** fixed token windows with overlap.

**Why:** customer questions are about one policy section at a time ("fees", "return window"). Keeping sections whole keeps an answer and its conditions together.

The current corpus gives 33 chunks, mostly one per document, because the documents are short. Section 11 covers the trade-off.

---

## 6. Stable ids and incremental sync

**Chosen:**
- `source_id`: a UUID made from the file's location;
- `chunk_id`: a UUID made from `source_id`, the chunk's position and a SHA-256 of its text;
- ingest asks the store which ids it already has and **embeds only the missing chunks**;
- each batch is written as soon as it's embedded;
- stale chunks are deleted only after all new ones are in.

**Why:**
- re-running ingest on unchanged files costs nothing;
- a crash part-way through keeps the work already done;
- a document is never left half-replaced;
- the same ids work as Qdrant point ids.

**Folder = corpus:** ingest also removes points from documents that are no longer in `data/pdfs`. This is how the earlier research-paper data was replaced (259 points removed, 33 inserted).

---

## 7. Embeddings and keyword search

**Embeddings chosen:** Cohere `embed-v4.0`, 1536 dimensions. Chunks are embedded with `search_document` and questions with `search_query`, which is how the model is meant to be used. All query variants are embedded in one call.

**Keyword search chosen:** BM25, computed by Qdrant:
- our own tokenizer: lowercase, stopwords removed, Porter stemming;
- each chunk is stored as a sparse vector of saturated, length-normalised term frequencies (k1 = 1.2, b = 0.75);
- Qdrant multiplies by IDF itself (`Modifier.IDF`), using live document frequencies.

**Why keyword search at all:** embeddings match meaning but match exact names weakly ("BrewMate Kettle", "Volt 65W GaN Charger"). In the first phase, BM25 alone picked the wrong document for a question whose words were common across documents. Hybrid search kept the right one.

**Fixed average length:** the length normalisation uses a fixed average chunk length (`AVG_DOC_LEN = 114`, measured on this corpus) rather than a live value, so stored vectors never need rewriting when documents are added.

---

## 8. Versions and permissions as filterable metadata

**Chosen:** every chunk carries its document's:
- `version_id` and effective dates;
- `allowed` access groups;
- `valid_from` and `valid_until` as **integers** (YYYYMMDD, with 99991231 for the current version).

Qdrant keeps **payload indexes** on `allowed`, `valid_from`, `valid_until`, `doc_id`, `category`, `is_current` and `source_id`.

**Why:**
- **Leaks and stale answers are retrieval problems.** If the internal SOP or the 2024 return policy can be retrieved, the answer model can quote it. Filtering in the database means it never sees them.
- **Integers make "in effect on this date" a plain range filter:** `valid_from ≤ date < valid_until`.
- **Indexes keep filtered search fast**, and let Qdrant apply the filters inside the vector index.

**Search filters** (`searching/common.py`) support three kinds of condition:
- equality: `{"category": "policy"}`;
- any-of: `{"allowed": ["anyone", "group:support"]}`;
- ranges: `{"valid_from": {"lte": 20250601}}`.

Only known metadata fields are accepted.

---

## 9. Search mode: hybrid with Reciprocal Rank Fusion

**Chosen:** a dense top 50 and a BM25 top 50, fused with RRF (k = 60), in one Qdrant request. Tied scores are ordered by `chunk_id`.

**Considered:** vector-only or BM25-only search, and weighted score blending.

**Why:**
- In the first phase, hybrid was the only mode with 100% top-1 accuracy *and* P@5 of 1.00.
- RRF uses ranks, so cosine and BM25 scores need no normalisation.
- **The tie-break was added after the evaluation caught Qdrant returning tied results in a different order on each run.**

---

## 10. Database evaluation (current corpus, Qdrant)

`core/database/evals/eval_vector_dbs.py` runs 5 checks in each search mode. It uses 15 test queries labelled with the document the answer should come from: 10 customer questions and 5 product or term names.

| Check | Vector | BM25 | Hybrid |
|---|---|---|---|
| Data loading | 33/33 chunks with dense + BM25 vectors |||
| Top-1 accuracy | 100% | 100% | 100% |
| Metadata filtering (5 cases) | 5/5 | 5/5 | 5/5 |
| Latency p50 / p95 | 6.9 / 29.9 ms | 4.9 / 26.3 ms | 21.5 / 42.0 ms |
| Consistency (5 repeats) | 15/15 | 15/15 | 15/15 |

The filtering cases include two that matter for the assistant:
- **customer access groups on a question about the internal SOP** returned no internal chunks;
- **"in effect on 2025-06-01"** returned only versions valid that day.

---

## 11. Known trade-offs

- **Chunks are large for this corpus.** Most chunks hold a whole document, so only part of each retrieved context answers the question. Per-section chunks would make the context tighter.
- **Catalog table headers are detected as headings.** They're harmless, but noise in section paths.
- **The fixed BM25 average length** must be re-measured if the corpus changes a lot (`rebuild_bm25`).
