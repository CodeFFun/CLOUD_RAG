# Vector Database

CLOUD_RAG retrieves passages from PDF documents to answer questions. We built and evaluated the same retrieval pipeline on three vector databases: **pgvector**, **Qdrant** and **Pinecone**.

**We are choosing Qdrant** over pgvector and Pinecone for two reasons:

1. **Latency.** Qdrant was the fastest store in every search mode: p50 6–13 ms, against 23–67 ms for pgvector and about 290–300 ms for Pinecone.
2. **Filtering.** Qdrant applies metadata filters inside its vector index while it searches. pgvector applies a SQL `WHERE` clause on top of an approximate index scan, which can return fewer results than requested when a filter is selective. Qdrant also has native BM25 (sparse vectors with built-in IDF) and native hybrid fusion, which Postgres does not.

pgvector and Pinecone stay in the codebase as working alternatives, and the evaluation runs against all three.

## Technical stack

| Layer | Choice |
|---|---|
| Language | Python 3.12 |
| PDF parsing | PyMuPDF (`fitz`) |
| Sentence splitting | NLTK `sent_tokenize` |
| Embeddings | Cohere `embed-v4.0`, 1536 dimensions (`search_document` for chunks, `search_query` for queries) |
| Keyword search | BM25 (k1 = 1.2, b = 0.75), shared tokenizer with stopword removal and Porter stemming |
| **Vector database (chosen)** | **Qdrant 1.20**, Docker on port 6333, `qdrant-client` |
| Alternative: Postgres | pgvector 0.8.7 on Postgres 19, Docker on port 5433, `psycopg2` |
| Alternative: managed | Pinecone serverless (aws/us-east-1): dense index `cloud-rag`, sparse index `cloud-rag-sparse` |

Code layout (`core/database/`):

| File | Purpose |
|---|---|
| `read_pdf_data.py` | Reads PDFs and splits them into sections using font size and bold text |
| `chunking_data.py` | Chunks sections; gives every chunk a stable ID and its metadata |
| `embeddings.py` | Cohere embeddings, plus the sync logic shared by all stores |
| `bm25.py` | Tokenizer and BM25 weights |
| `qdrant_db.py`, `pgvector_db.py`, `pinecone_db.py` | Ingest into each database |
| `searching/` | `vector_similar_search.py`, `bm_search.py`, `hybrid_search.py` |
| `evals/eval_vector_dbs.py` | Quality checks across all databases and search modes |

Database settings come from `.env`: `COHERE_API_KEY`, `PINECONE_API_KEY`, `PG_PORT=5433`, and optionally `QDRANT_URL` and `QDRANT_API_KEY`.

## Why these choices for database

| | Qdrant | pgvector | Pinecone |
|---|---|---|---|
| Search latency, p50 (vector / BM25 / hybrid) | **7.5 / 6.0 / 12.5 ms** | 52 / 23 / 67 ms | 290 / 289 / 303 ms |
| Metadata filtering | Applied inside the vector index during search | SQL `WHERE` on top of an approximate index scan | Applied during search; no null values allowed |
| BM25 | Native sparse vectors; Qdrant computes IDF from live data | Hand-written BM25 SQL over a `chunk_terms` table | Separate sparse index; IDF must be supplied in the query |
| Hybrid search | Native: one query with RRF fusion | One large SQL query | Two indexes queried, fused in Python |
| Hosting | Self-hosted (Docker) or Qdrant Cloud | Any Postgres with the extension | Managed only |
| Cost | Free when self-hosted | Free when self-hosted | Paid beyond the free tier |

**Why Qdrant:**

- **Fastest in every mode.** Pinecone's 290 ms is mostly the network round trip to its cloud servers. pgvector's vector search takes about 3.4 ms inside Postgres; the rest of its ~50 ms is spent sending the query's vector to the server (see *Performance metrics*).
- **Filtering built into the search.** Retrieval often needs filters such as category, document or user permission. Qdrant applies them while it walks its vector index, so a filtered query still returns the requested number of results. pgvector applies its `WHERE` clause on top of an approximate (HNSW) index scan. With a selective filter, that can return fewer than *k* rows unless iterative scans are turned on and tuned.
- **One system for vector, keyword and hybrid search.** Qdrant stores the dense and BM25 vectors on the same point and fuses the two rankings server-side. pgvector needs custom SQL for BM25, and Pinecone needs a second index plus document frequencies kept outside Pinecone.
- **Self-hosted or managed, same code.** Moving from local Docker to Qdrant Cloud only needs `QDRANT_URL` and `QDRANT_API_KEY` set in `.env`.

> **Note:** on today's 259 chunks all three stores passed every filtering check (4/4). The filtering advantage comes from how each database applies filters, and only shows up as the data grows and filters become selective. The evaluation has not yet measured a difference.

## Chunking strategy

The pipeline is **section-aware, sentence-based chunking with stable IDs**:

1. **Find sections.** `read_pdf_data.py` takes the most common font size in a PDF as the body size. A short line counts as a heading if it is fully bold and at least body size, or at least 2 pt larger than the body text. Larger fonts become higher heading levels, which gives paths such as `What kind of patching experiments should you run? > Noising and Denoising`. Rotated text (e.g. arXiv margin IDs), figure and table captions, and front matter (title, authors, affiliations) are not treated as headings.
2. **Merge small sections.** A section under 100 words is merged into the next one, and its heading is kept in the text.
3. **Group sentences.** Sentences are added to a chunk until it reaches about **500 words**. A chunk never crosses a section boundary or splits a sentence. A leftover under 100 words is attached to the previous chunk.
4. **Add context.** Every chunk starts with `Document title > Section path`, so both the embedding and BM25 see where the text came from.
5. **Give stable IDs.**
   - `source_id` is a UUID made from the file's location.
   - `chunk_id` is a UUID made from `source_id`, the chunk's position and a hash of its text.
   - Re-ingesting unchanged files therefore makes no embedding calls, and changed files replace only their stale chunks.

Each chunk carries this metadata: `chunk_id`, `source_id`, `chunk_index`, `title`, `section`, `source`, `url` (a `file://` link back to the PDF), `author`, `publication_date`, `category`, `permission`, `file_type`, `content_hash` and `source_hash`.

The 5 sample PDFs produce **259 chunks** that average 190 BM25 tokens each.

## Search type

Three search modes are implemented for every database in `core/database/searching/`. All accept metadata filters such as `{"category": "research"}` and return the same `SearchResult` type.

| Mode | How it works | Best for |
|---|---|---|
| **Vector similarity** | Cosine similarity between the query embedding and chunk embeddings | Natural-language questions and paraphrases |
| **BM25** | Keyword relevance using term frequency and inverse document frequency | Exact terms, acronyms and names (`SynPlan-R`, `RLAIF`) |
| **Hybrid (recommended)** | Top 50 from vector + top 50 from BM25, fused with Reciprocal Rank Fusion (k = 60); ties broken by `chunk_id` | General use: combines the strengths of both |

Hybrid is the default to use because it was the only mode with perfect accuracy (see below). It scores by rank, so cosine similarities and BM25 scores need no normalising. Its scores (at most about 0.033) are for ordering results, not similarity measures.

## Performance metrics

Measured with `python core/database/evals/eval_vector_dbs.py` on the 5 sample PDFs (259 chunks), using 15 test queries:
- 10 natural-language questions;
- 5 exact-keyword queries;
- each labelled with the PDF its answer should come from.

Every query was repeated 5 times. Latency excludes the query embedding (one Cohere call for all queries).

**Retrieval quality.** Identical on all three databases, because they store the same chunks and vectors:

| Mode | Top-1 accuracy | Semantic queries | Keyword queries | Precision@5 |
|---|---|---|---|---|
| Vector | 100% | 10/10 | 5/5 | 0.96 |
| BM25 | 93% | 9/10 | 5/5 | 0.96 |
| **Hybrid** | **100%** | **10/10** | **5/5** | **1.00** |

**Latency** (p50 / p95):

| Mode | **Qdrant** | pgvector | Pinecone |
|---|---|---|---|
| Vector | **7.5 / 25.0 ms** | 52.0 / 52.2 ms | 290.4 / 293.0 ms |
| BM25 | **6.0 / 22.4 ms** | 22.9 / 57.0 ms | 289.4 / 302.9 ms |
| Hybrid | **12.5 / 34.8 ms** | 66.6 / 86.1 ms | 302.8 / 313.4 ms |

**Quality checks** (all 13 green on every database):

| Check | Result |
|---|---|
| Data loading | 259/259 chunks stored with both dense and BM25 entries, no errors |
| Test query results | Top-1 accuracy at least 80% in every mode (93–100%) |
| Metadata filtering | 4/4 cases in every mode: matching category, non-existent category (returns nothing), filter to a different paper than the query is about, and a combined filter |
| Query latency | p95 under 100 ms for local stores and under 1500 ms for Pinecone |
| Result consistency | 15/15 queries returned identical top 5 results across 5 repeats, in every mode |

Notes:
- pgvector runs the vector query itself in 3.4 ms (`EXPLAIN ANALYZE`). The rest of its ~50 ms appears only when the ~19 KB query carrying the vector is sent to the server; a plain round trip takes 0.5 ms. Windows/Docker networking is a likely cause, but this hasn't been confirmed.
- These are measurements on a small corpus. Re-run the evaluation after loading real data before relying on the numbers.

## Example queries

```python
import sys; sys.path.insert(0, "core/database")
import qdrant_db
from embeddings import embed_texts
from searching.hybrid_search import qdrant_hybrid_search

client = qdrant_db.get_client()
query = "What is the difference between noising and denoising in activation patching?"
vector = embed_texts([query], input_type="search_query")[0]

for r in qdrant_hybrid_search(client, query, vector, k=5, filters={"category": "research"}):
    print(f"{r.score:.3f}  {r.metadata['title']}  |  {r.metadata['section']}  |  {r.metadata['url']}")
```

Real results from Qdrant (top result per mode):

**1. Natural-language question:** *"What is the difference between noising and denoising in activation patching?"*

| Mode | Score | Top result |
|---|---|---|
| Vector | 0.710 | activation_patching.pdf · *What kind of patching experiments should you run? > Noising and Denoising* |
| BM25 | 19.782 | activation_patching.pdf · *What kind of patching experiments should you run? > Noising and Denoising* |
| Hybrid | 0.033 | activation_patching.pdf · *What kind of patching experiments should you run? > Noising and Denoising* |

All three modes agree and find the exact section.

**2. Exact keyword:** *"SynPlan-R"*

| Mode | Score | Top result |
|---|---|---|
| Vector | 0.465 | CMDPO.pdf · *The SynPlan-R Synthesis Pipeline* |
| BM25 | 4.828 | CMDPO.pdf · *Results and Analysis > End-to-End Constraint Satisfaction* |
| Hybrid | 0.033 | CMDPO.pdf · *The SynPlan-R Synthesis Pipeline* |

BM25 finds the right paper but prefers a section that mentions the term often. Hybrid returns the section that defines it.

**3. Where BM25 alone fails:** *"Do circuits found by circuit discovery explain the errors a model makes?"*

| Mode | Score | Top result |
|---|---|---|
| Vector | 0.579 | docircuitsexplainmodelerror.pdf · *MIB Data, Extraction, and Metric Implementation* |
| BM25 | 11.588 | ❌ activation_patching.pdf · *How do you interpret patching evidence? > Scope of activation patching* |
| Hybrid | 0.033 | docircuitsexplainmodelerror.pdf · *MIB Data, Extraction, and Metric Implementation* |

Words such as "circuit" and "model" are common in the activation-patching paper too, so keyword matching alone picks the wrong document. Hybrid keeps the correct answer. This is why hybrid is the recommended mode.

### Running it

```bash
# Load or update chunks (only new or changed chunks are embedded)
python core/database/qdrant_db.py

# Run the quality checks on all three databases and all three search modes
python core/database/evals/eval_vector_dbs.py
```
