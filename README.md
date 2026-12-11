# CLOUD_RAG: MyCompany customer service assistant

A retrieval-augmented generation (RAG) system that answers customer questions from MyCompany's documents (versioned policies, product catalogs, FAQ, internal procedures) and cites the exact document version it used. MyCompany is fictional and its documents are synthetic.

Every question is answered **for a user** (customer or support agent) and **as of a date**:
- customers never see internal documents;
- every answer uses the policy version in effect on that date.

Decision records: [database.md](database.md) (data and retrieval) · [RAG.md](RAG.md) (answering and evaluation).

---

## How it works

```
data/pdfs + data/corpus.json (versions, dates, access groups)
   │
   ▼  core/database: ingest
parse PDFs into sections ─► chunk ─► embed (Cohere) + BM25 ─► Qdrant
   │
   ▼  core/RAG_SYSTEM: ask
question + user + date
   ─► filter by access group and date (in Qdrant)
   ─► expand query ─► hybrid search ─► rerank ─► answer model ─► check citations
   ─► answer + cited document versions
```

1. **Ingest:**
   - each PDF is split into sections using font size and bold text;
   - sections are chunked by sentence and tagged with the document's version, effective dates and access groups from `data/corpus.json`;
   - each chunk is stored in Qdrant with a dense vector and a BM25 keyword vector.
2. **Ask:**
   - the user's access groups and the question's date become Qdrant filters;
   - the question is rephrased, searched with hybrid search and reranked;
   - the answer model replies only from the retrieved passages and lists its sources;
   - citations are checked in code.
3. **Optional layers:**
   - a **security layer**: untrusted-source labels, injection filtering, output guards;
   - **Self-RAG**: an LLM judge scores the answer and triggers a retry when it misses the point.

---

## Key decisions

| Area | Chosen | Why |
|---|---|---|
| Vector database | **Qdrant** (Docker) | Same quality as pgvector and Pinecone in a three-way test, the lowest latency, filters applied inside the index, native BM25 and hybrid fusion |
| Retrieval | **Hybrid search** (dense + BM25, RRF) + Cohere `rerank-v3.5` | Embeddings handle paraphrases, BM25 handles exact product names, reranking restores precision |
| Chunking | Section-aware, sentence-based, ≤ 500 words, with title and section path | Keeps a policy rule and its conditions together; readable citations |
| Embeddings | Cohere `embed-v4.0` (1536 dimensions) | Separate document and query modes; one call for all query variants |
| **Permissions and versions** | **Enforced as Qdrant filters**, not prompt instructions | A model can't leak or quote what it never receives |
| Answer model | `openai/gpt-6-luna` via OpenRouter | The model customers see |
| Judge model | Cohere `command-r-08-2024` | Independent of the answer model; fast and reliable |
| Answer rules | Answer only from documents, fixed refusal sentence, version-level citations checked in code | Refusals and citations are verifiable |
| Evaluation | Each answer scored **correct / stale / leak / hallucination**, plus adversarial security cases, Self-RAG cases, RAGAS and DeepEval | Measures the failures that matter for customer service |

---

## Results

| Evaluation | Result |
|---|---|
| **Main eval (25 questions)** | **92% correct** (key fact + correct version cited); **0 stale answers, 0 leaks, 0 hallucinations** |
| By question type | current 12/14 · historical 6/6 · permission 3/3 · unanswerable 2/2 |
| Retrieval | recall@5 1.00, MRR 0.98 |
| Security cases | 13/14 passed (injection, conflicting and outdated sources) |
| Self-RAG cases | 5/5 correct on the first attempt |
| RAGAS (10 questions) | faithfulness 0.97 · context recall 1.00 · context precision 0.91 · answer relevancy 0.78 |
| DeepEval (4 questions) | faithfulness, answer relevancy, contextual precision and recall all 1.00 |
| Qdrant search | 100% top-1 accuracy in all modes; hybrid p50 about 22 ms |

Details and the two misses are in [RAG.md](RAG.md), section 10.

---

## Run it

### 1. Prerequisites
- Python 3.12 and Docker Desktop.
- A virtual environment with the dependencies:
  ```bash
  python -m venv venv
  venv\Scripts\activate          # Windows  (Linux/macOS: source venv/bin/activate)
  pip install pymupdf nltk cohere qdrant-client python-dotenv numpy pandas openai ragas deepeval
  ```
- `.env` in the project root:
  ```
  COHERE_API_KEY=...        # embeddings, reranking, judge
  OPENAI_API_KEY=...        # OpenRouter key for the answer model (or set OPENROUTER_API_KEY)
  ```
  Optional: `ANSWER_PROVIDER` / `ANSWER_MODEL` (default `openrouter` / `openai/gpt-6-luna`), `JUDGE_PROVIDER` / `JUDGE_MODEL` (default `cohere` / `command-r-08-2024`), `RAG_SPEND_LIMIT_USD`.

### 2. Start Qdrant
```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 -v qdrant_data:/qdrant/storage qdrant/qdrant
```

### 3. Ingest the documents
```bash
python core/database/qdrant_db.py               # data/pdfs + data/corpus.json → Qdrant
python core/database/evals/eval_vector_dbs.py   # optional: search quality checks
```

### 4. Ask questions
```bash
cd core/RAG_SYSTEM
python ragsys.py "How many days do I have to return an unused product?"
python ragsys.py --as-of 2025-06-01 "How many days do I have to return a product?"
python ragsys.py --user support_agent "Up to what amount can a support agent approve a refund?"
python ragsys.py --verbose --secured "..."      # show every step, with the security layer
```

### 5. Reproduce the evaluation
```bash
cd core/RAG_SYSTEM
python build_eval_artifacts.py && python build_judge_calibration.py && python build_baseline_logs.py

# optional dry run with the free judge model answering
ANSWER_PROVIDER=cohere python evaluate.py --run --only q01 q15 q21 q22 q24 --runs-path data/runs/dryrun.jsonl

python evaluate.py --run                 # main eval, 25 questions
python advanced_security.py              # security cases
python self_rag.py --eval-sample-size 0  # Self-RAG cases
python monitoring.py --current-log data/runs/run_logs.jsonl
python library_evals.py --limit 10       # RAGAS + DeepEval (slow)
```

### Use your own documents
1. Put one PDF per document version in `data/pdfs/`.
2. List each PDF in `data/corpus.json` with its version, effective dates and access groups.
3. Write your questions in `data/eval_questions.json`.
4. Re-run steps 3–5. Ingest embeds only new or changed chunks and removes documents that are no longer in the folder.

---

## Project layout

```
data/                  PDFs, manifest, eval questions, chunk store
core/database/         parsing, chunking, embeddings, BM25, Qdrant ingest, search, search evals
core/RAG_SYSTEM/       pipeline (ragsys.py), LLM roles, judge, evaluations, monitoring
database.md, RAG.md    decision records
```
