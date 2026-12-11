"""Quality checks for the vector store (Qdrant by default; pgvector and Pinecone
with --all-stores), run for each search mode: vector similarity, BM25 and hybrid
(vector + BM25 with RRF), on the MyCompany corpus in data/.

Run from anywhere:  python core/database/evals/eval_vector_dbs.py [--all-stores]

Checks (per database; 2-5 per search mode):
  1. Data loading       - ingest runs without errors; every chunk has its dense
                          vector AND its BM25 entry
  2. Test query results - customer questions and product/term keywords return
                          chunks from the right document (any version)
  3. Metadata filtering - category, document, access-group and version-date
                          filters return only matching chunks
  4. Query latency      - search time (query embedding excluded) is fast enough
  5. Result consistency - repeating a query returns the same chunks in the same order

Query embeddings are computed once (one Cohere call) and reused for every
database and mode, so all are searched with identical input and the latency
numbers measure only the database.
"""
import statistics
import sys
import time
from pathlib import Path

DB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DB_DIR))

from qdrant_client import models  # noqa: E402

import pgvector_db  # noqa: E402
import pinecone_db  # noqa: E402
import qdrant_db  # noqa: E402
from embeddings import embed_texts, load_records  # noqa: E402
from searching.bm_search import pgvector_bm25_search, pinecone_bm25_search, qdrant_bm25_search  # noqa: E402
from searching.hybrid_search import (  # noqa: E402
    pgvector_hybrid_search, pinecone_hybrid_search, qdrant_hybrid_search,
)
from searching.vector_similar_search import (  # noqa: E402
    pgvector_vector_search, pinecone_vector_search, qdrant_vector_search,
)

from paths import PDF_DIR  # noqa: E402

DATA_DIR = PDF_DIR
TOP_K = 5
REPEATS = 5                  # times each query is repeated for latency/consistency
MIN_TOP1_ACCURACY = 0.8      # share of queries whose top result is from the right document
MODES = ("vector", "bm25", "hybrid")
LATENCY_LIMIT_MS = {         # p95 search latency limit
    "pgvector": 100,         # local Docker
    "Qdrant": 100,           # local Docker
    "Pinecone": 1500,        # cloud: includes a network round trip
}

# (query, doc_id the answer should come from, kind). Matched by document, not
# version: versions of a document share most of their text, and choosing the
# right version is the job of the as-of-date filter (tested under filtering).
TEST_QUERIES = [
    # customer questions: favour semantic (vector) search
    ("How many days do I have to return an unused product?", "returns-refunds", "semantic"),
    ("Is there a fee if I send back an opened item?", "returns-refunds", "semantic"),
    ("What is the minimum order for free delivery?", "delivery-shipping", "semantic"),
    ("Can I cancel my order after it has been dispatched?", "payments-cancellation", "semantic"),
    ("How long do you keep my personal data?", "privacy-policy", "semantic"),
    ("When do my rewards points expire?", "loyalty-program", "semantic"),
    ("How long is the warranty on headphones?", "warranty", "semantic"),
    ("What is the maximum order value for cash on delivery?", "payments-cancellation", "semantic"),
    ("Up to what amount can a support agent approve a refund?", "support-sop", "semantic"),
    ("How old do I need to be to create an account?", "terms-of-service", "semantic"),
    # product names and terms: favour keyword (BM25) search
    ("Aero Buds Pro", "catalog-audio", "keyword"),
    ("BrewMate Kettle", "catalog-home-kitchen", "keyword"),
    ("Volt 65W GaN Charger", "catalog-mobile-accessories", "keyword"),
    ("Pulse Neckband", "catalog-audio", "keyword"),
    ("Express delivery", "delivery-shipping", "keyword"),
]


# --------------------------------------------------------------------------
# One adapter per database: connect, ingest, check what is stored, search.
# search() uses the functions in core/database/searching.
# --------------------------------------------------------------------------

class PgvectorStore:
    name = "pgvector"

    def connect(self):
        self.conn = pgvector_db.get_connection()
        pgvector_db.create_table(self.conn)

    def ingest(self, records):
        return pgvector_db.sync_records(self.conn, records)

    def stored(self, source_ids):
        """(chunk_ids with a dense vector, chunk_ids with BM25 terms)"""
        with self.conn.cursor() as cur:
            cur.execute("SELECT chunk_id FROM chunks WHERE source_id = ANY(%s)", (list(source_ids),))
            dense = {r[0] for r in cur.fetchall()}
            cur.execute(
                "SELECT c.chunk_id FROM chunks c WHERE c.source_id = ANY(%s) AND c.doc_len IS NOT NULL "
                "AND EXISTS (SELECT 1 FROM chunk_terms t WHERE t.chunk_id = c.chunk_id)",
                (list(source_ids),),
            )
            return dense, {r[0] for r in cur.fetchall()}

    def search(self, mode, query, vector, k=TOP_K, filters=None):
        if mode == "vector":
            return pgvector_vector_search(self.conn, vector, k, filters)
        if mode == "bm25":
            return pgvector_bm25_search(self.conn, query, k, filters)
        return pgvector_hybrid_search(self.conn, query, vector, k, filters)

    def close(self):
        self.conn.close()


class QdrantStore:
    name = "Qdrant"

    def connect(self):
        self.client = qdrant_db.get_client()
        qdrant_db.create_collection(self.client)

    def ingest(self, records):
        return qdrant_db.sync_records(self.client, records)

    def _ids(self, source_ids, extra=()):
        ids, offset = set(), None
        flt = models.Filter(must=[
            models.FieldCondition(key="source_id", match=models.MatchAny(any=list(source_ids))), *extra
        ])
        while True:
            points, offset = self.client.scroll(
                qdrant_db.COLLECTION, scroll_filter=flt, limit=1000, offset=offset,
                with_payload=False, with_vectors=False,
            )
            ids.update(str(p.id) for p in points)
            if offset is None:
                return ids

    def stored(self, source_ids):
        dense = self._ids(source_ids, [models.HasVectorCondition(has_vector="")])
        sparse = self._ids(source_ids, [models.HasVectorCondition(has_vector=qdrant_db.SPARSE)])
        return dense, sparse

    def search(self, mode, query, vector, k=TOP_K, filters=None):
        if mode == "vector":
            return qdrant_vector_search(self.client, vector, k, filters)
        if mode == "bm25":
            return qdrant_bm25_search(self.client, query, k, filters)
        return qdrant_hybrid_search(self.client, query, vector, k, filters)

    def close(self):
        self.client.close()


class PineconeStore:
    name = "Pinecone"

    def connect(self):
        self.index = pinecone_db.get_index()
        self.sparse_index = pinecone_db.get_sparse_index()

    def ingest(self, records):
        dense = pinecone_db.sync_records(self.index, records)
        sparse = pinecone_db.sync_sparse(self.sparse_index, records)
        return dense[0] + sparse[0], dense[1] + sparse[1]

    def stored(self, source_ids):
        return (set(pinecone_db._list_ids(self.index, source_ids)),
                set(pinecone_db._list_ids(self.sparse_index, source_ids)))

    def search(self, mode, query, vector, k=TOP_K, filters=None):
        if mode == "vector":
            return pinecone_vector_search(self.index, vector, k, filters)
        if mode == "bm25":
            return pinecone_bm25_search(self.sparse_index, query, k, filters)
        return pinecone_hybrid_search(self.index, self.sparse_index, query, vector, k, filters)

    def close(self):
        pass


# --------------------------------------------------------------------------
# Checks. Each returns (passed: bool, summary: str) and prints its details.
# --------------------------------------------------------------------------

def doc_id(result):
    return result.metadata.get("doc_id") or Path(str(result.metadata.get("source", ""))).stem


def check_data_loading(store, records):
    try:
        t0 = time.perf_counter()
        inserted, deleted = store.ingest(records)
        secs = time.perf_counter() - t0
    except Exception as e:
        print(f"    ingest raised {type(e).__name__}: {e}")
        return False, f"ingest error: {type(e).__name__}"

    expected = {r["id"] for r in records}
    dense, sparse = store.stored({r["metadata"]["source_id"] for r in records})
    print(f"    ingest: {inserted} inserted, {deleted} stale deleted ({secs:.1f}s)")
    problems = []
    for label, ids in (("dense vectors", dense), ("BM25 entries ", sparse)):
        missing, extra = expected - ids, ids - expected
        print(f"    {label}: {len(ids & expected)}/{len(expected)} chunks, "
              f"{len(missing)} missing, {len(extra)} unexpected")
        if missing or extra:
            problems.append(f"{label.strip()}: {len(missing)} missing, {len(extra)} unexpected")
    if problems:
        return False, "; ".join(problems)
    return True, f"{len(expected)}/{len(expected)} chunks with dense + BM25, no errors"


def check_query_results(store, mode, query_vectors):
    hits = {"semantic": [], "keyword": []}
    precisions = []
    for (query, expected_doc, kind), vec in zip(TEST_QUERIES, query_vectors):
        results = store.search(mode, query, vec)
        files = [doc_id(r) for r in results]
        top1 = bool(files) and files[0] == expected_doc
        precision = files.count(expected_doc) / TOP_K
        hits[kind].append(top1)
        precisions.append(precision)
        top_score = results[0].score if results else 0.0
        print(f"      [{'HIT ' if top1 else 'MISS'}] {kind[:3]} top1={files[0] if files else '-':<32} "
              f"score={top_score:.3f} P@{TOP_K}={precision:.1f} | {query[:52]}")
    all_hits = hits["semantic"] + hits["keyword"]
    accuracy = sum(all_hits) / len(all_hits)
    mean_p = statistics.mean(precisions)
    sem = f"{sum(hits['semantic'])}/{len(hits['semantic'])}"
    kw = f"{sum(hits['keyword'])}/{len(hits['keyword'])}"
    print(f"      top-1 accuracy {accuracy:.0%} (semantic {sem}, keyword {kw}), mean P@{TOP_K} {mean_p:.2f}")
    return accuracy >= MIN_TOP1_ACCURACY, f"top-1 {accuracy:.0%} (sem {sem}, kw {kw}), P@{TOP_K} {mean_p:.2f}"


def check_metadata_filtering(store, mode, query_vectors, records):
    query, vec = TEST_QUERIES[0][0], query_vectors[0]            # returns question
    sop_query, sop_vec = TEST_QUERIES[8][0], query_vectors[8]    # internal SOP question
    cases = [
        # (description, query, vector, filters, predicate every result must meet, must return results?)
        ("category = 'policy'", query, vec, {"category": "policy"},
         lambda m: m.get("category") == "policy", True),
        ("category = 'no-such-category'", query, vec, {"category": "no-such-category"},
         lambda m: False, False),
        # Filter to a document the query is NOT about: the filter must override relevance.
        ("doc_id = warranty (returns query)", query, vec, {"doc_id": "warranty"},
         lambda m: m.get("doc_id") == "warranty", True),
        # Access control: a customer's groups must never return internal chunks,
        # even for a question that is about an internal document.
        ("allowed in customer groups (SOP query)", sop_query, sop_vec, {"allowed": ["anyone"]},
         lambda m: "anyone" in (m.get("allowed") or []), True),
        # Version validity on 2025-06-01: only versions in effect that day.
        ("valid on 2025-06-01 (returns query)", query, vec,
         {"valid_from": {"lte": 20250601}, "valid_until": {"gt": 20250601}},
         lambda m: m.get("valid_from", 0) <= 20250601 < m.get("valid_until", 0), True),
    ]
    passed = 0
    for desc, q, v, filters, predicate, want_results in cases:
        results = store.search(mode, q, v, filters=filters)
        matching = sum(predicate(r.metadata) for r in results)
        ok = (len(results) > 0 and matching == len(results)) if want_results else len(results) == 0
        passed += ok
        print(f"      [{'PASS' if ok else 'FAIL'}] {desc}: {len(results)} results, {matching} match"
              + ("" if want_results else " (expected 0)"))
    return passed == len(cases), f"{passed}/{len(cases)} filter cases correct"


def check_latency_and_consistency(store, mode, query_vectors):
    store.search(mode, TEST_QUERIES[0][0], query_vectors[0])  # warm-up
    timings, inconsistent = [], []
    for (query, _, _), vec in zip(TEST_QUERIES, query_vectors):
        runs = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            results = store.search(mode, query, vec)
            timings.append((time.perf_counter() - t0) * 1000)
            runs.append([r.chunk_id for r in results])
        if any(r != runs[0] for r in runs[1:]):
            inconsistent.append(query)

    p50 = statistics.median(timings)
    p95 = statistics.quantiles(timings, n=20)[18]
    limit = LATENCY_LIMIT_MS[store.name]
    print(f"      latency over {len(timings)} searches: p50 {p50:.1f} ms, p95 {p95:.1f} ms, "
          f"max {max(timings):.1f} ms (limit p95 <= {limit} ms)")
    consistent = len(TEST_QUERIES) - len(inconsistent)
    print(f"      consistency: {consistent}/{len(TEST_QUERIES)} queries identical top-{TOP_K} over {REPEATS} repeats")
    for q in inconsistent:
        print(f"        differs: {q[:70]}")
    return (
        (p95 <= limit, f"p50 {p50:.1f} ms, p95 {p95:.1f} ms (limit {limit} ms)"),
        (not inconsistent, f"{consistent}/{len(TEST_QUERIES)} queries identical x{REPEATS}"),
    )


# --------------------------------------------------------------------------

MODE_CHECKS = ["Test query results", "Metadata filtering", "Query latency", "Result consistency"]


def evaluate(store, records, query_vectors):
    """Returns {"Data loading": (ok, summary), (check, mode): (ok, summary), ...}"""
    print(f"\n{'=' * 84}\n{store.name}\n{'=' * 84}")
    results = {}
    not_run = lambda reason: {(c, m): (False, f"not run ({reason})") for c in MODE_CHECKS for m in MODES}  # noqa: E731
    try:
        store.connect()
    except Exception as e:
        reason = f"cannot connect: {type(e).__name__}: {str(e).splitlines()[0][:70]}"
        print(f"  {reason}")
        return {"Data loading": (False, reason), **not_run("no connection")}

    try:
        print("  [1] Data loading")
        results["Data loading"] = check_data_loading(store, records)
        for mode in MODES:
            print(f"  --- {mode} search ---")
            print("    [2] Test query results")
            results[("Test query results", mode)] = check_query_results(store, mode, query_vectors)
            print("    [3] Metadata filtering")
            results[("Metadata filtering", mode)] = check_metadata_filtering(store, mode, query_vectors, records)
            print("    [4-5] Query latency and result consistency")
            lat, cons = check_latency_and_consistency(store, mode, query_vectors)
            results[("Query latency", mode)], results[("Result consistency", mode)] = lat, cons
    except Exception as e:
        reason = f"{type(e).__name__}: {str(e).splitlines()[0][:70]}"
        print(f"  check crashed: {reason}")
        results.setdefault("Data loading", (False, f"not run ({reason})"))
        for key, value in not_run(reason).items():
            results.setdefault(key, value)
    finally:
        try:
            store.close()
        except Exception:
            pass
    return results


def print_summary(all_results):
    print(f"\n{'=' * 84}\nSUMMARY  (GREEN = green light, RED = red flag)\n{'=' * 84}")
    print("\nData loading")
    for db, results in all_results.items():
        ok, summary = results["Data loading"]
        print(f"  {'GREEN' if ok else 'RED  '}  {db:<9}        {summary}")
    for check in MODE_CHECKS:
        print(f"\n{check}")
        for db, results in all_results.items():
            for mode in MODES:
                ok, summary = results[(check, mode)]
                print(f"  {'GREEN' if ok else 'RED  '}  {db:<9} {mode:<7}{summary}")

    print(f"\n{'-' * 84}")
    total = 1 + len(MODE_CHECKS) * len(MODES)
    for db, results in all_results.items():
        passed = sum(ok for ok, _ in results.values())
        per_mode = ", ".join(
            f"{m} {sum(results[(c, m)][0] for c in MODE_CHECKS)}/{len(MODE_CHECKS)}" for m in MODES
        )
        print(f"  {db:<9} {passed}/{total} green  (loading {'1' if results['Data loading'][0] else '0'}/1, {per_mode})")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Quality checks for the vector store(s).")
    parser.add_argument("--all-stores", action="store_true",
                        help="Also check pgvector and Pinecone (default: Qdrant only).")
    args = parser.parse_args()

    records = load_records(DATA_DIR)

    t0 = time.perf_counter()
    query_vectors = embed_texts([q for q, _, _ in TEST_QUERIES], input_type="search_query")
    print(f"Embedded {len(TEST_QUERIES)} test queries in {(time.perf_counter() - t0) * 1000:.0f} ms "
          f"(one Cohere call, reused for every database and mode)")

    all_results = {}
    stores = (PgvectorStore(), QdrantStore(), PineconeStore()) if args.all_stores else (QdrantStore(),)
    for store in stores:
        all_results[store.name] = evaluate(store, records, query_vectors)

    print_summary(all_results)
    all_green = all(ok for results in all_results.values() for ok, _ in results.values())
    sys.exit(0 if all_green else 1)


if __name__ == "__main__":
    main()
