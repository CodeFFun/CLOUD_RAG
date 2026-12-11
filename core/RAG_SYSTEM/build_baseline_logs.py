"""Synthetic baseline run logs, for monitoring.py.

Writes generated_eval_artifacts/baseline_run_logs.jsonl in the 15-field Run Log
shape ragsys.build_run_log produces, one row per curated eval item, so the
query_ids match the eval set. Deterministic and offline: the metrics are ideal
by construction, which gives monitoring a clean reference to compare a live
run (evaluate.py --run) against.

Every row is the ideal outcome: answerable questions answer with the expected
fact and cite the source version; REFUSE and unanswerable questions refuse.
Latency and cost are placeholders (no live measurement exists for the
OpenRouter answer model yet): replace this baseline with a real run once one exists.

Usage:
    python build_baseline_logs.py
"""
import argparse
from pathlib import Path

from common import ARTIFACT_DIR, read_jsonl, stable_id, write_jsonl

BASELINE_PIPELINE_VERSION = "ragsys_mycompany_cs_baseline_v1"


def build_log(index, item):
    evidence = item.get("gold_evidence") or []
    required = item.get("required_citations") or []
    answering = item.get("expected_behavior") == "answer"
    citations = required if answering else []
    return {
        "run_id": stable_id("baseline_run", item["query_id"]),
        "query_id": item["query_id"],
        "pipeline_version": BASELINE_PIPELINE_VERSION,
        "retrieval_config": {
            "retriever": "qdrant_hybrid",
            "n_results": 10,
            "rerank_top_n": 5,
            "token_budget": 6000,
            "expand": True,
            "answer_llm": "openrouter/openai/gpt-6-luna",
        },
        "retrieved_candidates": [
            {"chunk_id": chunk_id, "score": round(0.0328 - i * 0.0006, 4),
             "rerank_score": round(0.95 - i * 0.04, 4), "source": "not_recorded",
             "section": "not_recorded", "title": "not_recorded"}
            for i, chunk_id in enumerate(evidence[:5])
        ],
        "final_chunks": evidence[:5],
        "answer": item.get("expected") if answering else "I'm sorry, I don't have information about that in our documents.",
        "user": item.get("user"),
        "as_of": item.get("as_of"),
        "type": item.get("type"),
        "cited_versions": [item["source_version"]] if answering and item.get("source_version") else [],
        "outcome": "correct",
        "observed_behavior": "answer" if answering else "refuse",
        "citations": citations,
        "dropped_citations": [],
        "metrics": {
            "retrieval_recall_at_5": 1.0 if evidence else None,
            "citation_precision": 1.0 if citations else None,
            "citation_recall": 1.0 if citations else None,
            "answerability_correct": True,
            "outcome": "correct",
            # Rows that cite nothing (correct refusals and clarifications) get
            # None, not a low score: they make no claims to be unfaithful about.
            "faithfulness_score": (4 if index % 3 == 0 else 5) if citations else None,
        },
        "latency_ms": 11000 + index * 150,
        "input_tokens": 1200 + len(evidence) * 600,
        "output_tokens": max(80, len((item.get("reference_answer") or "").split()) * 2),
        "estimated_cost_usd": round(0.0006 + index * 0.00001, 6),
        "judgement": None,
        "expected_behavior": item.get("expected_behavior"),
        "notes": "Synthetic baseline: deterministic, no API calls, ideal metrics by design.",
    }


def build_baseline_run_logs(curated_items, limit=None):
    return [build_log(i + 1, item) for i, item in enumerate(curated_items[:limit])]


def main():
    parser = argparse.ArgumentParser(description="Write synthetic baseline run logs for monitoring.")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--limit", type=int, default=None, help="Rows to emit (default: every eval item).")
    args = parser.parse_args()

    rows = build_baseline_run_logs(read_jsonl(args.artifact_dir / "eval_items_curated.jsonl"), args.limit)
    output_path = args.artifact_dir / "baseline_run_logs.jsonl"
    write_jsonl(output_path, rows)
    print(f"Wrote {len(rows)} baseline run logs to {output_path}")


if __name__ == "__main__":
    main()
