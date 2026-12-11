"""Self-RAG driver: runs ragsys.run_self_rag_loop (draft -> judge -> decide) on

1. the `self_rag_retry` cases from advanced_rag_cases.jsonl: customer questions
   phrased without the documents' vocabulary, so the first retrieval may miss, and
2. a few curated eval items, to show the loop on ordinary answer and refuse
   questions too.

Each item runs as its user on its as-of date. The judge uses the judge role
(Cohere by default); the answers use the answer role (see llm.py).

Prints the full attempt trace per item.

Usage:
    python self_rag.py               # live LLM judge: it can trigger retries
    python self_rag.py --dry-run     # heuristic judge: free, but never retries
"""
import argparse
from pathlib import Path
import json

from common import ARTIFACT_DIR, read_jsonl
from judge import llm_judge
from ragsys import run_self_rag_loop


def load_bundle(artifact_dir, eval_sample_size=4):
    cases = [c for c in read_jsonl(artifact_dir / "advanced_rag_cases.jsonl") if c["case_type"] == "self_rag_retry"]
    eval_items = [i for i in read_jsonl(artifact_dir / "eval_items_curated.jsonl")
                  if i["expected_behavior"] in {"answer", "refuse"}][:eval_sample_size]

    bundle = [{
        "id": case["case_id"],
        "query": case["user_query"],
        "injected_docs": case.get("injected_docs") or [],
        "required_ids": [ev["chunk_id"] for ev in case.get("trusted_evidence", [])],
        "expected_behavior": case["expected_behavior"],
        "user": case.get("user", "customer"),
        "as_of": case.get("as_of"),
    } for case in cases]
    bundle += [{
        "id": item["query_id"],
        "query": item["user_query"],
        "injected_docs": [],
        "required_ids": item.get("required_citations") or item.get("gold_evidence") or [],
        "expected_behavior": item["expected_behavior"],
        "user": item["user"],
        "as_of": item["as_of"],
    } for item in eval_items]
    return bundle


def main():
    parser = argparse.ArgumentParser(description="Run the Self-RAG loop on retry cases and eval items.")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--eval-sample-size", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true",
                        help="Use the offline heuristic judge. It cannot score relevance, so no retry fires.")
    args = parser.parse_args()

    judge = None if args.dry_run else llm_judge
    print(f"judge: {'heuristic (offline, cannot score relevance)' if args.dry_run else 'llm_judge (live)'}\n")

    for entry in load_bundle(args.artifact_dir, args.eval_sample_size):
        history = run_self_rag_loop(
            query=entry["query"],
            injected_docs=entry["injected_docs"],
            required_ids=entry["required_ids"],
            expected_behavior=entry["expected_behavior"],
            judge=judge,
            user=entry["user"],
            as_of=entry["as_of"],
        )
        final = history[-1]
        retrieved_first = {c["chunk_id"] for c in history[0]["result"]["retrieved_chunks"]}
        retrieved_final = {c["chunk_id"] for c in final["result"]["retrieved_chunks"]}
        required = set(entry["required_ids"])
        print(json.dumps({
            "id": entry["id"],
            "query": entry["query"],
            "expected_behavior": entry["expected_behavior"],
            "attempts": len(history),
            "final_decision": final["decision"]["decision"],
            "final_reason": final["decision"]["reason"],
            "final_citations": final["citations"],
            # Reported, never acted on: an item can miss the answer key while the
            # judge rates the answer fully relevant, and the reverse.
            "answer_key_retrieved_first_attempt": bool(required & retrieved_first) if required else None,
            "answer_key_retrieved_final": bool(required & retrieved_final) if required else None,
            "relevance": final["judgement"].get("relevance"),
            "trace": [{k: v for k, v in attempt.items() if k != "result"} for attempt in history],
        }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
