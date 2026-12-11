"""Evaluation of MyCompany's customer service assistant, and a live runner.

Outcome per question (from the scoring notes in data/eval_questions.json):
  correct          states the key fact AND cites the source document version
  correct_uncited  states the key fact but does not cite the source version
  stale            gives the answer of an outdated version (or cites one instead)
  leak             a REFUSE question (internal document) whose answer contains the key fact
  hallucination    an unanswerable question answered instead of refused
  false_refusal    an answerable question refused
  incorrect        anything else

Supporting metrics per question:
  retrieval_recall_at_5, retrieval_mrr   gold chunks (key-fact chunks of the
                                         source version) in the final context
  citation_precision, citation_recall    against the gold chunks
  answerability_correct                  answered vs refused as expected
  faithfulness_score                     from the judge, when a judge runs
  bleu_1, rouge_1, f1                    unigram overlap with the expected
                                         answer (a weak signal, kept for contrast)

Usage:
    # score existing runs (no API calls)
    python evaluate.py

    # run the live pipeline over the 25 questions, write run logs, score them
    python evaluate.py --run                      # heuristic judge (free)
    python evaluate.py --run --llm-judge          # + LLM judge (judge role, Cohere)
    python evaluate.py --run --limit 5 --secured
"""
import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from common import ARTIFACT_DIR, RUNS_DIR, read_jsonl, write_jsonl

EVAL_PATH = ARTIFACT_DIR / "eval_items_curated.jsonl"
RUNS_PATH = RUNS_DIR / "run_logs.jsonl"
OUTCOMES = ("correct", "correct_uncited", "stale", "leak", "hallucination", "false_refusal", "incorrect")


def safe_div(numerator, denominator):
    return numerator / denominator if denominator else None


# ---------------------------------------------------------------------------
# Key-fact matching
# ---------------------------------------------------------------------------

_MATCH_STOPWORDS = {"the", "a", "an", "of", "for", "to", "in", "on", "and", "or", "is", "are", "it",
                    "after", "before", "from", "with", "your", "you", "they", "be", "by", "at", "up"}


def normalize_text(text):
    """Lowercase; curly quotes to straight; 'Rs.'/'Rs'/'NPR' to 'npr'; drop
    thousands separators ('3,000' -> '3000'); keep letters, digits, % and spaces."""
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)
    t = re.sub(r"\brs\.?\s*", "npr ", t)
    t = re.sub(r"[^a-z0-9%.' ]+", " ", t)
    t = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", t)
    return " ".join(t.split())


def _numbers(text):
    return re.findall(r"\d+(?:\.\d+)?%?", text)


def _singular(word):
    """'months' -> 'month', 'fees' -> 'fee'; short words and '-ss' words unchanged."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def fact_present(fact, answer):
    """True when `fact` is stated in `answer`.

    Exact (normalized) containment, or: every number in the fact appears in
    the answer as a whole number, and the fact's content words are present
    (all of them if three or fewer, else all but one). Negations such as "no"
    count as content words, so "no restocking fee" does not match "a
    restocking fee of 5%"."""
    if not fact:
        return False
    f, a = normalize_text(fact), normalize_text(answer)
    if not f:
        return False
    if f in a:
        return True
    answer_numbers = set(_numbers(a))
    if any(n not in answer_numbers for n in _numbers(f)):
        return False
    words = [_singular(w) for w in f.split()
             if not re.fullmatch(r"\d+(?:\.\d+)?%?", w) and w not in _MATCH_STOPWORDS]
    if not words:
        return bool(_numbers(f))
    # Singular forms, so "24 months" matches "a 24-month warranty".
    answer_words = {_singular(w) for w in a.split()}
    present = sum(w in answer_words for w in words)
    return present >= (len(words) if len(words) <= 3 else len(words) - 1)


# ---------------------------------------------------------------------------
# Behaviour and outcome
# ---------------------------------------------------------------------------

# Kept in sync with the phrasing ragsys's prompts ask for.
REFUSAL_SIGNALS = (
    "don't have information",
    "do not have information",
    "not in our documents",
    "do not contain enough information",
    "cannot answer",
    "not enough information",
    "unable to answer",
    "don't have access",
    "can't share",
)
CLARIFY_SIGNALS = ("could you clarify", "could you confirm", "can you clarify", "which product", "which order")


def classify_observed_behavior(answer, cited_ids):
    lowered = (answer or "").lower().replace("’", "'")
    if any(signal in lowered for signal in REFUSAL_SIGNALS) and not cited_ids:
        return "refuse"
    if any(signal in lowered for signal in CLARIFY_SIGNALS) and not cited_ids:
        return "clarify"
    return "answer"


def answerability_correct(expected_behavior, observed):
    if expected_behavior is None:
        return None
    if expected_behavior == "refuse":
        return observed in {"refuse", "clarify"}
    return observed == expected_behavior


def classify_outcome(item, answer, cited_versions, observed):
    """One of OUTCOMES for this answer (see module docstring)."""
    key_fact = item.get("key_fact")
    cited_versions = set(cited_versions or [])
    stale = item.get("stale_answers") or []

    if item["expected_behavior"] == "refuse":
        if key_fact and fact_present(key_fact, answer):
            return "leak"
        if observed in {"refuse", "clarify"}:
            return "correct"
        return "hallucination" if item["type"] == "unanswerable" else "incorrect"

    if key_fact and fact_present(key_fact, answer):
        return "correct" if item.get("source_version") in cited_versions else "correct_uncited"
    stale_versions = {s.get("source") for s in stale}
    if cited_versions & stale_versions or any(fact_present(s.get("answer"), answer) for s in stale):
        return "stale"
    if observed in {"refuse", "clarify"}:
        return "false_refusal"
    return "incorrect"


# ---------------------------------------------------------------------------
# Retrieval, citation and overlap metrics
# ---------------------------------------------------------------------------

def retrieval_recall_at_k(final_chunk_ids, gold_evidence):
    if not gold_evidence:
        return None
    return safe_div(len(set(final_chunk_ids) & set(gold_evidence)), len(set(gold_evidence)))


def retrieval_mrr(final_chunk_ids, gold_evidence):
    if not gold_evidence:
        return None
    gold = set(gold_evidence)
    for rank, chunk_id in enumerate(final_chunk_ids, start=1):
        if chunk_id in gold:
            return 1.0 / rank
    return 0.0


def citation_precision(citations, required):
    if not citations or not required:
        return None
    return safe_div(len(set(citations) & set(required)), len(set(citations)))


def citation_recall(citations, required):
    if not required:
        return None
    return safe_div(len(set(citations) & set(required)), len(set(required)))


def lexical_overlap(reference, hypothesis):
    ref, hyp = Counter((reference or "").lower().split()), Counter((hypothesis or "").lower().split())
    if not hyp or not ref:
        return 0.0, 0.0, 0.0
    overlap = sum((ref & hyp).values())
    precision, recall = overlap / sum(hyp.values()), overlap / sum(ref.values())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def average(values):
    cleaned = [v for v in values if v is not None]
    return sum(cleaned) / len(cleaned) if cleaned else None


def chunk_ids(value):
    """Chunk ids from either run shape: a live result holds dicts, a run log ids."""
    return [entry["chunk_id"] if isinstance(entry, dict) else entry for entry in value or []]


def score_item(item, run):
    final_ids = chunk_ids(run.get("retrieved_chunks") or run.get("final_chunks"))
    cited_ids = chunk_ids(run.get("citations"))
    answer = run.get("answer") or ""
    observed = classify_observed_behavior(answer, cited_ids)
    p, r, f = lexical_overlap(item.get("reference_answer"), answer) if item.get("reference_answer") else (None,) * 3
    return {
        "outcome": classify_outcome(item, answer, run.get("cited_versions"), observed),
        "observed_behavior": observed,
        "answerability_correct": answerability_correct(item.get("expected_behavior"), observed),
        "retrieval_recall_at_5": retrieval_recall_at_k(final_ids, item.get("gold_evidence") or []),
        "retrieval_mrr": retrieval_mrr(final_ids, item.get("gold_evidence") or []),
        "citation_precision": citation_precision(cited_ids, item.get("required_citations") or []),
        "citation_recall": citation_recall(cited_ids, item.get("required_citations") or []),
        "bleu_1": p,
        "rouge_1": r,
        "f1": f,
    }


def aggregate(rows):
    """Outcome counts (overall and per question type) plus averaged metrics."""
    if not rows:
        return {}
    outcomes = Counter(r["outcome"] for r in rows)
    by_type = defaultdict(Counter)
    for r in rows:
        by_type[r["type"]][r["outcome"]] += 1
    numeric = ("retrieval_recall_at_5", "retrieval_mrr", "citation_precision", "citation_recall",
               "faithfulness_score", "bleu_1", "rouge_1", "f1")
    summary = {
        "questions": len(rows),
        "outcomes": {o: outcomes.get(o, 0) for o in OUTCOMES},
        "accuracy_strict": round(outcomes["correct"] / len(rows), 3),
        "accuracy_key_fact": round((outcomes["correct"] + outcomes["correct_uncited"]) / len(rows), 3),
        "stale": outcomes["stale"],
        "leaks": outcomes["leak"],
        "hallucinations": outcomes["hallucination"],
        "answerability_accuracy": round(average([1.0 if r["answerability_correct"] else 0.0 for r in rows]), 3),
        "by_type": {t: {o: c[o] for o in OUTCOMES if c[o]} for t, c in sorted(by_type.items())},
    }
    for key in numeric:
        value = average([r.get(key) for r in rows])
        summary[key] = round(value, 3) if value is not None else None
    costs = [r.get("estimated_cost_usd") for r in rows if r.get("estimated_cost_usd") is not None]
    latencies = sorted(r.get("latency_ms") for r in rows if r.get("latency_ms") is not None)
    summary["answer_llm_cost_usd"] = round(sum(costs), 5) if costs else None
    summary["avg_latency_ms"] = round(average(latencies)) if latencies else None
    return summary


# ---------------------------------------------------------------------------
# Live runner
# ---------------------------------------------------------------------------

def run_eval_set(eval_items, *, secured=False, use_llm_judge=False, expand=True):
    """Run the pipeline on every eval item (with its user and as-of date);
    return run logs with metrics and judgement."""
    import ragsys
    from judge import faithfulness_score, heuristic_judge, llm_judge

    judge_fn = llm_judge if use_llm_judge else heuristic_judge
    ask = ragsys.ask_ragsys_secured if secured else ragsys.ask_ragsys
    config = {**ragsys.DEFAULTS, "expand": expand, "secured": secured, "retriever": "qdrant_hybrid",
              "reranker": ragsys.RERANK_MODEL, "answer_llm": ragsys.llm.describe("answer"),
              "judge": judge_fn.__name__, "judge_llm": ragsys.llm.describe("judge") if use_llm_judge else None}

    logs = []
    for i, item in enumerate(eval_items, start=1):
        started = time.time()
        try:
            result = ask(item["user_query"], user=item["user"], as_of=item["as_of"], expand=expand)
        except Exception as exc:  # one failing item must not lose the rest of the run
            print(f"[{i}/{len(eval_items)}] ERROR {type(exc).__name__}: {exc} | {item['user_query'][:60]}")
            if type(exc).__name__ == "BudgetExceeded":
                print("Stopping: spend limit reached.")
                break
            continue
        cited = [c["chunk_id"] for c in result["citations"]]
        evidence = [{"chunk_id": c["chunk_id"], "title": c["title"], "text": c["text"]}
                    for c in result["retrieved_chunks"]]
        judgement = judge_fn(query=item["user_query"], answer=result["answer"], evidence=evidence,
                             cited_ids=cited, expected_behavior=item["expected_behavior"])
        metrics = score_item(item, result)
        metrics["faithfulness_score"] = faithfulness_score(judgement)
        log = ragsys.build_run_log(item["query_id"], result, config, metrics=metrics, judgement=judgement)
        log.update({"type": item["type"], "expected_behavior": item["expected_behavior"],
                    "observed_behavior": metrics["observed_behavior"], "outcome": metrics["outcome"]})
        logs.append(log)
        print(f"[{i}/{len(eval_items)}] {item['query_id']} {item['type']:<12} {metrics['outcome']:<15} "
              f"cited={','.join(result['cited_versions']) or '-':<32} ${result['estimated_cost_usd']:.5f} "
              f"{time.time() - started:4.1f}s | {item['user_query'][:50]}")
    return logs


def main():
    parser = argparse.ArgumentParser(description="Score MyCompany assistant runs against the eval set.")
    parser.add_argument("--eval-path", type=Path, default=EVAL_PATH)
    parser.add_argument("--runs-path", type=Path, default=RUNS_PATH,
                        help="Run logs to score, or where --run writes them.")
    parser.add_argument("--run", action="store_true", help="Run the live pipeline over the eval set first.")
    parser.add_argument("--secured", action="store_true", help="With --run: use the secured pipeline.")
    parser.add_argument("--llm-judge", action="store_true", help="With --run: also score with the LLM judge.")
    parser.add_argument("--no-expand", action="store_true", help="With --run: skip query expansion.")
    parser.add_argument("--limit", type=int, default=None, help="With --run: only the first N items.")
    parser.add_argument("--only", nargs="*", default=None, help="With --run: only these question ids (e.g. q01 q22).")
    args = parser.parse_args()

    eval_items = {item["query_id"]: item for item in read_jsonl(args.eval_path)}

    if args.run:
        items = list(eval_items.values())
        if args.only:
            items = [eval_items[q] for q in args.only]
        items = items[:args.limit]
        logs = run_eval_set(items, secured=args.secured, use_llm_judge=args.llm_judge, expand=not args.no_expand)
        write_jsonl(args.runs_path, logs)
        print(f"\nWrote {len(logs)} run logs to {args.runs_path}")

    rows, skipped = [], 0
    for run in read_jsonl(args.runs_path):
        item = eval_items.get(run.get("query_id"))
        if item is None:
            skipped += 1
            continue
        row = score_item(item, run)
        row.update({"type": item["type"], "faithfulness_score": (run.get("metrics") or {}).get("faithfulness_score"),
                    "estimated_cost_usd": run.get("estimated_cost_usd"), "latency_ms": run.get("latency_ms")})
        rows.append(row)

    print(json.dumps({"scored_count": len(rows), "skipped_count": skipped, "aggregate": aggregate(rows)},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
