"""Score the MyCompany assistant's runs with the RAGAS and DeepEval libraries.

Complements the hand-written metrics in evaluate.py and judge.py with the two
most widely used RAG evaluation libraries, so results can be compared with
other systems and with our own judge.

Input: the run logs written by `evaluate.py --run` (answer + the chunk ids sent
to the LLM) and the curated eval set (question + reference answer). The
pipeline is not re-run: only the libraries' judge calls cost anything.
Only items whose expected behaviour is "answer" are scored: refusals and
clarifying questions have no context or reference for these metrics to use.

Judge model: the judge role in llm.py (JUDGE_PROVIDER / JUDGE_MODEL, Cohere
Command R by default). For Cohere both libraries talk to Cohere's
OpenAI-compatible endpoint. The answer model (OpenRouter) is never used here. Calls run one at a time to stay inside trial-key rate limits.

Metrics:
  RAGAS 0.4      faithfulness, answer_relevancy, context_precision (with
                 reference), context_recall
  DeepEval 4.x   faithfulness, answer_relevancy, contextual_precision,
                 contextual_recall, contextual_relevancy
All scores are 0-1, higher is better.

Usage:
    python library_evals.py --limit 3                 # quick check: 3 items, both libraries
    python library_evals.py --framework ragas
    python library_evals.py --framework deepeval
    python library_evals.py                           # all answerable items, both libraries

Cost: roughly 8-12 judge calls per item for RAGAS and 10-15 for DeepEval.
"""
import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")   # no usage data sent to DeepEval
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")           # no usage data sent to RAGAS

import llm  # noqa: E402
from common import ARTIFACT_DIR, RUNS_DIR, load_corpus, read_jsonl, write_jsonl  # noqa: E402

RUNS_PATH = RUNS_DIR / "run_logs.jsonl"
OUTPUT_PATH = RUNS_DIR / "library_eval_results.jsonl"
EMBED_MODEL = "embed-v4.0"   # same model the chunks were embedded with


# ---------------------------------------------------------------------------
# Samples: one per answerable eval item that has a run
# ---------------------------------------------------------------------------

def load_samples(runs_path=RUNS_PATH, limit=None):
    corpus = load_corpus()
    items = {i["query_id"]: i for i in read_jsonl(ARTIFACT_DIR / "eval_items_curated.jsonl")}
    samples = []
    for run in read_jsonl(runs_path):
        item = items.get(run["query_id"])
        if not item or item["expected_behavior"] != "answer":
            continue
        samples.append({
            "query_id": run["query_id"],
            "question": item["user_query"],
            "answer": run["answer"],
            "contexts": [corpus[cid]["text"] for cid in run["final_chunks"] if cid in corpus],
            "reference": item["expected"],
            # our own metrics, for the side-by-side comparison
            "ours": {
                "outcome": run.get("outcome") or run["metrics"].get("outcome"),
                "retrieval_recall_at_5": run["metrics"].get("retrieval_recall_at_5"),
                "citation_recall": run["metrics"].get("citation_recall"),
                "faithfulness_score": run["metrics"].get("faithfulness_score"),
            },
        })
    return samples[:limit]


# ---------------------------------------------------------------------------
# RAGAS
# ---------------------------------------------------------------------------

def make_ragas_metrics():
    from ragas.embeddings.base import embedding_factory
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness,
    )
    client = llm.openai_compatible_client(role="judge", async_client=True)
    judge = llm_factory(llm.default_model("judge"), provider="openai", client=client)
    embeddings = embedding_factory("openai", model=EMBED_MODEL, client=client, interface="modern")
    return {
        "faithfulness": (Faithfulness(llm=judge), ("question", "answer", "contexts")),
        "answer_relevancy": (AnswerRelevancy(llm=judge, embeddings=embeddings), ("question", "answer")),
        "context_precision": (ContextPrecisionWithReference(llm=judge), ("question", "reference", "contexts")),
        "context_recall": (ContextRecall(llm=judge), ("question", "contexts", "reference")),
    }


_RAGAS_ARGS = {"question": "user_input", "answer": "response", "contexts": "retrieved_contexts",
               "reference": "reference"}


async def _ragas_score(metrics, sample):
    scores = {}
    for name, (metric, fields) in metrics.items():
        kwargs = {_RAGAS_ARGS[f]: sample[f] for f in fields}
        try:
            result = await metric.ascore(**kwargs)
            scores[name] = float(result.value) if result.value is not None else None
        except Exception as exc:  # one failing metric must not lose the rest
            scores[name] = None
            print(f"    ragas {name} failed: {type(exc).__name__}: {str(exc)[:160]}")
    return scores


def run_ragas(samples):
    metrics = make_ragas_metrics()

    async def run_all():
        out = []
        for i, sample in enumerate(samples, start=1):
            started = time.time()
            scores = await _ragas_score(metrics, sample)
            print(f"  [ragas {i}/{len(samples)}] {_fmt_scores(scores)} {time.time() - started:5.1f}s | "
                  f"{sample['question'][:50]}")
            out.append(scores)
        return out

    return asyncio.run(run_all())


# ---------------------------------------------------------------------------
# DeepEval
# ---------------------------------------------------------------------------

def make_deepeval_model():
    from deepeval.models import DeepEvalBaseLLM

    class ConfiguredLLM(DeepEvalBaseLLM):
        """DeepEval judge backed by the provider configured in llm.py.

        DeepEval passes a pydantic `schema` when it needs structured output;
        it is requested as a JSON schema and validated, falling back to plain
        JSON mode if the provider rejects the schema."""

        def __init__(self):
            self.client = llm.openai_compatible_client(role="judge")
            self.async_client = llm.openai_compatible_client(role="judge", async_client=True)
            self.model_name = llm.default_model("judge")

        def load_model(self):
            return self.client

        def get_model_name(self):
            return llm.describe("judge")

        @staticmethod
        def _format(schema):
            if schema is None:
                return None
            return {"type": "json_schema", "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()}}

        @staticmethod
        def _parse(text, schema):
            return schema.model_validate_json(text) if schema is not None else text

        def generate(self, prompt, schema=None, **kwargs):
            messages = [{"role": "user", "content": prompt}]
            try:
                resp = self.client.chat.completions.create(
                    model=self.model_name, messages=messages, temperature=0,
                    **({"response_format": self._format(schema)} if schema else {}))
            except Exception:
                if schema is None:
                    raise
                resp = self.client.chat.completions.create(
                    model=self.model_name, messages=messages, temperature=0,
                    response_format={"type": "json_object"})
            return self._parse(resp.choices[0].message.content or "", schema)

        async def a_generate(self, prompt, schema=None, **kwargs):
            messages = [{"role": "user", "content": prompt}]
            try:
                resp = await self.async_client.chat.completions.create(
                    model=self.model_name, messages=messages, temperature=0,
                    **({"response_format": self._format(schema)} if schema else {}))
            except Exception:
                if schema is None:
                    raise
                resp = await self.async_client.chat.completions.create(
                    model=self.model_name, messages=messages, temperature=0,
                    response_format={"type": "json_object"})
            return self._parse(resp.choices[0].message.content or "", schema)

    return ConfiguredLLM()


def make_deepeval_metrics():
    from deepeval.metrics import (
        AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
        ContextualRelevancyMetric, FaithfulnessMetric,
    )
    model = make_deepeval_model()
    # async_mode=False: one call at a time, to stay inside trial-key rate limits.
    common = {"model": model, "async_mode": False, "include_reason": False}
    return {
        "faithfulness": FaithfulnessMetric(**common),
        "answer_relevancy": AnswerRelevancyMetric(**common),
        "contextual_precision": ContextualPrecisionMetric(**common),
        "contextual_recall": ContextualRecallMetric(**common),
        "contextual_relevancy": ContextualRelevancyMetric(**common),
    }


def run_deepeval(samples):
    from deepeval.test_case import LLMTestCase

    metrics = make_deepeval_metrics()
    out = []
    for i, sample in enumerate(samples, start=1):
        started = time.time()
        case = LLMTestCase(input=sample["question"], actual_output=sample["answer"],
                           expected_output=sample["reference"], retrieval_context=sample["contexts"])
        scores = {}
        for name, metric in metrics.items():
            try:
                metric.measure(case)
                scores[name] = float(metric.score) if metric.score is not None else None
            except Exception as exc:
                scores[name] = None
                print(f"    deepeval {name} failed: {type(exc).__name__}: {str(exc)[:160]}")
        print(f"  [deepeval {i}/{len(samples)}] {_fmt_scores(scores)} {time.time() - started:5.1f}s | "
              f"{sample['question'][:50]}")
        out.append(scores)
    return out


# ---------------------------------------------------------------------------

def _fmt_scores(scores):
    return " ".join(f"{k[:12]}={'  - ' if v is None else f'{v:.2f}'}" for k, v in scores.items())


def _mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 3) if values else None


def summarize(rows, framework):
    keys = sorted({k for r in rows for k in (r.get(framework) or {})})
    return {k: _mean([(r.get(framework) or {}).get(k) for r in rows]) for k in keys}


def main():
    parser = argparse.ArgumentParser(description="Score RAGSys runs with RAGAS and DeepEval.")
    parser.add_argument("--framework", choices=["ragas", "deepeval", "both"], default="both")
    parser.add_argument("--runs-path", type=Path, default=RUNS_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N answerable items.")
    args = parser.parse_args()

    samples = load_samples(args.runs_path, args.limit)
    if not samples:
        sys.exit(f"No answerable runs found in {args.runs_path}. Run `python evaluate.py --run` first.")
    print(f"Scoring {len(samples)} answerable runs with judge {llm.describe('judge')}\n")

    rows = [{"query_id": s["query_id"], "question": s["question"], "ours": s["ours"]} for s in samples]
    if args.framework in ("ragas", "both"):
        for row, scores in zip(rows, run_ragas(samples)):
            row["ragas"] = scores
    if args.framework in ("deepeval", "both"):
        for row, scores in zip(rows, run_deepeval(samples)):
            row["deepeval"] = scores

    write_jsonl(args.output, rows)
    summary = {"items": len(rows), "judge": llm.describe("judge")}
    for framework in ("ragas", "deepeval"):
        if any(framework in r for r in rows):
            summary[framework] = summarize(rows, framework)
    summary["ours"] = {
        "correct": sum(r["ours"]["outcome"] == "correct" for r in rows),
        "retrieval_recall_at_5": _mean([r["ours"]["retrieval_recall_at_5"] for r in rows]),
        "citation_recall": _mean([r["ours"]["citation_recall"] for r in rows]),
        "faithfulness_score_1_to_5": _mean([r["ours"]["faithfulness_score"] for r in rows]),
    }
    print(f"\nWrote per-item scores to {args.output}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
