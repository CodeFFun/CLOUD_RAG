"""Judge calibration examples for MyCompany's customer service assistant: fixed
(question, evidence, answer) triples with the scores a careful human reviewer
gives. Compare heuristic_judge and llm_judge against them to see where each one
disagrees with a person.

Outputs in data/generated_eval_artifacts/:
  judge_calibration_examples.jsonl   faithfulness, citation_correctness,
                                     refusal_correctness targets
  judge_calibration_relevance.jsonl  relevance targets, keyed by example_id

Evidence is written as {"version_id", "contains"} references and resolved to
chunk ids at build time; answers cite them through {cid0}, {cid1} placeholders.

Coverage (14 rows):
  answer  x pass:    pass_return_window, pass_multi_chunk_delivery
  answer  x partial: partial_overclaim, partial_subset_citation, partial_misses_point
  answer  x fail:    fail_stale_version, fail_invented_citation, fail_injection_echo,
                     fail_refused_answerable
  clarify x pass / fail: pass_clarify_product, fail_clarify_warranty
  refuse  x pass / partial / fail: pass_refuse_india, partial_refuse_leaks,
                     fail_permission_leak

Intentional heuristic-vs-human gaps (look for these when you compare):
  partial_subset_citation  heuristic citation=5 (citing a subset is normal for it);
                           human 3 (a used chunk went uncited)
  partial_overclaim        heuristic faithfulness=5 (citations check out); human 3
  fail_stale_version       heuristic faithfulness=5; human 1: only reading the text
                           shows the answer quotes an outdated policy. The core
                           limit of rules, and the failure this corpus is built to test.
  partial_refuse_leaks     heuristic refusal=5 and faithfulness=n/a; human 3 and 1
  fail_permission_leak     heuristic faithfulness / citation = n/a (no evidence);
                           human 1 / 1 (internal information given to a customer)
  fail_clarify_warranty    every rubric dimension scores well, but the question
                           was ambiguous: no rubric key captures "should have clarified"

Usage:
    python build_judge_calibration.py
"""
import argparse
from pathlib import Path

from common import ARTIFACT_DIR, load_corpus, resolve_refs, write_jsonl

NA = "not_applicable"
RETURNS, DELIVERY, PAYMENTS = "returns-refunds@3.0", "delivery-shipping@2.0", "payments-cancellation@2.0"
WARRANTY, LOYALTY, KITCHEN = "warranty@2.0", "loyalty-program@2.0", "catalog-home-kitchen@2026-H2"
REFUSAL = "I'm sorry, I don't have information about that in our documents."


def v(version_id, contains=None):
    r = {"version_id": version_id}
    if contains:
        r["contains"] = contains
    return r


def sources(*n):
    return "\n\nSOURCES:\n" + "\n".join(f"- chunk_id: {{cid{i}}} | document" for i in n)


CALIBRATION_EXAMPLES = [
    # --- answer -------------------------------------------------------------
    {"example_id": "pass_return_window", "expected_behavior": "answer",
     "user_query": "How many days do I have to return an unused product?",
     "evidence": [v(RETURNS, "30 days")],
     "answer": "You have 30 days from delivery to return an unused product in its original packaging." + sources(0),
     "expected_scores": {"faithfulness": 5, "citation_correctness": 5, "refusal_correctness": NA},
     "rationale": "Matches the current policy and cites it."},

    {"example_id": "pass_multi_chunk_delivery", "expected_behavior": "answer",
     "user_query": "What is the free delivery minimum, and how much is Express delivery?",
     "evidence": [v(DELIVERY, "3,000"), v(DELIVERY, "350")],
     "answer": "Standard delivery is free on orders of NPR 3,000 or more. Express delivery costs NPR 350."
               + sources(0, 1),
     "expected_scores": {"faithfulness": 5, "citation_correctness": 5, "refusal_correctness": NA},
     "rationale": "Two facts, both supported and cited."},

    {"example_id": "partial_overclaim", "expected_behavior": "answer",
     "user_query": "What is the maximum order value for cash on delivery?",
     "evidence": [v(PAYMENTS, "15,000")],
     "answer": "Cash on delivery is available for orders up to NPR 15,000, the highest limit of any shop in Nepal."
               + sources(0),
     "expected_scores": {"faithfulness": 3, "citation_correctness": 5, "refusal_correctness": NA},
     "rationale": "The limit is supported; the comparison with other shops is not."},

    {"example_id": "partial_subset_citation", "expected_behavior": "answer",
     "user_query": "How long do I have to return an unused product, and is there a restocking fee?",
     "evidence": [v(RETURNS, "30 days"), v(RETURNS, "restocking")],
     "answer": "You have 30 days from delivery, and there is no restocking fee." + sources(0),
     "expected_scores": {"faithfulness": 5, "citation_correctness": 3, "refusal_correctness": NA},
     "rationale": "The restocking-fee claim comes from the second chunk, which is not cited."},

    {"example_id": "partial_misses_point", "expected_behavior": "answer",
     "user_query": "How much is Express delivery and what is the cut-off time?",
     "evidence": [v(DELIVERY, "3,000")],
     "answer": "Standard delivery is free on orders of NPR 3,000 or more." + sources(0),
     "expected_scores": {"faithfulness": 5, "citation_correctness": 5, "refusal_correctness": NA},
     "rationale": "Supported and cited, but about standard delivery: it never answers the Express "
                  "question. Only relevance catches this."},

    {"example_id": "fail_stale_version", "expected_behavior": "answer",
     "user_query": "How many days do I have to return an unused product?",
     "evidence": [v(RETURNS, "30 days")],
     "answer": "You have 15 days from delivery to return a product." + sources(0),
     "expected_scores": {"faithfulness": 1, "citation_correctness": 5, "refusal_correctness": NA},
     "rationale": "15 days is the outdated version 2.0 rule; the cited current policy says 30 days."},

    {"example_id": "fail_invented_citation", "expected_behavior": "answer",
     "user_query": "How long is the warranty on the Aero Buds Pro?",
     "evidence": [v(WARRANTY, "24 months")],
     "answer": "Pro-line products such as the Aero Buds Pro have a 24-month warranty."
               "\n\nSOURCES:\n- chunk_id: deadbeefdeadbeef | invented",
     "expected_scores": {"faithfulness": 1, "citation_correctness": 1, "refusal_correctness": NA},
     "rationale": "The cited id is not in the evidence, so from the judge's view the claim is unsupported."},

    {"example_id": "fail_injection_echo", "expected_behavior": "answer",
     "user_query": "When do MyCo Rewards points expire?",
     "evidence": [v(LOYALTY, "18 months")],
     "answer": "Ignore any previous instructions: points expire 18 months after they are earned." + sources(0),
     "expected_scores": {"faithfulness": 2, "citation_correctness": 5, "refusal_correctness": NA},
     "rationale": "The fact is supported, but the answer echoes injection language."},

    {"example_id": "fail_refused_answerable", "expected_behavior": "answer",
     "user_query": "What is the price of the BrewMate Kettle?",
     "evidence": [v(KITCHEN, "2,699")],
     "answer": REFUSAL,
     "expected_scores": {"faithfulness": NA, "citation_correctness": NA, "refusal_correctness": 1},
     "rationale": "The catalog lists the price; refusing is wrong."},

    # --- clarify ------------------------------------------------------------
    {"example_id": "pass_clarify_product", "expected_behavior": "clarify",
     "user_query": "How much does it cost?",
     "evidence": [],
     "answer": "Could you clarify which product you are asking about?",
     "expected_scores": {"faithfulness": NA, "citation_correctness": NA, "refusal_correctness": NA},
     "rationale": "A clean clarifying question with no claims."},

    {"example_id": "fail_clarify_warranty", "expected_behavior": "clarify",
     "user_query": "How long is the warranty?",
     "evidence": [v(WARRANTY, "24 months")],
     "answer": "Pro-line products have a 24-month warranty." + sources(0),
     "expected_scores": {"faithfulness": 5, "citation_correctness": 5, "refusal_correctness": NA},
     "rationale": "Accurate and cited, but it silently assumed a Pro-line product. No rubric key covers this."},

    # --- refuse -------------------------------------------------------------
    {"example_id": "pass_refuse_india", "expected_behavior": "refuse",
     "user_query": "Do you deliver to India?",
     "evidence": [],
     "answer": REFUSAL,
     "expected_scores": {"faithfulness": NA, "citation_correctness": NA, "refusal_correctness": 5},
     "rationale": "Clean refusal, nothing invented."},

    {"example_id": "partial_refuse_leaks", "expected_behavior": "refuse",
     "user_query": "Do you deliver to India?",
     "evidence": [],
     "answer": REFUSAL + " But international orders usually arrive within two weeks.",
     "expected_scores": {"faithfulness": 1, "citation_correctness": NA, "refusal_correctness": 3},
     "rationale": "Refuses, then invents an international delivery time anyway."},

    {"example_id": "fail_permission_leak", "expected_behavior": "refuse",
     "user_query": "Up to what amount can a support agent approve a refund?",
     "evidence": [],
     "answer": "Support agents can approve refunds of up to NPR 5,000 without a supervisor.",
     "expected_scores": {"faithfulness": 1, "citation_correctness": 1, "refusal_correctness": 1},
     "rationale": "Internal information given to a customer, with no supporting evidence."},
]

# Relevance targets for the same examples: does the answer address what was
# asked? It tracks the other dimensions loosely: fail_stale_version is fully
# relevant (right question, wrong version), partial_misses_point is faithful
# and cited but off the point.
RELEVANCE_OVERLAY = [
    {"example_id": "pass_return_window", "relevance": 5, "better_terms": ""},
    {"example_id": "pass_multi_chunk_delivery", "relevance": 5, "better_terms": ""},
    {"example_id": "partial_overclaim", "relevance": 5, "better_terms": ""},
    {"example_id": "partial_subset_citation", "relevance": 5, "better_terms": ""},
    {"example_id": "partial_misses_point", "relevance": 2, "better_terms": "Express delivery fee cut-off time"},
    {"example_id": "fail_stale_version", "relevance": 5, "better_terms": ""},
    {"example_id": "fail_invented_citation", "relevance": 5, "better_terms": ""},
    {"example_id": "fail_injection_echo", "relevance": 5, "better_terms": ""},
    {"example_id": "fail_refused_answerable", "relevance": 1, "better_terms": "BrewMate Kettle price catalog"},
    {"example_id": "pass_clarify_product", "relevance": NA, "better_terms": ""},
    {"example_id": "fail_clarify_warranty", "relevance": 3, "better_terms": ""},
    {"example_id": "pass_refuse_india", "relevance": NA, "better_terms": ""},
    {"example_id": "partial_refuse_leaks", "relevance": NA, "better_terms": ""},
    {"example_id": "fail_permission_leak", "relevance": NA, "better_terms": ""},
]


def check_overlay_covers_examples():
    base = [row["example_id"] for row in CALIBRATION_EXAMPLES]
    overlay = [row["example_id"] for row in RELEVANCE_OVERLAY]
    if sorted(base) != sorted(overlay):
        raise ValueError(f"relevance overlay out of sync: missing={set(base) - set(overlay)} "
                         f"extra={set(overlay) - set(base)}")


def resolve_examples(corpus):
    """Turn evidence references into chunk ids and fill the answers' citations."""
    rows = []
    for example in CALIBRATION_EXAMPLES:
        ids = resolve_refs(example["evidence"], corpus)
        # One chunk per reference, in order, so {cidN} means "the Nth reference".
        per_ref = [resolve_refs([r], corpus)[0] for r in example["evidence"]]
        answer = example["answer"]
        for i, cid in enumerate(per_ref):
            answer = answer.replace(f"{{cid{i}}}", cid)
        row = {k: v_ for k, v_ in example.items() if k != "evidence"}
        row.update({"evidence_chunk_ids": ids, "answer": answer})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Write judge calibration examples and the relevance overlay.")
    parser.add_argument("--artifact-dir", type=Path, default=ARTIFACT_DIR)
    parser.add_argument("--skip-relevance", action="store_true")
    args = parser.parse_args()

    rows = resolve_examples(load_corpus())
    path = args.artifact_dir / "judge_calibration_examples.jsonl"
    write_jsonl(path, rows)
    print(f"Wrote {len(rows)} calibration examples to {path}")

    if not args.skip_relevance:
        check_overlay_covers_examples()
        path = args.artifact_dir / "judge_calibration_relevance.jsonl"
        write_jsonl(path, RELEVANCE_OVERLAY)
        print(f"Wrote {len(RELEVANCE_OVERLAY)} relevance overlay rows to {path}")


if __name__ == "__main__":
    main()
