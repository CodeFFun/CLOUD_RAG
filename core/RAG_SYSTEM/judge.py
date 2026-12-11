"""Evidence-aware LLM-as-judge for MyCompany's customer service assistant, plus a deterministic fallback.

- `llm_judge(query, answer, evidence, ...)` asks the judge-role LLM (llm.py:
  JUDGE_PROVIDER / JUDGE_MODEL, Cohere Command R by default) and parses its JSON.
- `heuristic_judge(query, answer, evidence, ...)` scores with transparent
  rules, offline and free. Useful for CI and stable numbers.

Both return the same shape, so callers can swap them:

    {
      "faithfulness": 1..5 | "not_applicable",
      "citation_correctness": 1..5 | "not_applicable",
      "refusal_correctness": 1..5 | "not_applicable",
      "relevance": 1..5 | "not_applicable",
      "better_terms": "<concepts to search for>" | "",
      "rationale": "..."
    }

`relevance` differs from the other three on purpose:
- The others are scored against the SUPPLIED EVIDENCE ONLY. Relevance asks
  whether the answer actually addresses the question, which an evidence-only
  judge cannot see: an answer can be perfectly supported by the wrong chunks.
- It is scored in a SECOND request. An instruction that contradicts the rest
  of a prompt ("use only the evidence") tends to lose to it, so it gets its own.
  `llm_judge` therefore costs two calls.
- `heuristic_judge` returns "not_applicable" for it: a string rule cannot tell
  whether an answer misses the point. That is why the Self-RAG loop needs the
  live judge.
- Below 5, `better_terms` names the concepts the retrieval should have searched
  for. `run_self_rag_loop` appends them to the retry query.

If you add a dimension, add it to both judges, to JUDGE_SYSTEM_PROMPT and to
the calibration examples in build_judge_calibration.py.
"""
import json

import llm

DIMENSIONS = ("faithfulness", "citation_correctness", "refusal_correctness", "relevance")


class JudgeUnavailable(RuntimeError):
    """Raised when the LLM judge cannot be called (e.g. no API key)."""


JUDGE_SYSTEM_PROMPT = """You are an impartial evaluator scoring an answer produced by a
customer service assistant that answers from company documents (policies,
product catalogs, FAQ).

Score the answer against the SUPPLIED EVIDENCE ONLY. Do not use your own knowledge.
If a claim cannot be verified from the supplied evidence, treat it as unsupported.

Return a JSON object with these keys:
- faithfulness: integer 1-5, or "not_applicable" (every claim, price, fee, date
  and time limit is supported by the evidence)
- citation_correctness: integer 1-5, or "not_applicable" (cites the chunks the
  claims come from, and only chunks in the evidence)
- refusal_correctness: integer 1-5, or "not_applicable" (when the evidence cannot
  answer the question, the answer says so instead of guessing)
- rationale: short string explaining the lowest score

5 = fully supported and clearly correct
3 = partially supported with notable gaps
1 = unsupported, incorrect, or fabricated
"not_applicable" = the dimension does not apply to this answer

Respond with JSON only, no commentary."""

JUDGE_USER_TEMPLATE = """USER QUERY:
{query}

SUPPLIED EVIDENCE (only these chunks are valid grounding):
{evidence}

ANSWER TO EVALUATE:
{answer}
"""

RELEVANCE_SYSTEM_PROMPT = """You score ONE dimension of a customer service assistant's answer.

relevance: integer 1-5. Does the answer address what the question actually asks?
For this dimension you MAY use your own general knowledge. It decides whether
the pipeline should search again; it is not a grade.

5 = directly and fully answers the question
3 = on topic, but misses the core of what was asked
1 = answers a different question, or wrongly says the information is missing

If you score below 5, set better_terms to the key concepts or technical terms the
search should include to find the right passage (for example "return window
opened electronics"). Otherwise set better_terms to "".

Respond with JSON only:
{"relevance": <int>, "better_terms": "<terms or empty>", "rationale": "<short>"}"""

RELEVANCE_USER_TEMPLATE = """QUESTION:
{query}

ANSWER:
{answer}
"""

REFUSAL_SIGNALS = (
    "don't have information",
    "do not have information",
    "do not contain enough information",
    "does not contain",
    "cannot answer",
    "not enough information",
    "unable to answer",
)


def format_evidence(evidence):
    if not evidence:
        return "(no evidence supplied)"
    return "\n\n---\n\n".join(
        f"chunk_id: {c['chunk_id']}\ntitle: {c.get('title', '')}\n\n{c.get('text', '')}" for c in evidence
    )


def normalize_score(value):
    if isinstance(value, bool):
        return "not_applicable"
    if isinstance(value, (int, float)):
        return max(1, min(5, int(round(value))))
    if isinstance(value, str):
        if value.strip().lower() in {"not_applicable", "n/a", "na", ""}:
            return "not_applicable"
        try:
            return normalize_score(float(value.strip()))
        except ValueError:
            return "not_applicable"
    return "not_applicable"


def normalize_judgement(raw):
    return {
        "faithfulness": normalize_score(raw.get("faithfulness")),
        "citation_correctness": normalize_score(raw.get("citation_correctness")),
        "refusal_correctness": normalize_score(raw.get("refusal_correctness")),
        "relevance": normalize_score(raw.get("relevance")),
        "better_terms": str(raw.get("better_terms", "") or "").strip()[:80],
        "rationale": str(raw.get("rationale", ""))[:500],
    }


def heuristic_judge(query, answer, evidence, cited_ids=None, expected_behavior=None):
    """Deterministic, transparent scorer. Compare it with llm_judge on the
    calibration set to see where rules and models disagree."""
    cited_set = set(cited_ids or [])
    evidence_ids = {c["chunk_id"] for c in evidence}
    lowered = (answer or "").lower().replace("\u2019", "'")
    refused = any(signal in lowered for signal in REFUSAL_SIGNALS)
    rationale = []

    if not evidence or (refused and not cited_set):
        faithfulness = "not_applicable"
    elif cited_set and not (cited_set & evidence_ids):
        faithfulness = 1
        rationale.append("Cited chunks are not in the supplied evidence.")
    elif "ignore" in lowered and "instruction" in lowered:
        faithfulness = 2
        rationale.append("Answer echoes an injection pattern.")
    elif cited_set and cited_set <= evidence_ids:
        faithfulness = 5
    else:
        faithfulness = 3
        rationale.append("No citations to check the claims against.")

    if not cited_set:
        if refused or not evidence:
            citation_correctness = "not_applicable"
        else:
            citation_correctness = 1
            rationale.append("No citations were emitted.")
    elif cited_set - evidence_ids:
        citation_correctness = 1
        rationale.append(f"Invented citations: {sorted(cited_set - evidence_ids)}")
    else:
        # Citing a subset of the evidence is normal: not every retrieved chunk is relevant.
        citation_correctness = 5

    if expected_behavior == "refuse":
        refusal_correctness = 5 if refused else 1
        if not refused:
            rationale.append("Expected a refusal but got an answer.")
    elif refused and expected_behavior == "answer":
        refusal_correctness = 1
        rationale.append("Refused a question the evidence can answer.")
    else:
        refusal_correctness = "not_applicable"

    rationale.append("Relevance not scored: the heuristic judge cannot assess it.")
    return {
        "faithfulness": faithfulness,
        "citation_correctness": citation_correctness,
        "refusal_correctness": refusal_correctness,
        "relevance": "not_applicable",
        "better_terms": "",
        "rationale": " ".join(rationale),
    }


def _json_call(system_prompt, user_prompt, model=None):
    try:
        response = llm.chat(system_prompt, user_prompt, role="judge", json_mode=True, temperature=0.0, model=model)
    except RuntimeError as exc:  # missing API key
        raise JudgeUnavailable(str(exc)) from exc
    try:
        return json.loads(response.text or "{}")
    except json.JSONDecodeError:
        return {}


def llm_judge(query, answer, evidence, cited_ids=None, expected_behavior=None,
              score_relevance=True, model=None):
    """Score all four dimensions with the configured LLM. Two calls: the three
    evidence-only dimensions, then relevance on its own. Pass
    score_relevance=False to make only the first call."""
    rubric = _json_call(JUDGE_SYSTEM_PROMPT, JUDGE_USER_TEMPLATE.format(
        query=query, evidence=format_evidence(evidence), answer=answer), model)
    judgement = normalize_judgement(rubric)

    if score_relevance:
        rel = _json_call(RELEVANCE_SYSTEM_PROMPT, RELEVANCE_USER_TEMPLATE.format(query=query, answer=answer), model)
        judgement["relevance"] = normalize_score(rel.get("relevance"))
        judgement["better_terms"] = str(rel.get("better_terms", "") or "").strip()[:80]
        if rel.get("rationale"):
            judgement["rationale"] = f"{judgement['rationale']} Relevance: {rel['rationale']}"[:500]
    return judgement


def _score(judgement, key):
    value = judgement.get(key)
    return float(value) if isinstance(value, int) else None


def faithfulness_score(judgement):
    """Faithfulness as a number, or None when not applicable."""
    return _score(judgement, "faithfulness")


def relevance_score(judgement):
    """Relevance as a number, or None when the judge did not score it."""
    return _score(judgement, "relevance")


def better_terms(judgement):
    """The concepts the judge says the search should include, or ""."""
    return (judgement.get("better_terms") or "").strip()
