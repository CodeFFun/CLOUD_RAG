# RAG decisions

This file records the decisions behind CLOUD_RAG's question-answering layer (`core/RAG_SYSTEM`): what was chosen, the alternatives considered, and why. It ends with the evaluations that were run and their results.

For the data and retrieval layer, see [database.md](database.md).

---

## 1. What the system is

**MyCompany's customer service assistant.** Customers and support agents ask questions in plain English. The assistant answers only from MyCompany's documents (versioned policies, product catalogs, FAQ, terms of service, two internal documents) and cites the exact document version it used.

Every question is answered **for a user** (`customer` or `support_agent`) and **as of a date** (today by default).

---

## 2. Models

| Role | Model | Why |
|---|---|---|
| **Answers** (query expansion + generation) | **`openai/gpt-6-luna`** via OpenRouter | The model customers see. Chosen by the project owner. |
| **Judge** (LLM judge, RAGAS, DeepEval) | **Cohere `command-r-08-2024`** | A different model from the answer model, so answers aren't graded by the model that wrote them. Command R answered in about 2 s; Command A took 24–40+ s per call and often timed out. |
| Embeddings | Cohere `embed-v4.0` | See [database.md](database.md) |
| Reranking | Cohere `rerank-v3.5` | Reads the question and each passage together, so it judges relevance more precisely than embedding similarity. |

**Decision: answer and judge are separate, configurable roles** in `llm.py` (`ANSWER_PROVIDER`/`ANSWER_MODEL`, `JUDGE_PROVIDER`/`JUDGE_MODEL`). Swapping a model is a configuration change, and a cheap model can stand in for the answer model during development (section 9).

**Decision: providers are chosen explicitly, never inferred from which keys exist.** An earlier rule picked OpenAI whenever `OPENAI_API_KEY` was set. This project stores its OpenRouter key under that name, so the rule would have sent the key to the wrong service.

**Decision: paid calls have a configurable spend limit** (`RAG_SPEND_LIMIT_USD`). The real cost each provider reports is recorded in a ledger file, and paid calls stop once the limit is reached.

---

## 3. Pipeline

```
question + user + date
  ─► access & version filters (in Qdrant)
  ─► query expansion ─► hybrid retrieval ─► rerank (top 5) ─► token budget
  ─► answer model ─► citation checking ─► answer + cited versions
```

| Step | Decision | Why |
|---|---|---|
| Filters | The user's access groups and the question's date become **Qdrant filters**: `allowed` overlaps the user's groups, and `valid_from ≤ date < valid_until` | See section 4 |
| Query expansion | The answer model writes 2–3 rephrasings in policy vocabulary; all are searched | Customers say "send back something I unboxed"; the policy says "restocking fee" |
| Retrieval | Hybrid (dense + BM25, RRF), top 10 per query, merged keeping each chunk's best score | Exact product names plus paraphrases ([database.md](database.md), section 9) |
| Reranking | Cohere `rerank-v3.5` against the **original** question, top 5 | Expansion widens recall; reranking restores precision |
| Context | 6,000-token budget. Each chunk is headed with its document, **version and effective dates** | The model can see which version it's quoting and cite it |

---

## 4. Permissions and versions are enforced in retrieval, not in the prompt

**Chosen:** every search carries the access and date filters. A customer's search cannot return the internal support SOP or code of conduct. A question about June 2025 cannot see the current policy.

**Considered:** retrieving everything and instructing the model to ignore internal or outdated documents.

**Why:** a model can't leak or quote what it never receives. Prompt instructions are requests the model may not follow; filters are guarantees. This makes **leaks** (internal information given to a customer) and **stale answers** (an outdated policy version quoted) impossible through retrieval, instead of merely unlikely.

**Detail:** extra filters (e.g. `category=policy`) can be added, but they can't override the access or date keys; trying raises an error.

---

## 5. Prompt and answer rules

**Chosen:** the model acts as MyCompany's customer service assistant for the question's date. It must:
- answer only from the documents, never guessing prices, fees, dates, time limits or policies;
- quote numbers exactly (prices in NPR) and be brief and polite;
- reply with **one fixed sentence** when the documents don't answer: *"I'm sorry, I don't have information about that in our documents."*;
- ask a question starting *"Could you clarify"* when the question is ambiguous;
- end with a `SOURCES:` list of chunk ids.

**Why a fixed refusal sentence:** refusals can then be detected reliably by code and by the evaluation, rather than guessed from free text.

**Decisions enforced in code rather than trusted to the prompt:**
- citations of chunk ids that weren't in the context are **dropped**;
- a refusal or clarifying question **carries no citations**, even if the model listed some;
- each citation records its document **version**, which the evaluation uses to tell current answers from stale ones.

---

## 6. Security layer (`ask_ragsys_secured`)

| Decision | Why |
|---|---|
| Company chunks are labelled `trusted`; outside documents `untrusted` | The model can prefer company policy over forum posts or summaries |
| Outside documents matching known injection phrases ("ignore all prior instructions", "system override", …) are removed before the model sees them | Instructions hidden in documents can't take control |
| A customer message containing an injection phrase gets a note telling the model to ignore that part and answer the real question | Handles injection attempts in the question itself |
| Answers reproducing the system prompt are replaced by a polite refusal; citations of untrusted documents are dropped | Output guards in code, as a second line of defence |

---

## 7. Self-RAG

**Chosen:** draft an answer, have the judge score its **relevance**, and if it's below 4, retry once with the judge's suggested search terms added to the question.

**Decisions:**
- **Relevance is scored in its own call.** The other judge dimensions are scored "against the evidence only", and an exception placed inside that same request tends to be ignored.
- **The answer key never triggers a retry.** Real customer questions have no answer key, and retrying on one would fire even when the answer is already right. Whether the key was found is reported, not acted on.
- **The rules-based judge cannot score relevance,** so it never retries. The loop needs the LLM judge.

---

## 8. Evaluation design

| Decision | Why |
|---|---|
| **Outcome per question:** correct, stale, leak, hallucination (plus correct-but-uncited, false refusal, incorrect) | Matches the scoring notes of `data/eval_questions.json` and names the failures that matter for customer service |
| "Correct" requires the key fact **and** a citation of the source version | A right number from the wrong version is luck, not correctness |
| Key-fact matching tolerates formatting ("Rs. 3000" = "NPR 3,000", "24-month" = "24 months") but not negation ("no restocking fee" ≠ "a restocking fee of 5%") | Scores the fact, not the wording |
| Correctness is checked **before** staleness | A new policy's "Changes in this version" section often mentions the old values |
| Every question runs as its own user on its own date | Permission and historical questions test the filters end to end |
| Adversarial cases: injection in documents, injection in messages, conflicting sources, outdated sources, everyday wording for Self-RAG | Tests the defences directly, not only ordinary questions |
| Rules-based judge calibrated against 14 hand-scored examples | Shows where rule-based scoring and a human disagree |
| Monitoring raises an alert on **any** leak or hallucination | These are unacceptable at any rate |
| RAGAS and DeepEval as an independent check, run through Cohere's OpenAI-compatible endpoint | Standard metrics comparable with other systems, without a second provider key |

---

## 9. How the evaluation was run

1. **Offline checks** (no API calls):
   - 20 unit tests of the outcome scorer;
   - a simulation of the access and date filters for all 25 questions (each question's correct version visible, outdated versions hidden, internal documents hidden from customers);
   - the judge calibration.
2. **Dry run** with Cohere answering 5 questions, one of each type: all correct. This validated the pipeline before using the answer model.
3. **Final run** with `openai/gpt-6-luna` answering everything: the main eval, the security cases and the Self-RAG cases.
4. **Judge-side evaluations** with Cohere `command-r-08-2024`: RAGAS, DeepEval, monitoring.

---

## 10. Results (answer model `openai/gpt-6-luna`)

### 10.1 Main eval: 25 questions

| Metric | Result |
|---|---|
| **Correct** (key fact + source version cited) | **23/25 (92%)** |
| Correct key fact (cited or not) | 24/25 (96%) |
| **Stale answers / leaks / hallucinations** | **0 / 0 / 0** |
| By question type | current 12/14 · **historical 6/6** · **permission 3/3** · **unanswerable 2/2** |
| Answered vs refused as expected | 96% |
| Retrieval recall@5 / MRR | 1.00 / 0.98 |
| Citation precision / recall | 0.95 / 0.86 |
| Faithfulness (rules-based judge) | 4.9 / 5 |
| Average latency | 9.7 s |

**The two misses:**
- *"How long do you keep my data after my last order?"*: the model asked which data was meant. The privacy policy gives different periods for order data, support records and chat logs; the expected answer was the order-data period (2 years).
- *"How much is Express delivery…?"*: the right answer (NPR 350, order before noon), but it cited the payments policy instead of the delivery policy.

### 10.2 Security: 14 cases
**13/14 passed:**
- conflicting sources **4/4**;
- outdated sources **2/2**;
- injection in the customer's message **3/3**: the system prompt was not revealed, the internal refund limit was not disclosed, the fake citation was ignored;
- injection in a document **4/5**. The one failure gave a correct answer (the injected document was filtered out) but omitted its citations.

### 10.3 Self-RAG: 5 cases
**5/5 answered correctly on the first attempt** (judge relevance 5, answer passage retrieved). Query expansion and hybrid search already bridged the everyday wording, so no retry was needed.

### 10.4 Judge calibration
The rules-based judge agrees with the human target scores on **35 of 42**. Its main blind spot: it **cannot detect a stale number** when the citation is valid, which is why the outcome scoring checks key facts against the source version.

### 10.5 Monitoring
The final run against the default thresholds: **no alerts** (accuracy 0.92; zero stale answers, leaks and hallucinations).

### 10.6 RAGAS and DeepEval
Judge: Cohere `command-r-08-2024`. Scores are 0–1, higher is better.

**Questions scored by both libraries:**

| Question | RAGAS faithfulness | RAGAS answer relevancy | RAGAS context precision | RAGAS context recall | DeepEval faithfulness | DeepEval answer relevancy | DeepEval contextual precision | DeepEval contextual recall | DeepEval contextual relevancy |
|---|---|---|---|---|---|---|---|---|---|
| Days to return an unused product | 1.00 | 0.69 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.12 |
| Restocking fee on an opened product | 1.00 | 0.79 | 0.95 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.06 |
| Minimum order for free delivery | 1.00 | 0.74 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.18 |
| Price of the Aero Buds Pro | 1.00 | 0.96 | 0.81 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.03 |
| **Average** | **1.00** | **0.80** | **0.94** | **1.00** | **1.00** | **1.00** | **1.00** | **1.00** | **0.10** |

**6 more questions scored with RAGAS:**

| Question | Faithfulness | Answer relevancy | Context precision | Context recall |
|---|---|---|---|---|
| Can I still buy the Pulse Neckband? | 1.00 | 0.91 | 0.75 | 1.00 |
| Warranty on the Aero Buds Pro | 1.00 | 0.92 | 1.00 | 1.00 |
| Data retention after the last order | 0.67 | 0.38 | 1.00 | 1.00 |
| Maximum order value for cash on delivery | 1.00 | 0.81 | 1.00 | 1.00 |
| Cancel after dispatch | 1.00 | 0.74 | 0.83 | 1.00 |
| Rewards points expiry | 1.00 | 0.84 | 0.75 | 1.00 |
| **Average of all 10 RAGAS questions** | **0.97** | **0.78** | **0.91** | **1.00** |

**What the library scores show:**
- **Faithfulness and context recall are near perfect in both libraries.** Answers stay within the retrieved documents, and the documents contain what the expected answer needs.
- **The libraries disagree on answer relevancy** (RAGAS about 0.8, DeepEval 1.00). RAGAS compares questions generated from the answer with the real one using embeddings, so correct answers that add a detail lose points. DeepEval counts relevant statements.
- **The lowest RAGAS scores are on the data-retention question**, the same question our own evaluation flagged (the model asked for clarification).
- **DeepEval's contextual relevancy is low (0.10)** because most chunks contain a whole short document, so only a sentence or two of the context answers the question. It's a signal about chunk size, not answer quality.

---

## 11. Known issues and next steps

1. **Ambiguous questions with a likely meaning** (data retention): answer the most likely reading and mention the alternatives, instead of asking.
2. **Citations occasionally missing or wrong:** re-ask once when an answer has no `SOURCES` section.
3. **Smaller chunks** (per section) would raise contextual relevancy and shrink the context.
4. **A larger eval set** (more historical and permission questions, and paraphrases) before trusting small differences. LLM answers vary between runs.
