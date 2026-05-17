# Corrective RAG (CRAG) — Deep Dive

## The Problem It Solves

Standard RAG pipelines have a blind spot: they always pass retrieved chunks to
the LLM, even when those chunks are irrelevant to the query. The LLM then has
two bad options: hallucinate a coherent answer from irrelevant context, or
refuse to answer. Neither is useful.

CRAG inserts an **evaluator/grader** between the retriever and the LLM. The
grader assesses whether the retrieved documents actually support the query, then
routes the pipeline accordingly. The key insight is that the *action* taken
after a failed retrieval (rewrite the query vs. fall back to web search) depends
on the *nature* of the failure (ambiguous vs. completely off-topic).

---

## Architecture

```
Query
  │
  ▼
Retriever (top-3 cosine similarity)
  │
  ▼
Evaluator / Grader
  │
  │   overlap ≥ 45%  ──CORRECT────────────────────────────► LLM ──► Answer
  │
  │   20% ≤ overlap < 45%  ──AMBIGUOUS──► Query Rewriter
  │                                            │
  │                                            ▼
  │                                       Re-retrieve ──────────────► LLM ──► Answer
  │
  └── overlap < 20%  ──INCORRECT──► Web Search Fallback ───────────► LLM ──► Answer
```

---

## Key Components

### Evaluator / Grader

```python
def evaluate_relevance(query, docs) -> tuple[Verdict, float, str]:
    q_words = set(re.findall(r"\w+", query.lower()))
    doc_words = set()
    for d in docs:
        doc_words.update(re.findall(r"\w+", d["text"].lower()))
    overlap = len(q_words & doc_words) / max(len(q_words), 1)
    ...
```

The mock grader uses **keyword overlap** — the fraction of query tokens that
appear anywhere in the retrieved documents. This is a proxy for relevance.

In production, replace this with an LLM-based grader prompt:

```
Given the query: {query}
And the retrieved passages: {docs}
Rate the relevance on a scale from 0 to 1 and classify as CORRECT, AMBIGUOUS, or INCORRECT.
```

Cross-encoder rerankers (Cohere Rerank, ms-marco models) are another option —
they produce a relevance score per (query, document) pair without a separate
LLM call.

### Verdict Thresholds

| Verdict | Condition | Interpretation |
|---------|-----------|----------------|
| CORRECT | overlap ≥ 45% | Retrieved docs likely contain the answer |
| AMBIGUOUS | 20–45% | Partial match — query may be underspecified |
| INCORRECT | < 20% | Query is off-topic relative to the corpus |

These thresholds are tunable. In a real system, calibrate them on a held-out
evaluation set where you have ground-truth relevance labels.

### Query Rewriter

```python
def rewrite_query(original_query: str) -> str:
    rewrites = {
        "tell me about claude": "claude AI assistant capabilities anthropic",
        ...
    }
```

The mock uses a lookup dict. In production, the rewriter is an LLM prompt:

```
The following query returned ambiguous results: {query}
Rewrite it to be more specific, adding synonyms or clarifying intent.
Rewritten query:
```

Hypothetical Document Embedding (HyDE) is a related technique: generate a
hypothetical answer with the LLM, embed it, and use that embedding for
retrieval instead of the query embedding.

### Web Search Fallback

The fallback triggers only on INCORRECT — when the corpus definitively does not
contain relevant information. Triggering web search on AMBIGUOUS would bypass
the rewriter's opportunity to fix a fixable query, wasting bandwidth.

---

## Pipeline Walkthrough: Three Scenarios

**Scenario A — CORRECT branch:**
```
Query: "Who founded Anthropic and what do they build?"

Step 1 — Retrieved: docs 0 (Anthropic founded), 1 (Claude), 5 (LangChain)
Step 2 — Evaluator: overlap = 53% → CORRECT
Step 3 — Branch CORRECT: send docs 0, 1 directly to LLM
Step 4 — Answer (source: initial retrieval)
```

**Scenario B — AMBIGUOUS branch:**
```
Query: "tell me about claude"

Step 1 — Retrieved: doc 1 (Claude), doc 7 (vector DBs), doc 6 (RAG)
Step 2 — Evaluator: overlap = 33% → AMBIGUOUS
Step 3 — Branch AMBIGUOUS:
  Rewritten: "claude AI assistant capabilities anthropic"
  Re-retrieved: doc 1 (Claude), doc 0 (Anthropic), doc 3 (Python)
Step 4 — Answer (source: re-retrieval after rewrite)
```

**Scenario C — INCORRECT branch:**
```
Query: "What is the capital of France and its population?"

Step 1 — Retrieved: doc 2 (Amazon rainforest), doc 4 (GPT-4), doc 6 (RAG)
Step 2 — Evaluator: overlap = 11% → INCORRECT
Step 3 — Branch INCORRECT:
  Web search → "No relevant web results found for: capital of France"
Step 4 — Answer (source: web search fallback)
```

---

## Trade-offs

| Aspect | Notes |
|--------|-------|
| Robustness | High — gracefully handles out-of-corpus queries |
| CORRECT path latency | Same as baseline RAG — no extra step |
| AMBIGUOUS path latency | One extra retrieval round-trip |
| INCORRECT path latency | Depends on web search speed |
| Grader quality | A bad grader routes CORRECT queries to rewrites (wasted latency) or vice versa |

---

## Swapping in Real Components

| Mock | Real alternative |
|------|-----------------|
| `evaluate_relevance` keyword overlap | LLM grader prompt, cross-encoder reranker (Cohere Rerank, ms-marco) |
| `rewrite_query` dict lookup | LLM rewrite prompt, HyDE (Hypothetical Document Embedding) |
| `web_search` dict | Serper, Tavily, Brave Search |
| `retrieve` cosine search | Any vector store |
| `mock_llm` | Any chat completion API |
