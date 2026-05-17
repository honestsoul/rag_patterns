# Hybrid RAG — Deep Dive

## The Problem It Solves

Pure dense retrieval (embedding similarity) is good at semantic matching:
"NVIDIA flagship accelerator" retrieves a document about H100 even if neither
word appears in it. But it often misses exact-match queries like
"H100 NVLink bandwidth spec", where BM25 would nail the right document because
it looks for the literal tokens.

The reverse is also true: BM25 fails when the user paraphrases or uses synonyms.
Hybrid RAG runs both retrievers and fuses their rankings, so neither failure
mode dominates.

---

## Architecture

```
Query
  │
  ├──► FakeEmbedder.embed(query)
  │         │
  │         ▼
  │    VectorStore.search(query, top_k=5)     ← dense ranked list
  │
  └──► BM25.score(query, top_k=5)             ← sparse ranked list
           │
           ▼
    reciprocal_rank_fusion([dense, sparse])   ← merged ranked list
           │
           ▼
    top_k doc texts ──► mock_llm ──► Answer
```

---

## Key Components

### `FakeEmbedder`

```python
rng = np.random.default_rng(abs(hash(text)) % (2**31))
vec = rng.standard_normal(DIM)
return vec / (np.linalg.norm(vec) + 1e-9)
```

`hash(text)` is deterministic within a process, so the same string always
produces the same vector. The 1e-9 guard prevents division by zero on the zero
vector.

In a real system, replace this with any embedding model that returns a
fixed-dimension float array.

### `VectorStore`

Stores `(doc_id, embedding)` pairs in a plain Python list. Search computes
`np.dot(q_vec, doc_vec)` for every entry — O(N) scan. Sufficient for small
corpora; swap for an ANN index (FAISS, hnswlib) when N > ~100k.

### `BM25`

The BM25 formula scores a document *d* for query terms *t*:

```
score(d, Q) = Σ IDF(t) · TF(t, d) · (K1 + 1)
                          ─────────────────────────────────────────
                          TF(t, d) + K1 · (1 − B + B · |d| / avgdl)
```

Parameters used: `K1 = 1.5`, `B = 0.75` (standard Robertson/Zaragoza defaults).

- **K1** controls term-frequency saturation. Higher K1 = more weight to
  documents with repeated query terms.
- **B** controls document-length normalisation. B=1 = full normalisation;
  B=0 = no normalisation.

IDF is computed with Lucene-style smoothing:
`log((N − df + 0.5) / (df + 0.5) + 1)` to avoid negative IDF for very
common terms.

### `reciprocal_rank_fusion`

```python
fused[doc_id] += 1.0 / (k + rank)   # k = 60 by default
```

RRF only uses rank positions, not raw scores, so it does not require
normalising BM25 scores (which are unbounded) against cosine scores (which
are in [-1, 1]). The constant `k=60` smooths the curve — documents ranked
below position 60 contribute very little.

**Why not score normalisation instead?**  
Normalising BM25 and cosine scores to a common scale introduces a free
parameter (normalisation function) that affects results unpredictably.
RRF is parameter-light and empirically competitive with tuned score fusion.

---

## Pipeline Walkthrough

```
Step 1 — Dense (vector) retrieval
  doc_id=0  score=0.1823  OpenAI was founded in 2015 by Sam Altman…
  doc_id=3  score=0.1601  Microsoft invested heavily in OpenAI…
  …

Step 2 — Sparse (BM25) retrieval
  doc_id=0  score=4.2198  OpenAI was founded in 2015 by Sam Altman…
  doc_id=3  score=1.9431  Microsoft invested heavily in OpenAI…
  …

Step 3 — Reciprocal Rank Fusion (merged ranking)
  doc_id=0  rrf_score=0.0317  …
  doc_id=3  rrf_score=0.0256  …
  …

Step 4 — LLM Answer
  [Mock LLM Answer]
  Query: Who founded OpenAI and what models do they make?
  …
```

---

## Trade-offs

| Aspect | Notes |
|--------|-------|
| Recall | Higher than either retriever alone — wins on both keyword and semantic queries |
| Latency | Both retrievers run sequentially in this script; in production run them in parallel |
| Tuning | RRF's `k` is the only parameter; rarely needs changing |
| Index size | Two indexes (vector + inverted index) instead of one |
| Real BM25 | Consider `rank_bm25` or Elasticsearch for production BM25 |

---

## Swapping in Real Components

| Mock | Real alternative |
|------|-----------------|
| `FakeEmbedder` | `openai.embeddings.create`, `sentence_transformers.SentenceTransformer` |
| `VectorStore` | FAISS, Pinecone, Qdrant, pgvector |
| `BM25` class | `rank_bm25.BM25Okapi`, Elasticsearch, OpenSearch |
| `mock_llm` | Any chat completion API |
