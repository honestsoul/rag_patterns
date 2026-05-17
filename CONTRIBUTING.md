# Contributing

## Adding a New Pattern

Each pattern is a single self-contained Python script. Follow the conventions
below so new patterns feel consistent with the existing five.

### 1 · File naming

Use the next sequential prefix:

```
06_your_pattern_name.py
```

### 2 · Script structure

Follow this section order, separated by comment banners:

```python
"""
One-line description of the pattern.
Runs fully offline with mock components.
"""

# ---------------------------------------------------------------------------
# Sample corpus / data
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Core components (retriever, ranker, evaluator, …)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Mock LLM
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_your_pattern(QUERY)
```

### 3 · Mocking rules

| Component | How to mock |
|-----------|-------------|
| Embeddings | `np.random.default_rng(abs(hash(text)) % (2**31))` — one unit-normalised vector per text string |
| LLM | f-string template that echoes the context passed to it, prefixed with `[Mock LLM Answer]` |
| Web search | Keyword match against a small `dict` at the top of the file |
| External DB | In-memory `list[dict]` filtered by a lambda |

The goal is reproducibility: the same query must always produce the same output
without any randomness beyond the hashed seed.

### 4 · Printing convention

Each pipeline step prints a header on the form:

```
Step N — Description of step:
  detail …
```

The pipeline wraps its output in `=` separators:

```python
print("=" * 60)
print("YOUR PATTERN NAME PIPELINE")
print("=" * 60)
```

### 5 · Dependencies

- Use only `numpy` and the Python standard library unless a third-party package
  is genuinely central to the architectural idea (e.g. `networkx` in GraphRAG).
- If you add a dependency, add it to `requirements.txt` with a minimum version
  pin (`package>=x.y`).

### 6 · Documentation

Add a deep-dive doc at `docs/patterns/0N_your_pattern.md` covering:

- What problem the pattern solves
- Architecture diagram (ASCII)
- Key components and how they interact
- Trade-offs and when to use this pattern
- Annotated walkthrough of the main pipeline function

Update the pattern comparison table in both `README.md` and
`docs/choosing_a_pattern.md`.

### 7 · Swapping in Real Components

The mock structure is designed so each component can be replaced with a real
implementation without touching the pipeline logic. The interface contract is:

| Mock | Real replacement |
|------|-----------------|
| `FakeEmbedder.embed(text) -> np.ndarray` | Any embedding model (OpenAI, sentence-transformers) |
| `mock_llm(query, context) -> str` | Any chat completion API call |
| `web_search(query) -> list[str]` | Serper, Tavily, SerpAPI, etc. |
| `VectorStore` | Pinecone, Weaviate, Qdrant, pgvector, etc. |

Document which interfaces a contributor would swap in `docs/patterns/0N_your_pattern.md`.

---

## Pull Request Checklist

- [ ] Script runs with `python 0N_your_pattern.py` and produces output
- [ ] No API keys or network calls required
- [ ] Script follows the section structure and printing conventions above
- [ ] `requirements.txt` updated if new dependencies added
- [ ] `docs/patterns/0N_your_pattern.md` created
- [ ] README pattern table updated
- [ ] `docs/choosing_a_pattern.md` comparison section updated
