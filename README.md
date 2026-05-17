# RAG Architecture Patterns

Five self-contained Python scripts that demonstrate the most important
Retrieval-Augmented Generation architectural patterns. Every script runs
**fully offline** — no API keys, no network calls. All embeddings and LLM
responses are mocked with deterministic logic so the focus stays entirely on
pipeline structure.

> **What is RAG?**  
> RAG systems augment an LLM's knowledge by retrieving relevant documents at
> query time and feeding them into the prompt. The architecture that connects
> the query to the retrieved context — and what happens along the way — is what
> these patterns are about.

---

## Quick Start

```bash
pip install -r requirements.txt

python 01_hybrid_rag.py
python 02_graph_rag.py
python 03_agentic_rag.py
python 04_corrective_rag.py
python 05_multimodal_rag.py
```

---

## Patterns at a Glance

| # | Pattern | Core Idea | Best For |
|---|---------|-----------|----------|
| 1 | **Hybrid RAG** | Dense + sparse search fused via RRF | General-purpose, keyword + semantic queries |
| 2 | **GraphRAG** | Knowledge graph traversal | Multi-hop reasoning, relationship queries |
| 3 | **Agentic RAG** | Planner selects tools dynamically | Heterogeneous data sources (vector + SQL + web) |
| 4 | **Corrective RAG** | Retrieval graded, pipeline branches | Noisy corpora, queries that may fall outside the KB |
| 5 | **Multimodal RAG** | Text, images, and tables in one index | Mixed-media corpora, visual or tabular content |

Not sure which to pick? See [docs/choosing_a_pattern.md](docs/choosing_a_pattern.md).

---

## Pattern Details

### 1 · Hybrid RAG (`01_hybrid_rag.py`)

Dense vector search and BM25 sparse search run in parallel. Their ranked lists
are merged by **Reciprocal Rank Fusion (RRF)**, which is rank-position-based so
scores from the two systems never need to be normalised against each other.

```
Query ──► Dense Retrieval (cosine)  ─┐
     └──► Sparse Retrieval (BM25)   ─┴──► RRF ──► Top-K ──► LLM ──► Answer
```

**Why it works:** dense retrieval understands synonyms and paraphrase; BM25
catches exact keyword matches that vectors often miss. Together they handle both
"who founded OpenAI?" and "Sam Altman company origin" gracefully.

BM25 is implemented from scratch — no extra package needed.

[Deep dive →](docs/patterns/01_hybrid_rag.md)  
`python 01_hybrid_rag.py`

---

### 2 · GraphRAG (`02_graph_rag.py`)

Documents are parsed into a **Knowledge Graph**: named entities (Person,
Company, Technology, Location) become nodes; typed relationships (founded,
ceo_of, invested_in, competes_with) become directed edges. At query time,
entities in the query seed a multi-hop subgraph traversal using NetworkX. The
retrieved subgraph is serialised into a community summary for the LLM.

```
Query ──► Entity Extraction
             │
             ▼
         KG Seed Nodes ──► 2-hop BFS ──► Subgraph
                                            │
                                            ▼
                                    Community Summary ──► LLM ──► Answer
```

**Why it works:** vector search returns document chunks; graph traversal returns
*relationships*. "Who invested in the company that built GPT-4?" requires
following edges across multiple hops, which plain retrieval cannot do.

[Deep dive →](docs/patterns/02_graph_rag.md)  
`python 02_graph_rag.py`

---

### 3 · Agentic RAG (`03_agentic_rag.py`)

A **Planner Agent** inspects the query and emits an ordered list of tools to
call. Three tools are available: `VectorSearchTool`, `WebSearchTool`, and
`SQLDatabaseTool`. The agent loop executes tools one by one, accumulating
confidence; it short-circuits once average confidence reaches 0.80. A
**Reasoner Agent** then synthesises all results.

```
Query ──► Planner ──► [Tool 1] ──► [Tool 2] ──► … ──► Reasoner ──► Answer
                        ▲                              (early stop at ≥0.80)
                    VectorSearch / WebSearch / SQL
```

**Why it works:** no single retrieval strategy fits every query. A question
about recent benchmarks needs web search; a question about stored metadata needs
SQL; a semantic similarity question needs vectors. The planner routes each query
to the right combination.

[Deep dive →](docs/patterns/03_agentic_rag.md)  
`python 03_agentic_rag.py`

---

### 4 · Corrective RAG — CRAG (`04_corrective_rag.py`)

After the initial retrieval an **Evaluator** grades relevance using keyword
overlap and emits one of three verdicts. Each verdict triggers a different
downstream branch.

```
Query ──► Retriever ──► Evaluator ──CORRECT────────────────────────► LLM ──► Answer
                                  ├─AMBIGUOUS──► Rewriter ──► Retrieve ──► LLM ──► Answer
                                  └─INCORRECT──► Web Search ──────────────► LLM ──► Answer
```

| Verdict | Threshold | Action |
|---------|-----------|--------|
| CORRECT | overlap ≥ 45 % | Send retrieved docs to LLM |
| AMBIGUOUS | 20 – 45 % | Rewrite query, re-retrieve |
| INCORRECT | < 20 % | Fall back to web search |

The script runs three demo queries that exercise every branch in one run.

[Deep dive →](docs/patterns/04_corrective_rag.md)  
`python 04_corrective_rag.py`

---

### 5 · Multimodal RAG (`05_multimodal_rag.py`)

Text chunks, images (represented by captions and tags), and tables all share a
single 64-dimensional vector index via a mock CLIP-style embedder that applies
modality-specific offsets. At query time, the pipeline detects modality
preferences ("chart", "table", "diagram") and applies a **post-retrieval boost**
to preferred modalities before passing everything to the multimodal LLM.

```
Text   ─┐
Images ─┼──► Multimodal Embedder ──► Unified Index ──► Retrieval ──► Boost ──► MLLM ──► Answer
Tables ─┘
```

**Why it works:** users don't always know whether the answer lives in a paragraph,
a chart, or a data table. A unified index means the system can surface whichever
modality actually contains the evidence.

[Deep dive →](docs/patterns/05_multimodal_rag.md)  
`python 05_multimodal_rag.py`

---

## How the Mocking Works

Every script shares the same mocking philosophy so you can focus on the
architecture rather than infrastructure:

| Component | Mock strategy |
|-----------|---------------|
| Embeddings | `np.random.default_rng(hash(text))` — deterministic, reproducible |
| Similarity | Cosine via `np.dot` on unit-normalised vectors |
| LLM | f-string template that echoes the context it received |
| Web search | Keyword match against a small hardcoded result dict |
| SQL | In-memory list filtered by a lambda |

Swapping any mock for a real implementation is intentional — see
[CONTRIBUTING.md](CONTRIBUTING.md#swapping-in-real-components).

---

## Dependencies

| Library | Used by |
|---------|---------|
| `numpy` | all scripts (fake embeddings, cosine similarity) |
| `networkx` | `02_graph_rag.py` only (knowledge graph traversal) |

BM25 is implemented from scratch in `01_hybrid_rag.py` — no extra package needed.

---

## Further Reading

- [Choosing a Pattern](docs/choosing_a_pattern.md) — decision guide
- [Pattern deep dives](docs/patterns/) — implementation notes for each script
- [Contributing](CONTRIBUTING.md) — how to add a new pattern
