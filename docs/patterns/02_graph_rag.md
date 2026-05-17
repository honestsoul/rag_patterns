# GraphRAG — Deep Dive

## The Problem It Solves

Vector retrieval returns the most *similar* chunks to the query. But similarity
is not the same as relevance for relational questions. Consider:

> "Which company invested in the startup founded by a former OpenAI researcher?"

The answer requires chaining:
1. "former OpenAI researcher" → Dario Amodei / Daniela Amodei
2. "founded" → Anthropic
3. "invested in Anthropic" → Amazon / Google

No single document chunk contains all three hops. A knowledge graph encodes
these edges explicitly and can traverse them in a single query.

---

## Architecture

```
Documents
    │
    ▼
Entity Extraction (regex NER)
    │  extracts: Person, Company, Technology, Location
    ▼
Relation Extraction (regex patterns)
    │  extracts: founded, ceo_of, invested_in, competes_with, …
    ▼
NetworkX DiGraph  ←── build_knowledge_graph()
    │
    │  (query time)
    ▼
Query Entity Extraction
    │
    ▼
KG Seed Nodes ──► 2-hop BFS (retrieve_subgraph)
    │
    ▼
Subgraph ──► summarize_subgraph() ──► text summary ──► mock_llm ──► Answer
```

---

## Key Components

### Entity Extraction

```python
KNOWN_ENTITIES = {
    "openai": ("OpenAI", "Company"),
    "anthropic": ("Anthropic", "Company"),
    "sam altman": ("Sam Altman", "Person"),
    ...
}
```

Rule-based lookup against a canonical entity dictionary. Real systems use an
NER model (spaCy, Flair, fine-tuned BERT) but the canonical-name normalisation
step is the same: "openAI", "Open AI", and "OpenAI" should all resolve to the
same node.

### Relation Extraction

```python
RELATION_PATTERNS = [
    (r"(\w[\w\s]+?) (?:was )?founded by ([\w\s]+)", "founded_by"),
    (r"([\w\s]+?) (?:is|serves as) (?:the )?ceo of ([\w\s]+)", "ceo_of"),
    ...
]
```

Regex patterns annotate typed edges. The directionality matters:
`founded_by(Anthropic, Dario Amodei)` vs `founded(Dario Amodei, Anthropic)`.
The script uses the former (entity → relation → target).

### Subgraph Retrieval

```python
def retrieve_subgraph(G, seed_nodes, hops=2):
    visited = set(seed_nodes)
    frontier = set(seed_nodes)
    for _ in range(hops):
        next_frontier = set()
        for node in frontier:
            next_frontier.update(G.successors(node))
            next_frontier.update(G.predecessors(node))
        frontier = next_frontier - visited
        visited.update(frontier)
    return G.subgraph(visited)
```

Bidirectional BFS: follows both outgoing and incoming edges, which is important
because "who invested in Anthropic?" traverses predecessors of the Anthropic
node, while "what did Anthropic build?" traverses successors.

### Subgraph Summarisation

Edges are serialised as human-readable triples:

```
Anthropic → invested_in → Claude
Sam Altman → ceo_of → OpenAI
Dario Amodei → founded → Anthropic
```

This is the "community summary" fed to the LLM. In Microsoft's original
GraphRAG paper, a dedicated LLM summarisation pass generates richer community
descriptions from clusters. The mock here skips that step but preserves the
structural idea.

---

## Pipeline Walkthrough

```
Query: Who are the founders and investors of Anthropic?

Step 1 — Entity Extraction from query:
  Anthropic (Company)

Step 2 — Subgraph Retrieval (2 hops from Anthropic):
  Nodes: Anthropic, Dario Amodei, Daniela Amodei, Amazon, Google, Claude, OpenAI
  Edges: founded_by, invested_in, ceo_of, competes_with

Step 3 — Community Summary:
  Anthropic founded_by Dario Amodei
  Anthropic founded_by Daniela Amodei
  Amazon invested_in Anthropic
  Google invested_in Anthropic
  …

Step 4 — LLM Answer
  [Mock LLM Answer]
  …
```

---

## Trade-offs

| Aspect | Notes |
|--------|-------|
| Multi-hop reasoning | Excellent — traversal depth is configurable |
| Build cost | High — entity/relation extraction must run over entire corpus at index time |
| Extraction quality | The graph is only as good as the extractor. Wrong edges propagate. |
| Unstructured prose | Poorly suited — hard to extract clean entities from narrative text |
| Graph size | NetworkX holds the full graph in RAM. For large corpora, use Neo4j or ArangoDB. |

---

## Swapping in Real Components

| Mock | Real alternative |
|------|-----------------|
| Regex NER | spaCy `ner` pipeline, GLiNER, or a fine-tuned BERT NER model |
| Regex relation extraction | Rebel, OpenREL, or an LLM-based extraction prompt |
| NetworkX DiGraph | Neo4j (Cypher), Amazon Neptune, Kuzu, ArangoDB |
| Subgraph summarisation | LLM map-reduce over subgraph edge list (as in the original GraphRAG paper) |
| `mock_llm` | Any chat completion API |
