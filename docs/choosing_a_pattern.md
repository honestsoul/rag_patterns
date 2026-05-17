# Choosing a RAG Pattern

Use this guide to pick the right architecture for your use case. The patterns
are not mutually exclusive — production systems often combine several.

---

## Decision Tree

```
Is your corpus a mix of text, images, and tables?
    YES ──► Multimodal RAG (#5)
    NO  ──► continue

Do you need to answer questions that span relationships between entities
("who invested in the company that built X?")?
    YES ──► GraphRAG (#2)
    NO  ──► continue

Is your data spread across multiple heterogeneous sources
(vector store, SQL DB, live web)?
    YES ──► Agentic RAG (#3)
    NO  ──► continue

Do you have a noisy corpus or queries that might fall outside
your knowledge base?
    YES ──► Corrective RAG (#4)
    NO  ──► continue

Do you have both keyword-heavy queries ("exact product name") and
semantic queries ("similar concept")?
    YES ──► Hybrid RAG (#1)
    NO  ──► Hybrid RAG (#1) is still a safe default
```

---

## Pattern Comparison

### Hybrid RAG
**Retrieval strategy:** Dual retrieval (dense + sparse) fused by rank  
**Data model:** Flat document corpus  
**Added complexity:** Moderate — two retrievers, one fusion step  
**Latency:** Low — both retrievers run in parallel  
**When to prefer:**
- General-purpose Q&A over a document corpus
- Queries mix exact keywords ("CUDA H100") with paraphrase ("Nvidia flagship GPU")
- You cannot predict query style ahead of time

**When to avoid:**
- Corpus has rich entity relationships (use GraphRAG instead)
- You need to pull from databases or live web (use Agentic RAG)

---

### GraphRAG
**Retrieval strategy:** Entity-seeded multi-hop graph traversal  
**Data model:** Knowledge graph (nodes = entities, edges = relations)  
**Added complexity:** High — entity extraction, graph construction, BFS traversal  
**Latency:** Medium — graph traversal depth is configurable  
**When to prefer:**
- Questions that cross entity boundaries ("who co-founded the company that made AlphaGo?")
- Domain has well-defined entity types and relation schemas (biomedical, legal, org charts)
- You need to explain *why* two pieces of information are connected

**When to avoid:**
- Corpus is unstructured prose without clear entities
- Relationship extraction quality is too low to trust (garbage graph → garbage answers)

---

### Agentic RAG
**Retrieval strategy:** Planner selects and sequences tools dynamically  
**Data model:** Any — tools abstract the underlying stores  
**Added complexity:** High — planner logic, tool interfaces, confidence tracking  
**Latency:** Variable — depends on how many tools the planner selects  
**When to prefer:**
- Data lives in multiple systems that cannot be unified into one index
- Different question types require fundamentally different retrieval strategies
- You want the system to gracefully handle "I don't know which store has this"

**When to avoid:**
- Single, well-structured corpus — tool orchestration overhead not justified
- Latency is critical and you cannot afford sequential tool calls

---

### Corrective RAG (CRAG)
**Retrieval strategy:** Single retrieval + grader + conditional branch  
**Data model:** Flat corpus + optional web fallback  
**Added complexity:** Moderate — evaluator and rewriter components  
**Latency:** Low on CORRECT branch; higher on AMBIGUOUS/INCORRECT branches  
**When to prefer:**
- Corpus coverage is incomplete or uneven
- Some queries will fall outside the knowledge base (out-of-domain questions)
- You want the system to gracefully degrade to web search rather than hallucinate

**When to avoid:**
- Corpus is comprehensive and well-curated — the grader will almost always return CORRECT
- You cannot afford the latency of re-retrieval on the AMBIGUOUS branch

---

### Multimodal RAG
**Retrieval strategy:** Unified embedding space across modalities + boost  
**Data model:** Mixed corpus (text, images, tables)  
**Added complexity:** High — modality-specific ingestion, unified index, boost logic  
**Latency:** Low — single index search  
**When to prefer:**
- Documents naturally mix text with figures and tables (research papers, reports, manuals)
- Users ask questions like "show me the chart comparing X and Y"
- Evidence for answers often lives in non-text modalities

**When to avoid:**
- Pure-text corpus — multimodal overhead is wasted
- Image/table understanding quality is too low to be useful

---

## Combining Patterns

These patterns compose well:

| Combination | Why |
|-------------|-----|
| Hybrid + Corrective | Better initial retrieval reduces AMBIGUOUS/INCORRECT verdicts |
| Agentic + Corrective | Each tool result is individually graded before synthesis |
| GraphRAG + Hybrid | Use KG for relationship queries; fall back to hybrid for factual lookups |
| Multimodal + Corrective | Grade whether retrieved images/tables are actually relevant |

---

## Anti-Patterns

**Skipping evaluation (no CRAG) on a noisy corpus**  
The LLM will confidently answer from off-topic retrieved chunks. Add an
evaluator step even if it only routes to "re-retrieve" rather than web search.

**Using Agentic RAG when a single tool always wins**  
If 95 % of queries route to VectorSearch, the planner is overhead with no
benefit. Simplify to Hybrid RAG with an optional SQL join.

**Building a KG from low-confidence entity extraction**  
A wrong edge ("founded_by: Elon Musk → Google") propagates to every query that
touches those nodes. Prefer hybrid retrieval until your entity extraction
precision is reliably above ~90 %.

**Separate indexes per modality without a unified embedder**  
Running separate queries per modality and merging at the end produces poor
recall. A shared embedding space lets the index surface the best evidence
regardless of modality.
