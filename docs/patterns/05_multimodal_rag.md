# Multimodal RAG — Deep Dive

## The Problem It Solves

Real-world corpora rarely contain only prose. Research papers embed figures and
tables. Product manuals include diagrams. Financial reports mix narrative text
with charts. A text-only RAG system silently ignores this evidence.

Multimodal RAG addresses this by indexing all modalities into a **shared
embedding space**, so the retrieval step can surface the most relevant evidence
regardless of whether it lives in a paragraph, a chart, or a data table.

---

## Architecture

```
Ingestion:
  Text chunks ──► TextEmbedder  ─┐
  Images       ──► ImageEmbedder ─┼──► Unified 64-dim index
  Tables       ──► TableEmbedder ─┘         (MultimodalVectorIndex)

Query time:
  Query ──► Embedder ──► Cosine search ──► Top-K (mixed modalities)
               │
               ▼
         Modality Detection ("chart", "table", "diagram", …)
               │
               ▼
         Post-retrieval Boost (×1.15 images, ×1.10 tables if preferred)
               │
               ▼
         Multimodal LLM ──► Answer
```

---

## Key Components

### Unified Embedding Space

```python
class MultimodalEmbedder:
    OFFSETS = {
        Modality.TEXT:  np.zeros(DIM),
        Modality.IMAGE: np.ones(DIM) * 0.1,   # small offset
        Modality.TABLE: np.ones(DIM) * -0.1,
    }

    def embed(self, text: str, modality: Modality) -> np.ndarray:
        rng = np.random.default_rng(abs(hash(text)) % (2**31))
        vec = rng.standard_normal(DIM)
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        vec = vec + self.OFFSETS[modality]     # push modalities apart
        return vec / (np.linalg.norm(vec) + 1e-9)  # re-normalise
```

The modality-specific offset pushes each modality into a slightly different
region of the embedding space, preventing all-text domination on semantic
queries while still allowing cross-modal retrieval.

In a real system, use CLIP (or a CLIP-based model) which maps images and text to
the same representation space by training on image-caption pairs. For tables,
TAPAS, TAPEX, or a table-to-text serialisation approach work well.

### `Document` Dataclass

```python
@dataclass
class Document:
    doc_id: str
    modality: Modality
    content: Any          # str for text, dict for image, list[list] for table
    description: str      # human-readable summary used for embedding
```

The `description` field is what actually gets embedded — captions for images,
column headers + sample values for tables. This is a deliberate simplification:
real multimodal embedders process raw pixels and raw table cells, not text
descriptions of them.

### Modality Boost

```python
MODALITY_BOOST = {Modality.IMAGE: 1.15, Modality.TABLE: 1.10}

def apply_boost(results, preferred_modalities):
    for doc, score in results:
        if doc.modality in preferred_modalities:
            score *= MODALITY_BOOST[doc.modality]
```

Boost is applied *after* retrieval. This means:
- A table that scores 0.60 without boost → 0.66 with 1.10× boost
- A text chunk scoring 0.70 without boost → 0.70 unchanged

The boost only re-ranks within the retrieved set — it cannot surface documents
that scored below the top-K cutoff.

### Modality Detection

```python
IMAGE_KEYWORDS = {"chart", "graph", "figure", "image", "diagram", "visual", "plot"}
TABLE_KEYWORDS = {"table", "data", "statistics", "numbers", "rows", "columns"}

def detect_modality_preference(query: str) -> set[Modality]:
    q = query.lower()
    preferred = set()
    if any(k in q for k in IMAGE_KEYWORDS):
        preferred.add(Modality.IMAGE)
    if any(k in q for k in TABLE_KEYWORDS):
        preferred.add(Modality.TABLE)
    return preferred
```

Simple keyword detection. In production this could be an LLM classifier or
intent model.

---

## Pipeline Walkthrough

```
Query: "How do GPT-4 and Claude 3 compare on benchmarks? Show me charts or tables."

Step 1 — Modality detection:
  Detected: IMAGE (chart), TABLE (tables)

Step 2 — Unified retrieval (top-5 before boost):
  [TEXT]  GPT-4 is a multimodal model…         score=0.312
  [IMAGE] Benchmark comparison chart…           score=0.298
  [TABLE] AI Model Specifications…              score=0.271
  [IMAGE] Architecture diagram…                 score=0.261
  [TEXT]  Claude 3 Opus achieves…               score=0.244

Step 3 — Post-retrieval boost (×1.15 IMAGE, ×1.10 TABLE):
  [IMAGE] Benchmark comparison chart…   → 0.343   ↑ re-ranked 1st
  [TEXT]  GPT-4 is a multimodal model…  → 0.312
  [TABLE] AI Model Specifications…      → 0.298   ↑ re-ranked 3rd
  …

Step 4 — Multimodal LLM answer (references 2 images, 1 table, 1 text)
```

---

## Trade-offs

| Aspect | Notes |
|--------|-------|
| Coverage | High — no modality is silently ignored |
| Alignment quality | Depends entirely on the embedding model's cross-modal alignment |
| Ingestion complexity | Each modality needs its own preprocessing pipeline |
| Text dominance | Large text corpora can swamp image/table results without boost |
| Boost calibration | Boost multipliers need tuning on real user queries |

---

## Swapping in Real Components

| Mock | Real alternative |
|------|-----------------|
| `MultimodalEmbedder` text descriptions | CLIP / OpenCLIP for images; TAPAS/TAPEX for tables |
| `MultimodalVectorIndex` | Any vector store that supports metadata filtering by modality |
| Modality detection keywords | LLM classifier, intent model |
| `mock_multimodal_llm` | GPT-4V, Claude 3, Gemini (native multimodal models) |
| Table content dict | Pandas DataFrame, Arrow table, or raw CSV bytes |
| Image content dict | PIL Image object, base64-encoded bytes, or URL |
