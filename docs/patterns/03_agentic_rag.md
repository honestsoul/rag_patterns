# Agentic RAG — Deep Dive

## The Problem It Solves

Most RAG pipelines have a fixed retrieval step: embed the query, search one
index, return top-K. This breaks down when:

- Answers span multiple data sources (a vector store for semantics, a SQL
  database for structured metrics, a web search for recency)
- Different question types need different strategies ("latest news about X"
  needs web search; "show me all models with MMLU > 80" needs SQL)
- You want the system to be able to say "I checked everywhere and couldn't find
  it" rather than returning irrelevant results

Agentic RAG separates concerns: a **planner** decides *what* to search, a
**tool loop** executes each search, and a **reasoner** synthesises the results.

---

## Architecture

```
Query
  │
  ▼
Planner Agent
  │  outputs: list[PlanStep(tool_name, sub_query)]
  ▼
Tool Execution Loop
  │
  ├──[VectorSearchTool]──► semantic search over doc corpus (conf=0.9)
  ├──[WebSearchTool]──────► keyword match against mock web index (conf=0.75)
  └──[SQLDatabaseTool]────► structured filter over metadata table (conf=0.85)
  │
  │  early stop when avg(confidence) ≥ 0.80 after ≥ 2 iterations
  ▼
Reasoner Agent
  │  aggregates all ToolResult objects
  ▼
Answer
```

---

## Key Components

### Planner Agent

```python
def planner_agent(query: str) -> list[PlanStep]:
    q = query.lower()
    plan = []
    if any(k in q for k in ["performance", "benchmark", "score", "comparison"]):
        plan.append(PlanStep("SQLDatabaseTool", query))
    if any(k in q for k in ["latest", "recent", "news", "2024", "2025"]):
        plan.append(PlanStep("WebSearchTool", query))
    plan.append(PlanStep("VectorSearchTool", query))  # always included
    return plan
```

The planner is intentionally simple — keyword heuristics. In production, this
step is typically handled by an LLM with function-calling, which produces a
structured JSON tool list. The architecture is the same; the planner
intelligence scales with the underlying model.

### Tool Interfaces

Each tool follows the same contract:

```python
class SomeTool:
    name = "SomeTool"
    def run(self, query: str) -> ToolResult:
        ...
        return ToolResult(tool_name=self.name, results=[...], confidence=0.XX)
```

Confidence is a float in [0, 1] representing how relevant the tool's results
are likely to be. The loop uses this to decide whether to keep calling tools.

### Confidence-Based Early Stopping

```python
results_so_far = []
for step in plan:
    result = tools[step.tool_name].run(step.sub_query)
    results_so_far.append(result)
    if (len(results_so_far) >= 2 and
            sum(r.confidence for r in results_so_far) / len(results_so_far) >= 0.80):
        break  # enough evidence, skip remaining tools
```

This prevents unnecessary tool calls when the first two tools already return
high-confidence results. In a real system, tool calls have latency and cost —
early stopping can significantly reduce both.

### Reasoner Agent

```python
def reasoner_agent(query: str, tool_results: list[ToolResult]) -> str:
    # weight snippets by confidence
    weighted = sorted(tool_results, key=lambda r: r.confidence, reverse=True)
    ...
```

The reasoner is a mock that formats results in confidence order. In production,
this is an LLM prompt that receives all tool results and produces a synthesised
answer with citations.

---

## Pipeline Walkthrough

```
Query: What are the latest benchmark scores comparing GPT-4 and Claude models?

Planner output:
  1. SQLDatabaseTool — "latest benchmark scores comparing GPT-4 and Claude"
  2. WebSearchTool   — "latest benchmark scores comparing GPT-4 and Claude"
  3. VectorSearchTool — (always last)

Tool Loop:
  [SQLDatabaseTool] → 2 rows (GPT-4, Claude 3) conf=0.85
  [WebSearchTool]   → 1 web snippet about MMLU scores conf=0.75
  avg_conf = 0.80 → EARLY STOP (skipped VectorSearchTool)

Reasoner:
  Synthesises SQL rows + web snippet
  …
```

---

## Trade-offs

| Aspect | Notes |
|--------|-------|
| Flexibility | Very high — new tools can be added without changing the pipeline |
| Latency | Sequential tool calls add up; parallelise independent tools in production |
| Complexity | Planner quality is critical; a bad plan wastes tool calls |
| Explainability | Easy to log which tools were called and why |
| Cost | Each tool call may have cost (API call, DB query); early stopping helps |

---

## Swapping in Real Components

| Mock | Real alternative |
|------|-----------------|
| `planner_agent` keyword rules | LLM with function-calling / structured output |
| `VectorSearchTool` fake embedder | Any embedding model + ANN index |
| `WebSearchTool` dict | Serper API, Tavily, Brave Search |
| `SQLDatabaseTool` list filter | PostgreSQL / SQLite with parameterised queries |
| `reasoner_agent` template | LLM synthesis prompt with citations |
| `mock_llm` | Any chat completion API |
