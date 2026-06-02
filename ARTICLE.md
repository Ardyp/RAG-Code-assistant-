# How I Built a Local RAG Code Assistant That Cut LLM Costs by 90% While Improving Accuracy

*A practical guide to intelligent chunking, task-aware retrieval, and top-K tuning for enterprise codebases — with the open-source code to build your own.*

---

When an engineer on my team asked *"How does the funding approval workflow actually work?"*, the honest answer was: *it depends on about a dozen files spread across four repositories, and nobody has the whole thing in their head.*

Our platform spans **49 interconnected packages** across Java, Python, TypeScript, SQL, and AWS CDK infrastructure. The knowledge an engineer needs to answer a single question is almost never in one place. So I did what everyone tries first — I pasted whole files into an LLM and asked.

It was expensive, it hit context limits, and, most surprisingly, it gave **worse** answers. The model drowned in irrelevant code and started interpolating instead of reading.

So I built a local RAG (Retrieval-Augmented Generation) assistant instead. The result: **~90% lower cost and higher answer accuracy.** Here's exactly how it works, with the parameters that matter and the reasoning behind each one. The full source is on GitHub (link at the end).

---

## The counterintuitive thesis

The most effective RAG system isn't the one with the fanciest embeddings or the biggest context window. It's the one that hands the model **precisely the right context for each question** — and nothing else.

> You don't need a 200K-token window if you can find the right 2K tokens.

Everything below is in service of that one idea.

---

## Architecture at a glance

```
Question → Classify task type → Two-pass retrieval → LLM generation
                                       │
                              FAISS vector store (local)
                              ├── 6,541 code chunks       (implementation)
                              ├── 43 repo map chunks      (AST signatures)
                              └── 3 dependency graphs      (cross-package wiring)
```

The whole thing runs locally. FAISS does vector search on a laptop, Bedrock Titan v2 generates embeddings, and Bedrock Claude generates answers. No external vector DB, no retrieval API, no per-query infrastructure bill.

---

## 1. Chunking — where accuracy actually starts

Chunking is the single most important decision in any RAG system. Get it wrong and no amount of prompt engineering will rescue you. After a lot of experimentation, three properties mattered most.

### 1,500 characters, with 300 of overlap

```python
def chunk_file(content, package, file_path, language="text",
               chunk_size=1500, overlap=300):
```

Why 1,500? It's the sweet spot for source code:

| Chunk size | What goes wrong |
|------------|-----------------|
| Too large (3K+) | Relevance dilutes — a chunk with three functions matches queries about any one of them, and the other two become noise. |
| Too small (<800) | Logical coherence breaks — a function split across three chunks is meaningless in any single one. |
| **~1,500** | Captures roughly one complete function or logical block — the natural unit of code understanding. |

The **300-character overlap** (~20% of the chunk, about 8–10 lines) solves the split-function problem: if a boundary lands mid-function, the next chunk still carries enough context to stand on its own.

### Split on line boundaries, never mid-statement

Character-level splitting will happily cut a line in half:

```python
# Bad: a raw character split
...result = calculate_funding_am
---
ount(company_code, currency)...
```

So the chunker always breaks on a line boundary, which keeps every chunk syntactically coherent:

```python
for i, line in enumerate(lines, start=1):
    current.append(line)
    current_len += len(line) + 1
    if current_len >= chunk_size:
        flush(end_line=i)          # always on a line boundary
        # ...then carry an overlap tail into the next chunk
```

### Bake location into every chunk

Each chunk is prefixed with a metadata header:

```
[Package: FundingServiceLambdas | File: src/handlers/approval.py | Language: python]
```

This isn't just for readability. The header is embedded *with* the code, so the vector encodes location. A search for "funding approval" scores higher on chunks that literally contain those words in their header — retrieval precision for free.

---

## 2. A multi-layer index, not just raw code

The index holds three kinds of content:

| Type | Count | Purpose |
|------|------:|---------|
| Code chunks | 6,541 | Implementation detail |
| Repo maps | 43 | AST-extracted class/method signatures |
| Dependency graphs | 3 | CDK wiring, dbt lineage, cross-package deps |

**Repo maps** give the model structural awareness — *"class ApprovalHandler → methods: validate, execute, notify"* — without the token cost of full source. For Python I extract these straight from the AST:

```python
import ast

tree = ast.parse(content)
for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef):
        methods = [n.name for n in node.body
                   if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        # → "class ApprovalHandler -> methods: validate, execute, notify"
```

**Dependency graphs** enable cross-repo reasoning that no single-file approach can do — answering *"what's downstream of this?"* by encoding package-to-package edges.

---

## 3. Task-aware retrieval — the right *kind* of context

Not every question wants the same context. A *"where is X?"* lookup wants code. An architecture question wants structure. An impact question wants dependencies.

### Classify first — for free

```python
def classify_question(question: str) -> str:
    q = question.lower()
    if any(w in q for w in ("what happens if", "impact", "breaks", "downstream")):
        return "impact"
    if any(w in q for w in ("how does", "architecture", "overview", "workflow")):
        return "architecture"
    if any(w in q for w in ("error", "bug", "failing", "debug")):
        return "debug"
    if any(w in q for w in ("where is", "find", "which file", "show me")):
        return "lookup"
    return "lookup"
```

Plain keyword matching — **no LLM call** — so classification costs nothing and adds no latency.

### Then retrieve in two passes

| Task type | First pass | Second pass |
|-----------|------------|-------------|
| Architecture | 4 repo maps | 8 code chunks |
| Impact | 3 dependency graphs | 8 code chunks |
| Lookup / Debug | 12 code chunks | — |

Architecture questions get structure first (class hierarchies), then targeted code. Impact questions get the wiring first (what's connected to what), then implementations.

### The hybrid fallback — never worse than naive search

What if the classifier is wrong? The system protects you:

```python
if len(results) < FALLBACK_THRESHOLD:        # default 6
    backfill = store.search(query_emb, top_k=12, chunk_type=None)
    results = dedupe(results + backfill)
```

If filtered retrieval comes up short, it backfills with an unfiltered top-K search. Worst case, you get plain vector search — never worse.

---

## 4. Tuning top-K — the art of "just enough"

```
top_k = 3–5    →  miss context → hallucinations
top_k = 25+    →  dilute signal → confused, generic answers
top_k = 10–15  →  focused context → precise, grounded answers
```

My configuration:

```python
def search(self, query_embedding, top_k=12, chunk_type=None):
    fetch_k = top_k * 4 if chunk_type else top_k   # over-fetch when filtering
```

- **top_k = 12** — enough for multi-file answers without noise.
- **4× over-fetch when filtering** — request 48 candidates, filter to the 12 of the right type. If you fetched only 12 and *then* filtered, you might be left with one or two of the type you wanted.
- **~18K tokens of final context** (12 × ~1,500 chars) — comfortably under model limits.

### Cosine similarity, done right

```python
self.index = faiss.IndexFlatIP(self.dimension)   # inner product
normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
```

`IndexFlatIP` over L2-normalized vectors gives cosine similarity — the standard for text embeddings. Titan v2's 1,024-dim vectors respond well to it.

---

## The cost math

| Approach | Input tokens/query | Monthly cost (~100 queries/day) |
|----------|-------------------:|--------------------------------:|
| Naive (whole files) | ~150K–500K | $450–1,500 |
| **RAG (12 chunks)** | **~18K** | **~$54** |
| **Savings** | **~95%** | **$400–1,400/mo** |

And the infrastructure:

- **FAISS:** runs locally. **$0.**
- **Index-time embeddings:** pennies per 1,000 chunks, one time.
- **Per-query embedding:** negligible.
- **LLM generation:** the only recurring cost — and it scales with *output*, not wasted input.

Total: roughly **$50–60/month** for the team, versus **$500+** for the brute-force approach.

---

## Why accuracy goes *up* with less context

Counterintuitive, but well-supported:

1. **Signal-to-noise.** Twelve highly relevant chunks beat 200 loosely relevant ones that contradict each other.
2. **Less hallucination.** Shown only relevant code, the model answers from evidence instead of interpolating across unrelated files.
3. **Overlap preserves continuity.** No function is orphaned from its context.
4. **Metadata grounds the answer.** `[Package | File]` headers let the model cite where it read — and "knowing where it's reading from" reinforces accuracy.
5. **Routing matches context to need.** An architecture question answered with dependency graphs and structural maps beats one answered with random snippets.

---

## A practical tuning cheat sheet

| Parameter | Start with | Adjust if… |
|-----------|-----------|------------|
| `chunk_size` | 1,500 | functions run longer (↑) or shorter (↓) |
| `overlap` | 300 (~20%) | you see split-context issues (↑ to 400) |
| `top_k` | 12 | answers lack context (↑) or feel unfocused (↓) |
| over-fetch | 4× | filtered results too sparse (↑ to 6×) |
| fallback threshold | 6 | getting empty answers (↑ to 8) |

And the principles I'd hand to anyone starting:

- Put file metadata *in the chunk text itself.*
- Normalize embeddings for cosine similarity.
- Build a hybrid fallback — never trust classification alone.
- Index structural metadata (repo maps, dependency graphs) alongside raw code.
- Keep conversation memory short (last ~3 turns) to avoid context bloat.

---

## Try it yourself

The full implementation — chunking, repo maps, dependency graphs, task-aware
retrieval, FAISS store, and a CLI (`index` / `query` / `chat`) — is open source:

**→ github.com/<your-handle>/local-rag-code-assistant**

```bash
pip install -e .
rag-code index ./repo-a ./repo-b
rag-code query "How does the approval workflow work?"
```

---

## Closing thought

The best RAG systems aren't the most sophisticated. They're the ones that find
the right 2K tokens and ignore the other 200K. Intelligent chunking, task-aware
routing, and disciplined top-K tuning got us both lower cost *and* higher
accuracy — and there's no contradiction between those two goals once you stop
equating "more context" with "better answers."

If you build something similar, I'd love to hear what chunking strategies work
for your codebase. The parameters above are tuned for enterprise Java / Python /
TypeScript — your mileage may vary with other languages.

---

*Tags: #RAG #LLM #VectorSearch #FAISS #CodeAssistant #MachineLearning #CostOptimization*
