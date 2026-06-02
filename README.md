# Local RAG Code Assistant

A local, cost-efficient Retrieval-Augmented Generation (RAG) system for asking
natural-language questions about large, multi-language codebases — *"How does
the approval workflow work?"*, *"What breaks if the upstream feed is late?"*,
*"Where is the retry logic defined?"*

It runs **entirely on your machine**: [FAISS](https://github.com/facebookresearch/faiss)
for vector search, Amazon Bedrock **Titan v2** for embeddings, and Amazon Bedrock
**Claude** for generation. No external vector database, no retrieval API, no
per-query infrastructure cost.

Compared with stuffing whole files into a model's context window, this approach
cut input tokens ~95% **and** improved answer accuracy, because the model sees
focused, relevant context instead of drowning in noise.

> Companion to the article *"How I Built a Local RAG Code Assistant That Cut LLM
> Costs by 90% While Improving Accuracy."*

---

## Why it works

Three ideas do most of the heavy lifting:

1. **Intelligent chunking** — 1,500-character, line-aware chunks with 300-char
   overlap, each prefixed with a `[Package | File | Language]` metadata header so
   location context is baked into the embedding.
2. **A multi-layer index** — not just raw code, but also AST-extracted *repo maps*
   (class/method signatures) and *dependency graphs* (cross-package wiring).
3. **Task-aware retrieval** — a zero-cost keyword classifier routes each question
   to a retrieval plan, with a hybrid fallback that guarantees results are never
   worse than plain vector search.

---

## Architecture

```
Question → Classify task type → Two-pass retrieval → LLM generation
                                       │
                              FAISS vector store (local)
                              ├── code chunks      (implementation)
                              ├── repo map chunks  (AST signatures)
                              └── dependency graphs (cross-package wiring)
```

| Task type | First pass | Second pass |
|-----------|------------|-------------|
| architecture | 4 repo maps | 8 code chunks |
| impact | 3 dependency graphs | 8 code chunks |
| lookup / debug | 12 code chunks | — |

---

## Install

```bash
git clone https://github.com/<you>/local-rag-code-assistant.git
cd local-rag-code-assistant
pip install -e .
```

Requires Python 3.10+ and AWS credentials with Bedrock access
(`AWS_REGION`, plus standard `boto3` credential resolution).

---

## Usage

```bash
# 1) Build the local index over one or more repos
rag-code index ../service-a ../service-b ../infra-cdk

# 2) Ask a single question
rag-code query "How does the approval workflow work?"

# 3) Interactive session
rag-code chat
```

Or use it as a library:

```python
from rag_assistant import VectorStore, Retriever, Generator, Embedder, default_config

store = VectorStore.load(default_config)
retriever = Retriever(store, Embedder())
generator = Generator()

task_type, results = retriever.retrieve("What breaks if the upstream feed is late?")
context = retriever.build_context(results)
print(generator.generate("What breaks if the upstream feed is late?", context))
```

---

## Configuration

All knobs live in `src/rag_assistant/config.py` and can be overridden via env vars.

| Parameter | Env var | Default | Notes |
|-----------|---------|---------|-------|
| chunk size | `RAG_CHUNK_SIZE` | 1500 | ~one function / logical block |
| overlap | `RAG_OVERLAP` | 300 | ~20% of chunk size |
| top_k | `RAG_TOP_K` | 12 | chunks per answer |
| over-fetch multiplier | `RAG_OVER_FETCH` | 4 | when filtering by chunk type |
| fallback threshold | `RAG_FALLBACK_THRESHOLD` | 6 | below this, backfill unfiltered |
| memory turns | `RAG_MEMORY_TURNS` | 3 | rolling conversation memory |
| embedding model | `RAG_EMBED_MODEL` | `amazon.titan-embed-text-v2:0` | 1,024-dim |
| generation model | `RAG_GEN_MODEL` | `anthropic.claude-3-5-sonnet-...` | Bedrock model id |

---

## Cost

| Component | Cost |
|-----------|------|
| FAISS | runs locally — **$0** |
| Index-time embeddings (Titan v2) | ~one-time, pennies per 1,000 chunks |
| Per-query embedding | negligible |
| LLM generation (Claude) | the only recurring cost; scales with output, not wasted input |

In the reference deployment (~100 queries/day), this came to roughly **$50–60/month**
vs. **$500+/month** for sending whole files into context.

---

## Project layout

```
src/rag_assistant/
├── config.py            # all tunable parameters
├── chunking.py          # line-aware chunking + metadata headers
├── repo_map.py          # AST/regex structural summaries
├── dependency_graph.py  # cross-package wiring (imports + CDK/dbt stubs)
├── embeddings.py        # Bedrock Titan v2 embeddings
├── vector_store.py      # FAISS IndexFlatIP + over-fetch + type filter
├── classifier.py        # zero-cost keyword question classifier
├── retrieval.py         # task-aware two-pass retrieval + hybrid fallback
├── generation.py        # Bedrock Claude answer generation
├── indexer.py           # walk repos → build multi-layer index
└── cli.py               # index / query / chat
tests/                   # dependency-free unit tests
examples/                # query routing examples
```

---

## Tuning guide

| Parameter | Start with | Increase if… | Decrease if… |
|-----------|-----------|--------------|--------------|
| `chunk_size` | 1500 | functions run long | functions run short |
| `overlap` | 300 | you see split-context issues | chunks feel redundant |
| `top_k` | 12 | answers lack context | answers feel unfocused |
| over-fetch | 4x | filtered results too sparse | — |
| fallback | 6 | getting empty answers | — |

---

## Extending

- **More languages / better signatures:** swap the regex in `repo_map.py` for
  [tree-sitter](https://tree-sitter.github.io/) grammars.
- **Richer impact analysis:** implement `build_cdk_graph` and `build_dbt_lineage`
  in `dependency_graph.py` for your infrastructure.
- **Faster indexing:** parallelise `Embedder.embed_batch` or use a Bedrock batch
  inference job for large corpora.

---

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The chunking and classifier tests run with no AWS or FAISS dependencies.

---

## License

MIT — see [LICENSE](LICENSE).
# RAG-Code-assistant-
