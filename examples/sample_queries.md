# Example Queries

How different question phrasings route through the classifier and retrieval plan.

| Question | Classified type | First pass | Second pass |
|----------|-----------------|------------|-------------|
| "How does the approval workflow work?" | `architecture` | 4 repo maps | 8 code chunks |
| "What's the overall design of the funding service?" | `architecture` | 4 repo maps | 8 code chunks |
| "What breaks if the upstream feed arrives late?" | `impact` | 3 dependency graphs | 8 code chunks |
| "What's downstream of the staging model?" | `impact` | 3 dependency graphs | 8 code chunks |
| "Where is the retry logic defined?" | `lookup` | 12 code chunks | — |
| "Show me the validation function" | `lookup` | 12 code chunks | — |
| "Why is this handler throwing a null pointer exception?" | `debug` | 12 code chunks | — |

## Try it

```bash
# 1) Build the index over one or more repos
rag-code index ../service-a ../service-b ../infra-cdk

# 2) Ask a question
rag-code query "How does the approval workflow work?"

# 3) Or open an interactive session
rag-code chat
```

## Hybrid fallback in action

If a type-filtered pass returns fewer than `fallback_threshold` (default 6)
chunks — e.g. an "impact" question on a repo with no dependency graph yet —
the retriever automatically backfills with an unfiltered top-K search, so you
never get a worse answer than plain vector search.
