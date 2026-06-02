"""Task-aware retrieval.

Routes each question to a retrieval plan based on its classified type, runs a
two-pass retrieval (structural/dependency context first, then targeted code),
and applies a hybrid fallback so results are never worse than a naive search.
"""

from __future__ import annotations

from typing import List, Tuple

from .chunking import Chunk
from .classifier import classify_question
from .config import Config, default_config
from .embeddings import Embedder
from .vector_store import VectorStore


def _dedupe(results: List[Tuple[Chunk, float]]) -> List[Tuple[Chunk, float]]:
    """Drop duplicate chunks, keeping the highest score for each."""
    seen: dict[tuple, Tuple[Chunk, float]] = {}
    for chunk, score in results:
        key = (chunk.package, chunk.file_path, chunk.start_line, chunk.chunk_type)
        if key not in seen or score > seen[key][1]:
            seen[key] = (chunk, score)
    return list(seen.values())


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        config: Config = default_config,
    ):
        self.store = store
        self.embedder = embedder
        self.config = config

    def retrieve(self, question: str) -> Tuple[str, List[Tuple[Chunk, float]]]:
        """Return ``(task_type, results)`` for a question."""
        task_type = classify_question(question)
        query_emb = self.embedder.embed_one(question)

        first_type, first_k, second_type, second_k = self.config.retrieval_plan[task_type]

        results: List[Tuple[Chunk, float]] = []
        results += self.store.search(query_emb, top_k=first_k, chunk_type=first_type)
        if second_type and second_k:
            results += self.store.search(query_emb, top_k=second_k, chunk_type=second_type)

        results = _dedupe(results)

        # --- Hybrid fallback ------------------------------------------------
        # If type-filtered retrieval came up short, backfill with unfiltered
        # top-K so we never do worse than a plain vector search.
        if len(results) < self.config.fallback_threshold:
            backfill = self.store.search(query_emb, top_k=self.config.top_k, chunk_type=None)
            results = _dedupe(results + backfill)

        # Highest similarity first, capped at top_k.
        results.sort(key=lambda r: r[1], reverse=True)
        return task_type, results[: self.config.top_k]

    @staticmethod
    def build_context(results: List[Tuple[Chunk, float]]) -> str:
        """Concatenate retrieved chunk texts into a single context block."""
        return "\n\n---\n\n".join(chunk.text for chunk, _ in results)
