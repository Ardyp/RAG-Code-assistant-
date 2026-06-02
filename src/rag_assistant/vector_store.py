"""Local FAISS vector store.

Uses ``IndexFlatIP`` (inner product) over L2-normalised vectors, which yields
cosine similarity - the standard for text embeddings. Runs entirely on the
local machine: no external vector database, no per-query infrastructure cost.

Key retrieval feature: **over-fetch + type filter**. When a caller wants only
``repo_map`` or ``dependency_graph`` chunks, we fetch ``top_k * multiplier``
raw neighbours first, then filter, so enough of the right type survive.
"""

from __future__ import annotations

import json
from typing import List, Optional

import numpy as np

from .chunking import Chunk
from .config import Config, default_config


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1e-12  # guard against divide-by-zero
    return vectors / norms


class VectorStore:
    def __init__(self, config: Config = default_config):
        self.config = config
        self.dimension = config.embedding_dimension
        self._index = None
        self.chunks: List[Chunk] = []

    # --- index lifecycle ----------------------------------------------------
    def _new_index(self):
        import faiss
        return faiss.IndexFlatIP(self.dimension)

    def add(self, chunks: List[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("chunks and embeddings length mismatch")
        if self._index is None:
            self._index = self._new_index()
        self._index.add(_normalize(embeddings.astype("float32")))
        self.chunks.extend(chunks)

    # --- search -------------------------------------------------------------
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: Optional[int] = None,
        chunk_type: Optional[str] = None,
    ) -> List[tuple[Chunk, float]]:
        """Return up to ``top_k`` (chunk, score) pairs, optionally type-filtered."""
        if self._index is None or not self.chunks:
            return []
        top_k = top_k or self.config.top_k

        # Over-fetch when filtering so enough of the target type survive.
        fetch_k = top_k * self.config.over_fetch_multiplier if chunk_type else top_k
        fetch_k = min(fetch_k, len(self.chunks))

        q = _normalize(query_embedding.reshape(1, -1).astype("float32"))
        scores, idxs = self._index.search(q, fetch_k)

        results: List[tuple[Chunk, float]] = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            chunk = self.chunks[idx]
            if chunk_type and chunk.chunk_type != chunk_type:
                continue
            results.append((chunk, float(score)))
            if len(results) >= top_k:
                break
        return results

    # --- persistence --------------------------------------------------------
    def save(self) -> None:
        import faiss
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self.config.faiss_path))
        with open(self.config.metadata_path, "w") as fh:
            json.dump([c.to_dict() for c in self.chunks], fh)

    @classmethod
    def load(cls, config: Config = default_config) -> "VectorStore":
        import faiss
        store = cls(config)
        store._index = faiss.read_index(str(config.faiss_path))
        with open(config.metadata_path) as fh:
            store.chunks = [Chunk.from_dict(d) for d in json.load(fh)]
        return store
