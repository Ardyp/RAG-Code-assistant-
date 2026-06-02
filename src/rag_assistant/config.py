"""Central configuration for the local RAG code assistant.

All tunable parameters live here so experiments are reproducible. The defaults
are the values discussed in the accompanying article; override them via
environment variables or by editing this file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Config:
    # --- Chunking -----------------------------------------------------------
    chunk_size: int = _env_int("RAG_CHUNK_SIZE", 1500)         # characters
    overlap: int = _env_int("RAG_OVERLAP", 300)               # characters (~20%)

    # --- Retrieval ----------------------------------------------------------
    top_k: int = _env_int("RAG_TOP_K", 12)                    # chunks per query
    over_fetch_multiplier: int = _env_int("RAG_OVER_FETCH", 4)  # when filtering by type
    fallback_threshold: int = _env_int("RAG_FALLBACK_THRESHOLD", 6)
    conversation_memory_turns: int = _env_int("RAG_MEMORY_TURNS", 3)

    # Two-pass retrieval budgets, keyed by classified task type.
    # (first_pass_chunk_type, first_pass_k, second_pass_chunk_type, second_pass_k)
    retrieval_plan: dict = field(default_factory=lambda: {
        "architecture": ("repo_map", 4, "code", 8),
        "impact":       ("dependency_graph", 3, "code", 8),
        "lookup":       ("code", 12, None, 0),
        "debug":        ("code", 12, None, 0),
    })

    # --- Embeddings (Amazon Bedrock Titan Text Embeddings v2) ---------------
    embedding_model_id: str = _env_str("RAG_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
    embedding_dimension: int = _env_int("RAG_EMBED_DIM", 1024)

    # --- Generation (Amazon Bedrock Anthropic Claude) -----------------------
    generation_model_id: str = _env_str(
        "RAG_GEN_MODEL", "anthropic.claude-3-5-sonnet-20241022-v2:0"
    )
    max_output_tokens: int = _env_int("RAG_MAX_TOKENS", 1500)

    # --- AWS ----------------------------------------------------------------
    aws_region: str = _env_str("AWS_REGION", "us-east-1")

    # --- Index storage ------------------------------------------------------
    index_dir: Path = Path(_env_str("RAG_INDEX_DIR", ".rag_index"))

    # --- Source scanning ----------------------------------------------------
    # File extensions to index, mapped to a language label used in metadata.
    language_by_ext: dict = field(default_factory=lambda: {
        ".py": "python",
        ".java": "java",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".js": "javascript",
        ".sql": "sql",
        ".yaml": "yaml",
        ".yml": "yaml",
    })

    # Directories that should never be indexed.
    ignore_dirs: set = field(default_factory=lambda: {
        ".git", "node_modules", "__pycache__", ".venv", "venv",
        "dist", "build", "target", ".rag_index", ".mypy_cache",
    })

    @property
    def faiss_path(self) -> Path:
        return self.index_dir / "index.faiss"

    @property
    def metadata_path(self) -> Path:
        return self.index_dir / "metadata.json"


# A module-level default instance for convenience.
default_config = Config()
