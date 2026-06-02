"""Index builder.

Walks one or more source roots and builds the multi-layer index:
  * code chunks        - line-aware chunks of every source file
  * repo map chunks    - AST/regex structural summaries (one per file)
  * dependency graphs  - cross-package wiring (imports, + CDK/dbt stubs)

Then embeds everything with Titan v2 and writes a local FAISS index.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from .chunking import Chunk, chunk_file
from .config import Config, default_config
from .dependency_graph import build_dependency_chunks
from .embeddings import Embedder
from .repo_map import build_repo_map
from .vector_store import VectorStore


def _iter_source_files(root: Path, config: Config):
    """Yield ``(package, relative_path, language, content)`` for each source file."""
    root = root.resolve()
    package = root.name
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in config.ignore_dirs for part in path.parts):
            continue
        language = config.language_by_ext.get(path.suffix.lower())
        if language is None:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        yield package, str(path.relative_to(root)), language, content


def build_index(roots: List[str], config: Config = default_config) -> VectorStore:
    """Build and persist a FAISS index from the given source roots."""
    all_chunks: List[Chunk] = []
    file_records: List[dict] = []

    for root in roots:
        for package, rel_path, language, content in _iter_source_files(Path(root), config):
            file_records.append(
                {"package": package, "file_path": rel_path,
                 "language": language, "content": content}
            )
            # 1) code chunks
            all_chunks.extend(
                chunk_file(content, package, rel_path, language,
                           config.chunk_size, config.overlap)
            )
            # 2) repo map chunk
            rm = build_repo_map(content, package, rel_path, language)
            if rm is not None:
                all_chunks.append(rm)

    # 3) dependency graph chunks (corpus-wide)
    all_chunks.extend(build_dependency_chunks(file_records))

    counts = {}
    for c in all_chunks:
        counts[c.chunk_type] = counts.get(c.chunk_type, 0) + 1
    print(f"Built {len(all_chunks)} chunks: {counts}")

    embedder = Embedder(config)
    print("Embedding chunks with Titan v2 (this is the one-time index cost)...")
    embeddings = embedder.embed_batch([c.text for c in all_chunks])

    store = VectorStore(config)
    store.add(all_chunks, embeddings)
    store.save()
    print(f"Index written to {config.index_dir.resolve()}")
    return store
