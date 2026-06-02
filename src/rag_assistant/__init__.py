"""Local RAG code assistant - public API."""

from .config import Config, default_config
from .chunking import Chunk, chunk_file
from .classifier import classify_question
from .embeddings import Embedder
from .vector_store import VectorStore
from .retrieval import Retriever
from .generation import Generator
from .indexer import build_index

__all__ = [
    "Config",
    "default_config",
    "Chunk",
    "chunk_file",
    "classify_question",
    "Embedder",
    "VectorStore",
    "Retriever",
    "Generator",
    "build_index",
]

__version__ = "0.1.0"
