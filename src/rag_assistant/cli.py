"""Command-line interface.

Usage:
    rag-code index ./repo-a ./repo-b      # build the local index
    rag-code query "How does the approval workflow work?"
    rag-code chat                         # interactive REPL
"""

from __future__ import annotations

import argparse
import sys

from .config import default_config
from .embeddings import Embedder
from .generation import Generator
from .indexer import build_index
from .retrieval import Retriever
from .vector_store import VectorStore


def _answer(retriever: Retriever, generator: Generator, question: str) -> None:
    task_type, results = retriever.retrieve(question)
    print(f"\n[task: {task_type}  |  {len(results)} chunks retrieved]")
    context = retriever.build_context(results)
    answer = generator.generate(question, context)
    print("\n" + answer + "\n")
    sources = sorted({f"{c.package}/{c.file_path}" for c, _ in results})
    print("Sources:")
    for s in sources:
        print(f"  - {s}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-code", description="Local RAG code assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build the local FAISS index")
    p_index.add_argument("roots", nargs="+", help="Source roots to index")

    p_query = sub.add_parser("query", help="Ask a single question")
    p_query.add_argument("question", help="Your question")

    sub.add_parser("chat", help="Interactive question/answer REPL")

    args = parser.parse_args(argv)

    if args.command == "index":
        build_index(args.roots, default_config)
        return 0

    # query / chat both need a loaded index
    try:
        store = VectorStore.load(default_config)
    except FileNotFoundError:
        print("No index found. Run `rag-code index <roots>` first.", file=sys.stderr)
        return 1

    retriever = Retriever(store, Embedder(default_config), default_config)
    generator = Generator(default_config)

    if args.command == "query":
        _answer(retriever, generator, args.question)
        return 0

    if args.command == "chat":
        print("Interactive mode. Type 'exit' to quit.")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if question.lower() in {"exit", "quit"}:
                break
            if question:
                _answer(retriever, generator, question)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
