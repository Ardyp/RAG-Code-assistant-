"""Repo maps: compact structural summaries of each file.

A repo map gives the LLM structural awareness (class/method/function signatures)
without the token cost of full source. Python is parsed with the stdlib ``ast``
module for precision; other languages fall back to lightweight regex extraction.

These are indexed as ``chunk_type="repo_map"`` and retrieved first for
architecture-style questions.
"""

from __future__ import annotations

import ast
import re
from typing import List

from .chunking import Chunk


def _python_signatures(content: str) -> List[str]:
    """Extract class and top-level/def signatures from Python source via AST."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []

    lines: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            methods = [
                n.name
                for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            method_str = ", ".join(methods) if methods else "(no methods)"
            lines.append(f"class {node.name} -> methods: {method_str}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = [a.arg for a in node.args.args]
            lines.append(f"def {node.name}({', '.join(args)})")
    return lines


# Crude signature patterns for non-Python languages. Good enough for a repo map;
# swap in tree-sitter for production-grade multi-language parsing (see TODO).
_REGEX_SIGNATURES = {
    "java": re.compile(
        r"^\s*(?:public|private|protected).*?\b(class|interface|enum)\s+(\w+)",
        re.MULTILINE,
    ),
    "typescript": re.compile(
        r"^\s*(?:export\s+)?(?:abstract\s+)?(class|interface|function)\s+(\w+)",
        re.MULTILINE,
    ),
}
_REGEX_SIGNATURES["javascript"] = _REGEX_SIGNATURES["typescript"]


def _regex_signatures(content: str, language: str) -> List[str]:
    pattern = _REGEX_SIGNATURES.get(language)
    if not pattern:
        return []
    return [f"{kind} {name}" for kind, name in pattern.findall(content)]


def build_repo_map(
    content: str,
    package: str,
    file_path: str,
    language: str,
) -> Chunk | None:
    """Return a single ``repo_map`` chunk summarising a file, or ``None``."""
    if language == "python":
        sigs = _python_signatures(content)
    else:
        # TODO: replace regex with tree-sitter grammars for Java/TS/SQL accuracy.
        sigs = _regex_signatures(content, language)

    if not sigs:
        return None

    header = f"[Repo Map | Package: {package} | File: {file_path} | Language: {language}]\n"
    body = "\n".join(sigs)
    return Chunk(
        text=header + body,
        package=package,
        file_path=file_path,
        language=language,
        chunk_type="repo_map",
    )
