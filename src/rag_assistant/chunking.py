"""Intelligent, line-aware chunking for source code.

The single most important design decision in the system. Three properties make
chunks useful for retrieval:

1. **Line-aware splitting** - we never break mid-statement; chunk boundaries
   always fall on line boundaries, so every chunk is syntactically coherent.
2. **Overlap** - consecutive chunks share ``overlap`` characters so a function
   that straddles a boundary keeps its context in the neighbouring chunk.
3. **Metadata headers** - every chunk is prefixed with its package/file/language
   so the embedding itself encodes location, and the LLM can cite where it read.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List


@dataclass
class Chunk:
    """A single retrievable unit."""
    text: str                 # metadata header + code, this is what gets embedded
    package: str
    file_path: str
    language: str
    chunk_type: str = "code"  # "code" | "repo_map" | "dependency_graph"
    start_line: int = 0
    end_line: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Chunk":
        return Chunk(**d)


def _header(package: str, file_path: str, language: str) -> str:
    """Contextual metadata embedded alongside the code.

    A query like "GlobalFunding approval" scores higher on chunks whose header
    literally contains those terms, which improves retrieval precision.
    """
    return f"[Package: {package} | File: {file_path} | Language: {language}]\n"


def chunk_file(
    content: str,
    package: str,
    file_path: str,
    language: str = "text",
    chunk_size: int = 1500,
    overlap: int = 300,
) -> List[Chunk]:
    """Split a file's ``content`` into overlapping, line-aware chunks.

    Args:
        content: Raw file contents.
        package: Logical package/repo name (used in the metadata header).
        file_path: Path relative to the package root.
        language: Language label for the metadata header.
        chunk_size: Target chunk size in characters.
        overlap: Characters of trailing context carried into the next chunk.

    Returns:
        A list of :class:`Chunk` objects.
    """
    if not content.strip():
        return []

    header = _header(package, file_path, language)
    lines = content.splitlines()

    chunks: List[Chunk] = []
    current: List[str] = []
    current_len = 0
    start_line = 1          # 1-indexed line where `current` begins
    fresh_lines = 0         # lines added since the last flush (excludes overlap tail)

    def flush(end_line: int) -> None:
        body = "\n".join(current)
        chunks.append(
            Chunk(
                text=header + body,
                package=package,
                file_path=file_path,
                language=language,
                chunk_type="code",
                start_line=start_line,
                end_line=end_line,
            )
        )

    for i, line in enumerate(lines, start=1):
        current.append(line)
        current_len += len(line) + 1  # +1 for the newline
        fresh_lines += 1
        if current_len >= chunk_size:
            flush(end_line=i)
            # Build the overlap tail: retain trailing lines up to `overlap` chars
            # so the next chunk stays self-contained across the boundary.
            tail: List[str] = []
            tail_len = 0
            for prev in reversed(current):
                tail_len += len(prev) + 1
                tail.insert(0, prev)
                if tail_len >= overlap:
                    break
            start_line = i - len(tail) + 1
            current = list(tail)
            current_len = tail_len
            fresh_lines = 0  # the tail is carried-over context, not new content

    # Emit a final chunk only if real (non-overlap) lines remain unflushed.
    if fresh_lines > 0:
        flush(end_line=len(lines))

    return chunks
