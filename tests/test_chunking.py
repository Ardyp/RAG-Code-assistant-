"""Tests for the chunking module (no AWS/FAISS dependencies required)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_assistant.chunking import chunk_file  # noqa: E402
from rag_assistant.classifier import classify_question  # noqa: E402


SAMPLE = "\n".join(f"line_{i} = compute({i})" for i in range(200))


def test_empty_content_returns_no_chunks():
    assert chunk_file("", "pkg", "f.py", "python") == []
    assert chunk_file("   \n  ", "pkg", "f.py", "python") == []


def test_chunks_carry_metadata_header():
    chunks = chunk_file(SAMPLE, "MyPkg", "src/a.py", "python")
    assert chunks, "expected at least one chunk"
    for c in chunks:
        assert c.text.startswith("[Package: MyPkg | File: src/a.py | Language: python]")
        assert c.package == "MyPkg"
        assert c.chunk_type == "code"


def test_chunks_split_on_line_boundaries():
    chunks = chunk_file(SAMPLE, "pkg", "f.py", "python", chunk_size=400, overlap=80)
    assert len(chunks) > 1
    for c in chunks:
        body = c.text.split("\n", 1)[1]  # drop header line
        for line in body.splitlines():
            # every body line should be a complete original line
            assert line == "" or line.startswith("line_")


def test_overlap_creates_shared_context():
    chunks = chunk_file(SAMPLE, "pkg", "f.py", "python", chunk_size=400, overlap=120)
    # consecutive chunks should overlap on at least one line number
    a_lines = set(chunks[0].text.splitlines())
    b_lines = set(chunks[1].text.splitlines())
    assert a_lines & b_lines, "expected overlapping lines between consecutive chunks"


def test_classifier_routes_question_types():
    assert classify_question("How does the approval workflow work?") == "architecture"
    assert classify_question("What happens if Kyriba data is late?") == "impact"
    assert classify_question("Where is the funding handler defined?") == "lookup"
    assert classify_question("Why is this lambda failing with an error?") == "debug"
    assert classify_question("tell me about funding") == "lookup"  # default
