"""Question classification.

Simple keyword matching - no LLM call - so classification adds zero cost and
near-zero latency. The classified type selects a retrieval plan in
``config.retrieval_plan``.
"""

from __future__ import annotations

ARCHITECTURE_CUES = ("how does", "architecture", "overview", "workflow", "design", "flow")
IMPACT_CUES = ("what happens if", "impact", "breaks", "break", "downstream", "affect", "depend")
LOOKUP_CUES = ("where is", "find", "which file", "show me", "locate")
DEBUG_CUES = ("error", "bug", "failing", "fails", "debug", "exception", "stack trace")


def classify_question(question: str) -> str:
    """Return one of: ``architecture`` | ``impact`` | ``lookup`` | ``debug``.

    Order matters: impact and architecture are checked before the broad lookup
    cues so "how does X break downstream" routes to impact/architecture rather
    than a plain code lookup. Defaults to ``lookup``.
    """
    q = question.lower()
    if any(w in q for w in IMPACT_CUES):
        return "impact"
    if any(w in q for w in ARCHITECTURE_CUES):
        return "architecture"
    if any(w in q for w in DEBUG_CUES):
        return "debug"
    if any(w in q for w in LOOKUP_CUES):
        return "lookup"
    return "lookup"
