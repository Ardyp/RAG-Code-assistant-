"""Dependency graphs: cross-package wiring for impact analysis.

These chunks let the system answer "what breaks if X is late / changes?" by
giving the LLM a view of how packages connect: CDK stack wiring, dbt model
lineage, and import-level cross-package dependencies.

This module ships a working **import-graph** extractor plus **stubs** for CDK
and dbt lineage, which are highly repo-specific. Fill the stubs in for your own
infrastructure, or delete the ones you do not use.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Dict, List, Set

from .chunking import Chunk


def build_import_graph(files: List[dict]) -> Chunk:
    """Build a cross-package import dependency graph chunk.

    Args:
        files: list of ``{"package", "file_path", "language", "content"}`` dicts.

    Returns:
        A single ``dependency_graph`` chunk describing package-to-package edges.
    """
    # package -> set of packages it imports from
    edges: Dict[str, Set[str]] = defaultdict(set)
    packages = {f["package"] for f in files}

    py_import = re.compile(r"^\s*(?:from|import)\s+([\w\.]+)", re.MULTILINE)
    ts_import = re.compile(r"""from\s+['"]([^'"]+)['"]""")

    for f in files:
        content = f["content"]
        src_pkg = f["package"]
        if f["language"] == "python":
            targets = py_import.findall(content)
        else:
            targets = ts_import.findall(content)
        for t in targets:
            for pkg in packages:
                if pkg != src_pkg and pkg.lower() in t.lower():
                    edges[src_pkg].add(pkg)

    lines = ["[Dependency Graph | Type: cross-package imports]"]
    for src in sorted(edges):
        for dst in sorted(edges[src]):
            lines.append(f"{src} -> depends on -> {dst}")
    if len(lines) == 1:
        lines.append("(no cross-package import edges detected)")

    return Chunk(
        text="\n".join(lines),
        package="__graph__",
        file_path="dependency_graph/imports",
        language="graph",
        chunk_type="dependency_graph",
    )


def build_cdk_graph(infra_files: List[dict]) -> Chunk | None:
    """Stub: parse AWS CDK stacks into a resource-wiring graph.

    TODO: walk CDK constructs (e.g. ``lambda.Function``, ``sqs.Queue``,
    ``dynamodb.Table``) and the ``grant*`` / event-source calls that wire them
    together, then emit edges like ``ApprovalLambda -> reads -> FundingTable``.
    """
    return None


def build_dbt_lineage(model_files: List[dict]) -> Chunk | None:
    """Stub: parse dbt ``ref()`` / ``source()`` calls into model lineage.

    TODO: scan ``.sql`` models for ``{{ ref('model') }}`` and ``{{ source(...) }}``
    and emit edges like ``fct_funding -> built_from -> stg_kyriba``.
    """
    return None


def build_dependency_chunks(files: List[dict]) -> List[Chunk]:
    """Build all available dependency-graph chunks for the corpus."""
    chunks: List[Chunk] = [build_import_graph(files)]
    for builder in (build_cdk_graph, build_dbt_lineage):
        chunk = builder(files)
        if chunk is not None:
            chunks.append(chunk)
    return chunks
