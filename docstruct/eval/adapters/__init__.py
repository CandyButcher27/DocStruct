"""Chunker adapters for cross-tool benchmarking.

Every adapter exposes the same ``chunk(pdf_path) -> List[EvalChunk]`` interface
so the benchmark can hold the embedder + retriever constant and vary only the
chunker. ``get_adapters`` returns the adapters whose dependencies are installed.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from docstruct.eval.adapters.base import ChunkAdapter, EvalChunk
from docstruct.eval.adapters.docstruct_adapter import DocStructAdapter
from docstruct.eval.adapters.langchain_adapter import LangChainAdapter
from docstruct.eval.adapters.pymupdf4llm_adapter import (
    PyMuPDF4LLMAdapter,
    PyMuPDF4LLMChunksAdapter,
)

# docling is intentionally out of the default set: it is by far the slowest tool
# (60s+/doc, out-of-memory crashes on some pages) and consistently last, so it costs
# most of a benchmark run's wall time to confirm a result that never changes. Still
# reachable with --tools docling for anyone who wants it.
_ALL = ["docstruct", "langchain", "pymupdf4llm", "unstructured"]


def build_adapter(name: str, cache_dir: Optional[str] = None) -> ChunkAdapter:
    # Same pipeline under both names. Published results label it `docstruct_geo`, and
    # `docstruct` in runs before 0.5.0 means the removed geometry + vision pipeline, so
    # runs meant to be compared with those files keep the old label.
    if name in ("docstruct", "docstruct_geo"):
        return DocStructAdapter(cache_dir=cache_dir, name=name)
    if name == "langchain":
        return LangChainAdapter()
    if name == "pymupdf4llm":
        return PyMuPDF4LLMAdapter()
    if name == "pymupdf4llm_chunks":
        return PyMuPDF4LLMChunksAdapter()
    if name == "unstructured":
        from docstruct.eval.adapters.unstructured_adapter import UnstructuredAdapter
        return UnstructuredAdapter()
    if name == "docling":
        from docstruct.eval.adapters.docling_adapter import DoclingAdapter
        return DoclingAdapter()
    if name == "llamaindex":
        from docstruct.eval.adapters.llamaindex_adapter import LlamaIndexAdapter
        return LlamaIndexAdapter()
    if name == "lumberchunker":
        from docstruct.eval.adapters.lumberchunker_adapter import LumberChunkerAdapter
        return LumberChunkerAdapter()
    if name == "llamaindex_semantic":
        from docstruct.eval.adapters.llamaindex_adapter import LlamaIndexSemanticAdapter
        return LlamaIndexSemanticAdapter()
    raise ValueError(f"unknown adapter: {name}")


def get_adapters(
    names: Optional[List[str]] = None,
    cache_dir: Optional[str] = None,
) -> Dict[str, ChunkAdapter]:
    """Return {name: adapter} for requested adapters whose deps are available."""
    out: Dict[str, ChunkAdapter] = {}
    for name in names or _ALL:
        try:
            adapter = build_adapter(name, cache_dir=cache_dir)
        except Exception:  # noqa: BLE001 - missing optional adapter module
            continue
        if adapter.available():
            out[name] = adapter
    return out


__all__ = ["ChunkAdapter", "EvalChunk", "build_adapter", "get_adapters"]
