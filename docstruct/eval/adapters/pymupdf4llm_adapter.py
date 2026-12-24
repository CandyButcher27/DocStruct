"""PyMuPDF4LLM baselines: one Markdown chunk per page, and its own section-aware chunker."""

from __future__ import annotations

import importlib.util
from typing import List

from docstruct.eval.adapters.base import ChunkAdapter, EvalChunk


class PyMuPDF4LLMAdapter(ChunkAdapter):
    name = "pymupdf4llm"

    def available(self) -> bool:
        return importlib.util.find_spec("pymupdf4llm") is not None

    def chunk(self, pdf_path: str) -> List[EvalChunk]:
        import pymupdf4llm

        # pymupdf4llm's layout path defaults to use_ocr=SELECT_KEEP_OLD: an ONNX
        # classifier flags "needs OCR" pages and RapidOCR re-derives their text.
        # Our corpora are born-digital and every other tool reads the text layer,
        # so this costs 3x wall-clock for no new content (AES_2022_10K: 270.6s with
        # OCR on 24/116 pages vs 89.3s for langchain). Same fix as docling.
        # The per-page classifier verdicts are captured by scripts/ocr_audit.py.
        pages = pymupdf4llm.to_markdown(
            pdf_path, page_chunks=True, show_progress=False, use_ocr=False
        )
        chunks: List[EvalChunk] = []
        for i, page in enumerate(pages):
            text = (page.get("text") if isinstance(page, dict) else str(page)) or ""
            if text.strip():
                chunks.append(EvalChunk(id=f"pm_{i}", text=text, metadata={"page": i}))
        return chunks


class PyMuPDF4LLMChunksAdapter(PyMuPDF4LLMAdapter):
    name = "pymupdf4llm_chunks"

    def chunk(self, pdf_path: str) -> List[EvalChunk]:
        import pymupdf4llm

        # Library defaults (at most 400 tokens a chunk); OCR off as above.
        doc = pymupdf4llm.to_chunks(pdf_path, use_ocr=False)
        return [
            EvalChunk(id=c.id, text=c.text, metadata={
                "pages": list(range(c.metadata.page_start - 1, c.metadata.page_end))})
            for c in doc.chunks if c.text.strip()
        ]
