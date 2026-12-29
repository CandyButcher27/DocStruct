"""End-to-end orchestration: PDF -> blocks -> chunks.

Proposals are deduplicated per page. Reading order is assigned per page then offset
into a single document-global sequence.
"""

from __future__ import annotations

import contextlib
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from docstruct import config as _config
from docstruct.errors import load_page, open_pdf
from docstruct.schema import Block, BoundingBox, Chunk, ConfidenceBreakdown, Proposal
from docstruct.geometry import detector as geometry_detector
from docstruct.geometry.table_breaks import last_table
from docstruct.ocr import read_page
from docstruct.blocks import blocks_from_proposals, suppress_text_in_tables
from docstruct.reading_order import assign_reading_order, attach_captions
from docstruct.extraction.text_extractor import attach_scripts, is_mostly_rotated, populate_text
from docstruct.extraction.table_extractor import merge_multipage_tables, populate_tables
from docstruct.utils.page_objects import use_slim_objects
from docstruct.extraction.forms import find_pairs, read_annotations
from docstruct.extraction.furniture import mark_page_furniture
from docstruct.chunking.outline import outline_sections, read_outline
from docstruct.chunking.assembler import build_chunks

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    blocks: List[Block]
    chunks: List[Chunk]
    diagnostics: Dict[str, object] = field(default_factory=dict)
    outline_levels: dict[str, int] = field(default_factory=dict)


def _group_by_page(proposals) -> Dict[int, list]:
    grouped: Dict[int, list] = defaultdict(list)
    for prop in proposals:
        grouped[prop.page_num].append(prop)
    return grouped


@contextlib.contextmanager
def _page_images(pdf_path: str, password: Optional[str]):
    """The document opened for drawing its pages, or None when no backend will read them."""
    if _config.EXTRACTION_BACKEND is None and _config.LAYOUT_BACKEND is None:
        yield None
        return
    import pypdfium2

    document = pypdfium2.PdfDocument(pdf_path, password=password)
    try:
        yield document
    finally:
        document.close()


def run_pipeline(
    pdf_path: str,
    *,
    cache_dir: Optional[str] = None,
    password: Optional[str] = None,
    config: Optional[Dict[str, object]] = None,
    on_page: Optional[Callable[[int, int], None]] = None,
) -> PipelineResult:
    """Run the full pipeline on a single PDF."""
    # Per-parse config overrides: enter them, then re-enter with config=None so the body
    # below reads the overridden values. The cache fingerprint reads the same values, so
    # overrides key the cache correctly.
    if config:
        with _config.override(**config):
            return run_pipeline(
                pdf_path, cache_dir=cache_dir, password=password, on_page=on_page,
            )

    # Documents that need a password are neither cached nor looked up: a hit would skip
    # the password check, and the entry would hold their text in the clear.
    if password or callable(_config.LAYOUT_BACKEND):
        cache_dir = None

    block_cache = None
    if cache_dir:
        from docstruct.cache.block_cache import BlockCache

        block_cache = BlockCache(cache_dir)
        hit = block_cache.get(pdf_path)
        if hit is not None:
            cached_blocks, cached_diag = hit
            levels, paths = {}, {}
            if _config.OUTLINE_SECTIONS:
                with open_pdf(pdf_path) as pdf:
                    levels, paths = outline_sections(read_outline(pdf), cached_blocks, len(pdf.pages))
            chunks = build_chunks(cached_blocks, outline_paths=paths)
            cached_diag = {**cached_diag, "n_chunks": len(chunks), "cached_blocks": True}
            logger.info("pipeline complete (cached blocks): %s", cached_diag)
            return PipelineResult(cached_blocks, chunks, cached_diag, levels)

    geo_cache = None
    cached = None
    if cache_dir:
        from docstruct.cache.pdf_cache import ProposalCache

        geo_cache = ProposalCache(cache_dir)
        hit = geo_cache.get(pdf_path)
        cached = _group_by_page(hit) if hit is not None else None

    proposals: List[Proposal] = []
    all_blocks: List[Block] = []
    rotated_pages: List[int] = []
    read_pages: Dict[int, dict] = {}
    skipped = defaultdict(int)
    fields: List[dict] = []
    note_blocks: List[Block] = []

    # One pass: pdfplumber parses a page lazily and then holds every object on it, so
    # detection and extraction share that parse and the page is released afterwards.
    with open_pdf(pdf_path, password=password) as pdf, _page_images(pdf_path, password) as images:
        n_pages = len(pdf.pages)
        outline = read_outline(pdf) if _config.OUTLINE_SECTIONS else []
        batch_size = _config.LAYOUT_BATCH_SIZE if _config.LAYOUT_BACKEND == "heron" else 1
        pending = []
        previous = None
        continuations = {}
        for page_num, page in enumerate(pdf.pages):
            if on_page is not None:
                on_page(page_num, n_pages)
            use_slim_objects(page)
            load_page(page)
            attach_scripts(page.chars)
            if _config.EXTRACTION_BACKEND is not None:
                if (done := read_page(page, page_num, images)) is not None:
                    read_pages[page_num] = done
            page_fields, notes = read_annotations(page)
            fields += page_fields or find_pairs(page)
            if is_mostly_rotated(page):
                rotated_pages.append(page_num)
            if cached is None:
                page_props = geometry_detector.detect_page(page, page_num, previous)
                if page_num + 1 < n_pages:
                    previous = last_table(page, page_props)
                proposals.extend(page_props)
            else:
                page_props = cached.get(page_num, [])

            for prop in page_props:
                if prop.continues_table:
                    continuations[page_num] = prop.bbox
            pending.append((page_num, page, page_props, notes))
            if len(pending) < batch_size and page_num + 1 < n_pages:
                continue
            if _config.LAYOUT_BACKEND is not None:
                from docstruct.layout import apply_layout, predict

                predictions = predict(images, pending, read_pages, skipped)
            for page_num, page, page_props, notes in pending:
                if _config.LAYOUT_BACKEND is None:
                    blocks = blocks_from_proposals(page_props)
                else:
                    skew = read_pages.get(page_num, {}).get("skew", 0.0)
                    blocks = apply_layout(page, page_num, page_props, skew, predictions.get(page_num, []))
                offset = len(all_blocks) + len(note_blocks)
                for i, block in enumerate(blocks):
                    block.block_id = f"block_{offset + i:04d}"
                assign_reading_order(blocks, page.width)
                for block in blocks:
                    block.reading_order += offset
                if _config.LAYOUT_BACKEND is None:
                    populate_text(page, blocks)
                    populate_tables(page, blocks)
                attach_captions(blocks)
                for order, note in enumerate(notes, offset + len(blocks)):
                    # Speaker notes and comments have no place in the text: they follow the page.
                    note_blocks.append(Block(
                        bbox=BoundingBox(0, page.height, page.width, page.height, page.width, page.height),
                        label="text", confidence=ConfidenceBreakdown(1.0, 1.0), page_num=page_num,
                        block_id=f"block_{order:04d}", reading_order=order, text=note,
                    ))
                all_blocks.extend(blocks)
                page.close()
            pending.clear()

    if geo_cache is not None and cached is None:
        geo_cache.set(pdf_path, proposals)
    all_blocks = mark_page_furniture(all_blocks, page_count=n_pages, notes=note_blocks, read_pages=read_pages)
    if note_blocks:
        all_blocks = sorted(all_blocks + note_blocks, key=lambda b: b.reading_order)
    all_blocks = merge_multipage_tables(all_blocks, continuations)
    all_blocks = suppress_text_in_tables(all_blocks)

    levels, paths = outline_sections(outline, all_blocks, n_pages)
    chunks = build_chunks(all_blocks, outline_paths=paths)

    pages_with_text = {b.page_num for b in all_blocks if (b.text or "").strip()}
    pages_with_text.update(rotated_pages)  # it is there, just not read: OCR is no help
    likely_scanned = len(pages_with_text) < n_pages / 2
    if likely_scanned:
        logger.warning(
            "%s: %d/%d pages have no extractable text — likely scanned/image-only; "
            "pass extraction_backend=\"paddleocr\" or \"tesseract\" to read them.",
            pdf_path, n_pages - len(pages_with_text), n_pages,
        )

    diagnostics = {
        "pages": n_pages,
        "n_blocks": len(all_blocks),
        "n_chunks": len(chunks),
        "likely_scanned": likely_scanned,
    }
    if skipped:
        diagnostics["layout_skipped"] = dict(skipped)
    if read_pages:
        # JSON turns integer keys into strings, and a cached result must equal a fresh one.
        diagnostics["ocr"] = {str(n): done for n, done in read_pages.items()}
    if fields:
        diagnostics["fields"] = fields
    if rotated_pages:
        diagnostics["rotated_pages"] = rotated_pages
        logger.warning(
            "%s: most text on pages %s (0-based) is sideways and was not extracted; "
            "correct the page rotation first.", pdf_path, rotated_pages,
        )
    if block_cache is not None:
        block_cache.set(pdf_path, all_blocks, {k: v for k, v in diagnostics.items() if k != "n_chunks"})
    logger.info("pipeline complete: %s", diagnostics)
    return PipelineResult(all_blocks, chunks, diagnostics, levels)
