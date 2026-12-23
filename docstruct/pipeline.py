"""End-to-end orchestration: PDF -> blocks -> chunks.

Proposals are deduplicated per page. Reading order is assigned per page then offset
into a single document-global sequence.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from docstruct import config as _config
from docstruct.errors import open_pdf
from docstruct.schema import Block, Chunk
from docstruct.geometry import detector as geometry_detector
from docstruct.blocks import blocks_from_proposals, suppress_text_in_tables
from docstruct.reading_order import assign_reading_order
from docstruct.extraction.text_extractor import is_mostly_rotated, populate_text
from docstruct.extraction.table_extractor import merge_multipage_tables, populate_tables
from docstruct.extraction.furniture import strip_page_furniture
from docstruct.chunking.hierarchy_builder import assign_header_levels
from docstruct.chunking.assembler import build_chunks

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    blocks: List[Block]
    chunks: List[Chunk]
    diagnostics: Dict[str, object] = field(default_factory=dict)


def _group_by_page(proposals) -> Dict[int, list]:
    grouped: Dict[int, list] = defaultdict(list)
    for prop in proposals:
        grouped[prop.page_num].append(prop)
    return grouped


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
    if password:
        cache_dir = None

    block_cache = None
    if cache_dir:
        from docstruct.cache.block_cache import BlockCache

        block_cache = BlockCache(cache_dir)
        hit = block_cache.get(pdf_path)
        if hit is not None:
            cached_blocks, cached_diag = hit
            chunks = build_chunks(cached_blocks, assign_header_levels(cached_blocks))
            cached_diag = {**cached_diag, "n_chunks": len(chunks), "cached_blocks": True}
            logger.info("pipeline complete (cached blocks): %s", cached_diag)
            return PipelineResult(blocks=cached_blocks, chunks=chunks, diagnostics=cached_diag)

    geo_cache = None
    proposals = None
    if cache_dir:
        from docstruct.cache.pdf_cache import ProposalCache

        geo_cache = ProposalCache(cache_dir)
        proposals = geo_cache.get(pdf_path)
    if proposals is None:
        proposals = geometry_detector.detect(pdf_path, password=password)
        if geo_cache is not None:
            geo_cache.set(pdf_path, proposals)

    geo_by_page = _group_by_page(proposals)
    pages = sorted(geo_by_page)

    all_blocks: List[Block] = []
    id_counter = 0
    ro_offset = 0

    for page_index, page_num in enumerate(pages):
        if on_page is not None:
            on_page(page_index, len(pages))
        blocks = blocks_from_proposals(geo_by_page[page_num])
        for block in blocks:
            block.block_id = f"block_{id_counter:04d}"
            id_counter += 1

        page_width = blocks[0].bbox.page_width if blocks else 0.0
        assign_reading_order(blocks, page_width)
        for block in blocks:
            block.reading_order += ro_offset
        ro_offset += len(blocks)
        all_blocks.extend(blocks)

    # Open the PDF once for both population passes instead of twice; pdfminer
    # re-parses the whole document on every open, which dominates wall time on
    # large files.
    with open_pdf(pdf_path, password=password) as pdf:
        n_pages = len(pdf.pages)
        rotated_pages = [i for i, page in enumerate(pdf.pages) if is_mostly_rotated(page)]
        populate_text(pdf_path, all_blocks, pdf=pdf)
        populate_tables(pdf_path, all_blocks, pdf=pdf)
    all_blocks = merge_multipage_tables(all_blocks)
    all_blocks = strip_page_furniture(all_blocks)
    all_blocks = suppress_text_in_tables(all_blocks)

    levels = assign_header_levels(all_blocks)
    chunks = build_chunks(all_blocks, levels)

    pages_with_text = {b.page_num for b in all_blocks if (b.text or "").strip()}
    pages_with_text.update(rotated_pages)  # it is there, just not read: OCR is no help
    likely_scanned = len(pages_with_text) < n_pages / 2
    if likely_scanned:
        logger.warning(
            "%s: %d/%d pages have no extractable text — likely scanned/image-only; "
            "run a deterministic OCR pass (e.g. ocrmypdf) before DocStruct.",
            pdf_path, n_pages - len(pages_with_text), n_pages,
        )

    diagnostics = {
        "pages": n_pages,
        "n_blocks": len(all_blocks),
        "n_chunks": len(chunks),
        "likely_scanned": likely_scanned,
    }
    if rotated_pages:
        diagnostics["rotated_pages"] = rotated_pages
        logger.warning(
            "%s: most text on pages %s (0-based) is sideways and was not extracted; "
            "correct the page rotation first.", pdf_path, rotated_pages,
        )
    if block_cache is not None:
        block_cache.set(pdf_path, all_blocks, {k: v for k, v in diagnostics.items() if k != "n_chunks"})
    logger.info("pipeline complete: %s", diagnostics)
    return PipelineResult(blocks=all_blocks, chunks=chunks, diagnostics=diagnostics)
