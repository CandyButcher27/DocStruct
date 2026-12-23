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
from docstruct.schema import Block, Chunk, Proposal
from docstruct.geometry import detector as geometry_detector
from docstruct.blocks import blocks_from_proposals, suppress_text_in_tables
from docstruct.reading_order import assign_reading_order
from docstruct.extraction.text_extractor import populate_text
from docstruct.extraction.table_extractor import merge_multipage_tables, populate_tables
from docstruct.utils.page_objects import use_slim_objects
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
    # Per-parse config overrides: apply under the config lock, then re-enter with
    # config=None so the body below reads the (temporarily) overridden globals. The
    # cache fingerprint reads the same globals, so overrides key the cache correctly.
    if config:
        with _config.override(**config):
            return run_pipeline(
                pdf_path, cache_dir=cache_dir, password=password, on_page=on_page,
            )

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
    cached = None
    if cache_dir:
        from docstruct.cache.pdf_cache import ProposalCache

        geo_cache = ProposalCache(cache_dir)
        hit = geo_cache.get(pdf_path)
        cached = _group_by_page(hit) if hit is not None else None

    proposals: List[Proposal] = []
    all_blocks: List[Block] = []
    n_pages = 0  # pages with at least one proposal

    # One pass: pdfplumber parses a page lazily and then holds every object on it, so
    # detection and extraction share that parse and the page is released afterwards.
    with open_pdf(pdf_path, password=password) as pdf:
        for page_num, page in enumerate(pdf.pages):
            if on_page is not None:
                on_page(page_num, len(pdf.pages))
            use_slim_objects(page)
            if cached is None:
                page_props = geometry_detector.detect_page(page, page_num)
                proposals.extend(page_props)
            else:
                page_props = cached.get(page_num, [])
            n_pages += bool(page_props)

            blocks = blocks_from_proposals(page_props)
            offset = len(all_blocks)
            # Ids first: assign_reading_order links captions to their target's id.
            for i, block in enumerate(blocks):
                block.block_id = f"block_{offset + i:04d}"
            assign_reading_order(blocks, page.width)
            for block in blocks:
                block.reading_order += offset
            populate_text(page, blocks)
            populate_tables(page, blocks)
            all_blocks.extend(blocks)
            page.close()

    if geo_cache is not None and cached is None:
        geo_cache.set(pdf_path, proposals)
    all_blocks = merge_multipage_tables(all_blocks)
    all_blocks = strip_page_furniture(all_blocks)
    all_blocks = suppress_text_in_tables(all_blocks)

    levels = assign_header_levels(all_blocks)
    chunks = build_chunks(all_blocks, levels)

    pages_with_text = {b.page_num for b in all_blocks if (b.text or "").strip()}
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
    if block_cache is not None:
        block_cache.set(pdf_path, all_blocks, {k: v for k, v in diagnostics.items() if k != "n_chunks"})
    logger.info("pipeline complete: %s", diagnostics)
    return PipelineResult(blocks=all_blocks, chunks=chunks, diagnostics=diagnostics)
