"""Turn detector proposals into blocks and drop the ones that duplicate another."""

from __future__ import annotations

from typing import List

from docstruct import config
from docstruct.schema import Block, ConfidenceBreakdown, Proposal
from docstruct.utils.geometry import bbox_intersection_area, bbox_overlap


def blocks_from_proposals(proposals: List[Proposal]) -> List[Block]:
    """Deduplicate one page's proposals (highest confidence wins) into blocks.

    Blocks come back in confidence order with ``block_id`` unset; ties keep detection
    order, so the result is deterministic. Text always stays: the detector puts each
    word in one block, so dropping a text block for its overlap would lose words.
    """
    blocks: List[Block] = []
    for prop in sorted(proposals, key=lambda p: p.confidence, reverse=True):
        if prop.label in ("table", "figure") and any(
            bbox_overlap(prop.bbox, b.bbox) > config.NMS_IOU_THRESHOLD for b in blocks
        ):
            continue
        blocks.append(
            Block(
                bbox=prop.bbox,
                label=prop.label,
                confidence=ConfidenceBreakdown(
                    geometry_score=prop.confidence,
                    final=round(prop.confidence * config.BLOCK_CONFIDENCE_SCALE, 4),
                ),
                page_num=prop.page_num,
                block_id="",
                reading_order=prop.reading_order,
                table_data=prop.label_grid,
                header_rows=0 if prop.label_grid else None,
            )
        )
    return blocks


def suppress_text_in_tables(blocks: List[Block]) -> List[Block]:
    """Drop a text block that is mostly inside a table whose text already covers it.

    The one containment case where content demonstrably exists twice: a text block
    sitting inside a table region whose serialized text already holds the same
    words. Every other nested case is left alone — naive
    suppression measured a 28% content loss (decisions.md). Runs after text/table
    population, so table text is available. Gated by LABEL_AWARE_CONTAINMENT.
    """
    if not config.LABEL_AWARE_CONTAINMENT or len(blocks) <= 1:
        return blocks

    tables = [b for b in blocks if b.label == "table"]
    if not tables:
        return blocks

    to_drop: set[int] = set()
    for i, block in enumerate(blocks):
        if block.label != "text" or not (block.text or "").strip():
            continue
        area = block.bbox.area
        if area <= 0:
            continue
        words = set((block.text or "").split())
        for table in tables:
            if table.page_num != block.page_num:
                continue
            contained = bbox_intersection_area(block.bbox, table.bbox) / area
            if contained < config.CONTAINMENT_MIN_RATIO:
                continue
            table_words = set((table.text or "").split())
            covered = len(words & table_words) / max(len(words), 1)
            if covered >= config.TABLE_GRID_MIN_COVERAGE:
                to_drop.add(i)
                break
    return [b for i, b in enumerate(blocks) if i not in to_drop]
