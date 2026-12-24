"""Reading-order resolution and caption attachment over blocks.

The detector orders the text; this module places tables and figures among it.
Captions attach one-directionally (caption -> nearest figure/table) via
``caption_target_id``.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from docstruct import config
from docstruct.schema import Block, BoundingBox
from docstruct.utils.geometry import bbox_center

logger = logging.getLogger(__name__)


def _x_iou(a: BoundingBox, b: BoundingBox) -> float:
    overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    return max(0.0, overlap) / max(max(a.x1, b.x1) - min(a.x0, b.x0), 1e-6)


def sort_reading_order(blocks: List[Block]) -> List[int]:
    """Block indices in reading order.

    Text blocks already carry their place in the flow from the detector, which knows
    the page's columns. A table or figure goes next to the text that shares its column:
    after the last block above it, or before the first block below it when that one
    lines up better (a figure that opens the right column under a full-width title).
    """
    order = sorted(
        (i for i, b in enumerate(blocks) if b.reading_order >= 0),
        key=lambda i: blocks[i].reading_order,
    )
    floating = sorted(
        (i for i, b in enumerate(blocks) if b.reading_order < 0),
        key=lambda i: (blocks[i].bbox.y0, blocks[i].bbox.x0),
    )
    for i in floating:
        box = blocks[i].bbox
        above = below = None
        for pos, j in enumerate(order):
            if _x_iou(box, blocks[j].bbox) == 0.0:
                continue
            if blocks[j].bbox.y0 <= box.y0:
                above = pos
            elif below is None:
                below = pos
        if above is None and below is None:
            place = sum(blocks[j].bbox.y0 <= box.y0 for j in order)
        elif above is None or (
            below is not None
            and _x_iou(box, blocks[order[below]].bbox) > _x_iou(box, blocks[order[above]].bbox)
        ):
            place = below
        else:
            place = above + 1
        order.insert(place, i)
    return order


def find_caption_target(caption: Block, blocks: List[Block]) -> Optional[str]:
    """Nearest figure/table block id for a caption, or None if too far."""
    caption_cx, caption_cy = bbox_center(caption.bbox)
    nearest_id: Optional[str] = None
    min_distance = float("inf")

    for block in blocks:
        if block.label not in ("figure", "table"):
            continue

        block_cx, block_cy = bbox_center(block.bbox)
        distance = (
            (caption_cx - block_cx) ** 2 + (caption_cy - block_cy) ** 2
        ) ** 0.5

        # top-left origin: caption sits below target when caption.y0 >= target.y1
        if caption.bbox.y0 >= block.bbox.y1:
            distance *= 0.5

        if distance < min_distance:
            min_distance = distance
            nearest_id = block.block_id

    return nearest_id if min_distance < config.CAPTION_MAX_DISTANCE else None


def attach_captions(blocks: List[Block]) -> None:
    """Set ``caption_target_id`` on every caption block in place."""
    for block in blocks:
        if block.label != "caption":
            continue
        target_id = find_caption_target(block, blocks)
        if target_id is not None:
            block.caption_target_id = target_id


def assign_reading_order(blocks: List[Block], page_width: float) -> List[Block]:
    """Assign ``reading_order`` to each block and attach captions, in place."""
    if not blocks:
        return []

    order = sort_reading_order(blocks)
    order_map = {idx: position for position, idx in enumerate(order)}

    for i, block in enumerate(blocks):
        block.reading_order = order_map.get(i, len(blocks))

    attach_captions(blocks)
    logger.debug("Assigned reading order to %d blocks", len(blocks))
    return blocks
