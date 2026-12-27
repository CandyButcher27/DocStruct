"""Reading-order resolution and caption attachment over blocks.

The detector orders the text; this module places tables and figures among it.
Captions attach one-directionally (caption -> nearest figure/table) via
``caption_target_id``.
"""

from __future__ import annotations

import logging
import re
from typing import List, Optional

from docstruct import config
from docstruct.schema import Block, BoundingBox

logger = logging.getLogger(__name__)

_TABLE_WORD_RE = re.compile(
    r"\s*(?:tab|\u0924\u093e\u0932\u093f\u0915\u093e|\u0938\u093e\u0930\u0923\u0940"
    r"|\u0b85\u0b9f\u0bcd\u0b9f\u0bb5\u0ba3\u0bc8|\u0c2a\u0c1f\u0c4d\u0c1f\u0c3f\u0c15)",
    re.IGNORECASE,
)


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


def _space_between(a: BoundingBox, b: BoundingBox) -> float:
    across = max(a.x0 - b.x1, b.x0 - a.x1, 0.0)
    down = max(a.y0 - b.y1, b.y0 - a.y1, 0.0)
    return (across**2 + down**2) ** 0.5


def _caption_candidates(caption: Block, blocks: List[Block]) -> list[tuple]:
    wanted = "table" if _TABLE_WORD_RE.match(caption.text or "") else "figure"
    return sorted(
        (block.label != wanted, space, -_x_iou(caption.bbox, block.bbox), i, block.block_id)
        for i, block in enumerate(blocks)
        if block.label in ("figure", "table")
        and (space := _space_between(caption.bbox, block.bbox)) <= config.CAPTION_MAX_DISTANCE
    )


def find_caption_target(caption: Block, blocks: List[Block]) -> Optional[str]:
    near = _caption_candidates(caption, blocks)
    return near[0][-1] if near else None


def attach_captions(blocks: List[Block]) -> None:
    """Set ``caption_target_id`` on every caption block in place."""
    numbered = []
    for block in blocks:
        if block.label != "caption":
            continue
        if re.match(config.CAPTION_PREFIX_PATTERN, block.text or "", re.IGNORECASE):
            near = [item for item in _caption_candidates(block, blocks) if not item[0]]
            block.caption_target_id = None
            if near:
                numbered.append((near, block))
        else:
            block.caption_target_id = find_caption_target(block, blocks)

    claimed = set()
    for near, block in sorted(numbered, key=lambda pair: (len(pair[0]), pair[0][0])):
        for *_, target in near:
            if target not in claimed:
                block.caption_target_id = target
                claimed.add(target)
                break


def assign_reading_order(blocks: List[Block], page_width: float) -> List[Block]:
    """Assign ``reading_order`` to each block, in place."""
    if not blocks:
        return []

    order = sort_reading_order(blocks)
    order_map = {idx: position for position, idx in enumerate(order)}

    for i, block in enumerate(blocks):
        block.reading_order = order_map.get(i, len(blocks))

    logger.debug("Assigned reading order to %d blocks", len(blocks))
    return blocks
