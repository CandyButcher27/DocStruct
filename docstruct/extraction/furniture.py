"""Find running headers, footers and page numbers.

Runs after text population, before chunking, over the whole document. A line in the top
or bottom margin is furniture when it is a page number, when its text (digits aside)
comes back at the same height on several pages, or, in a document too short to show
that, when it is small print set apart from the page. No model.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List

from docstruct import config
from docstruct.schema import Block, BoundingBox

_DIGITS_RE = re.compile(r"\d+")
_WS_RE = re.compile(r"\s+")
_PAGE_NUMBER_RE = re.compile(
    r"\W*(?:(?:page|p\.|pg\.?|\u092a\u0943\u0937\u094d\u0920|\u0baa\u0b95\u0bcd\u0b95\u0bae\u0bcd"
    r"|\u0c2a\u0c47\u0c1c\u0c40)\s*)?(?:\d{1,4}|[ivxl]{1,6})(?:\s*(?:/|of|-)\s*\d{1,4})?\W*",
    re.IGNORECASE,
)


# "Exhibit 1", "Exhibit 2" on consecutive pages are headings, not one running header.
NUMBERED_HEADING_RE = re.compile(r"(?!page\b)[a-z]+ #\W*(?:#\W*)?")


# "342  J. Smith et al. / Journal 105 (2005)" or the same with the number at the end.
_WITH_PAGE_NUMBER_RE = re.compile(r"\d{1,4}\s+\D.*|.*[^\W\d].*\s\d{1,4}")


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", _DIGITS_RE.sub("#", text.lower())).strip()


def _in_margin(block: Block) -> bool:
    band = config.FURNITURE_MARGIN * block.bbox.page_height
    return block.bbox.y1 <= band or block.bbox.y0 >= block.bbox.page_height - band


def _set_apart(block: Block, page: List[Block]) -> bool:
    """Whether blank space at least as high as the line parts it from the page."""
    if len(block.text.split()) > config.FURNITURE_MAX_WORDS:
        return False
    others = [b for b in page if b is not block and not _in_margin(b)]
    if not others:
        return False
    if block.bbox.y1 <= block.bbox.page_height / 2:
        gap = min(b.bbox.y0 for b in others) - block.bbox.y1
    else:
        gap = block.bbox.y0 - max(b.bbox.y1 for b in others)
    return gap >= config.FURNITURE_MIN_GAP * block.bbox.height / len(block.text.splitlines())


def _is_outermost(block: Block, page: List[Block], max_words: int = config.FURNITURE_MAX_WORDS) -> bool:
    return (
        len(block.text.split()) <= max_words
        and (all(b.bbox.y0 >= block.bbox.y1 for b in page if b is not block)
             or all(b.bbox.y1 <= block.bbox.y0 for b in page if b is not block))
    )


def _split_edge_numbered_lines(blocks: List[Block], usual: float) -> List[Block]:
    split = []
    changed = False
    for block in blocks:
        text = (block.text or "").splitlines()
        if block.label not in ("text", "header") or len(text) < 2:
            split.append(block)
            continue
        edge = 0 if block.bbox.y0 <= block.bbox.page_height / 2 else -1
        margin = config.FURNITURE_MARGIN * block.bbox.page_height
        if edge == 0 and block.bbox.y0 > margin or edge == -1 and block.bbox.y1 < block.bbox.page_height - margin:
            split.append(block)
            continue
        line = text[edge].strip()
        height = block.bbox.height / len(text)
        if (
            len(line.split()) > config.FURNITURE_MAX_WORDS
            or not _WITH_PAGE_NUMBER_RE.fullmatch(line)
            or height > config.FURNITURE_MAX_SIZE * usual
        ):
            split.append(block)
            continue
        cut = block.bbox.y0 + height if edge == 0 else block.bbox.y1 - height
        line_box = BoundingBox(
            block.bbox.x0, block.bbox.y0 if edge == 0 else cut,
            block.bbox.x1, cut if edge == 0 else block.bbox.y1,
            block.bbox.page_width, block.bbox.page_height,
        )
        body_box = BoundingBox(
            block.bbox.x0, cut if edge == 0 else block.bbox.y0,
            block.bbox.x1, block.bbox.y1 if edge == 0 else cut,
            block.bbox.page_width, block.bbox.page_height,
        )
        line_block = replace(block, bbox=line_box, block_id=f"{block.block_id}_furniture", text=line)
        body_text = "\n".join(text[1:] if edge == 0 else text[:-1])
        body = replace(block, bbox=body_box, text=body_text)
        changed = True
        split.extend((line_block, body) if edge == 0 else (body, line_block))
    if changed:
        split = sorted(split, key=lambda block: block.reading_order)
        for order, block in enumerate(split):
            block.reading_order = order
    return split


def mark_page_furniture(blocks: List[Block]) -> List[Block]:
    """Relabel running headers, footers and page numbers, in place."""
    if not config.STRIP_PAGE_FURNITURE:
        return blocks

    pages: Dict[int, List[Block]] = defaultdict(list)
    for block in blocks:
        if block.label == "figure" or (block.text or "").strip():
            pages[block.page_num].append(block)
    lines = [
        b for b in blocks
        if (b.text or "").strip() and _in_margin(b) and (
            b.label in ("text", "header")
            or b.label == "caption" and not re.match(config.CAPTION_PREFIX_PATTERN, b.text, re.IGNORECASE)
        )
        and len(b.text.splitlines()) <= 2 and not NUMBERED_HEADING_RE.fullmatch(_normalize(b.text))
    ]
    repeated: Dict[tuple, set] = defaultdict(set)
    for block in lines:
        # Both neighbouring bands, so that a line near the edge of one is not missed.
        band = block.bbox.y0 / config.FURNITURE_Y_TOLERANCE
        for near in (int(band - 0.5), int(band + 0.5)):
            repeated[_normalize(block.text), near].add(block.page_num)

    line_heights = [
        b.bbox.height / len(b.text.splitlines())
        for b in blocks if b.label == "text" and (b.text or "").strip() and not _in_margin(b)
    ]
    usual = statistics.median(line_heights) if line_heights else 0.0
    if len(pages) < config.FURNITURE_MIN_PAGES and usual:
        blocks = _split_edge_numbered_lines(blocks, usual)
        pages = defaultdict(list)
        for block in blocks:
            if block.label == "figure" or (block.text or "").strip():
                pages[block.page_num].append(block)
        lines = [
            b for b in blocks
            if (b.text or "").strip() and _in_margin(b) and (
                b.label in ("text", "header")
                or b.label == "caption" and not re.match(config.CAPTION_PREFIX_PATTERN, b.text, re.IGNORECASE)
            )
            and len(b.text.splitlines()) <= 2 and not NUMBERED_HEADING_RE.fullmatch(_normalize(b.text))
        ]
    for block in lines:
        band = block.bbox.y0 / config.FURNITURE_Y_TOLERANCE
        times = max(
            len(repeated[_normalize(block.text), near]) for near in (int(band - 0.5), int(band + 0.5))
        )
        small = block.bbox.height / len(block.text.splitlines()) <= config.FURNITURE_MAX_SIZE * usual
        numbered_long = (
            len(pages) < config.FURNITURE_MIN_PAGES
            and len(block.text.split()) <= config.FURNITURE_NUMBERED_MAX_WORDS
            and re.match(r"^\W*\d{1,6}\b", block.text.strip())
            and _is_outermost(block, pages[block.page_num], config.FURNITURE_NUMBERED_MAX_WORDS)
        )
        if (
            _PAGE_NUMBER_RE.fullmatch(block.text.strip())
            or numbered_long
            or small and (
                times >= config.FURNITURE_MIN_PAGES
                or len(pages) < config.FURNITURE_MIN_PAGES and (
                    _set_apart(block, pages[block.page_num])
                    or block.label == "text" and _WITH_PAGE_NUMBER_RE.fullmatch(block.text.strip())
                    and _is_outermost(block, pages[block.page_num])
                )
            )
        ):
            block.label = "furniture"
    return blocks
