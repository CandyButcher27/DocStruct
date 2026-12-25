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
from typing import Dict, List

from docstruct import config
from docstruct.schema import Block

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


def _is_outermost(block: Block, page: List[Block]) -> bool:
    return (
        len(block.text.split()) <= config.FURNITURE_MAX_WORDS
        and (all(b.bbox.y0 >= block.bbox.y1 for b in page if b is not block)
             or all(b.bbox.y1 <= block.bbox.y0 for b in page if b is not block))
    )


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
    for block in lines:
        band = block.bbox.y0 / config.FURNITURE_Y_TOLERANCE
        times = max(
            len(repeated[_normalize(block.text), near]) for near in (int(band - 0.5), int(band + 0.5))
        )
        small = block.bbox.height / len(block.text.splitlines()) <= config.FURNITURE_MAX_SIZE * usual
        if (
            _PAGE_NUMBER_RE.fullmatch(block.text.strip())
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
