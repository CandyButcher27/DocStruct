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
from typing import Dict, List, Sequence

from docstruct import config
from docstruct.schema import Block, BoundingBox

_DIGITS_RE = re.compile(r"\d+")
_YEAR_RE = re.compile(r"\b(?:19|20)\d\d\b")
_PUBLICATION_ID_RE = re.compile(
    r"\b10\.\d+/|\([A-Z]+-\d+\)|\b(?=[A-Z\d-]*[A-Z])[A-Z\d]+-[A-Z\d]+-\d+|^\d+-\d+\s"
)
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
        all(b.bbox.y0 >= block.bbox.y1 for b in page if b is not block)
        or all(b.bbox.y1 <= block.bbox.y0 for b in page if b is not block)
    )


def _numbered_content(line: str, block: Block, page: List[Block]) -> bool:
    year = _YEAR_RE.search(line)
    prefix = re.match(r"(?:\d+(?:-\d+)?|\([A-Z]+-\d+\))\s+", line)
    if not (year or prefix):
        return line.endswith((".", "?", "!")) and bool(_PUBLICATION_ID_RE.search(line))
    if _PAGE_NUMBER_RE.fullmatch(line) or not any(c.isalpha() for c in line):
        return False
    if line.endswith((".", "?", "!")):
        return True
    # Look for a day or issue number next to the year, not just another number anywhere.
    if year and (
        "©" in line or "/" in line or re.search(r"\d(?:st|nd|rd|th)?[., (]+$", line[:year.start()])
        or re.match(r"[) ,]+\d", line[year.end():])
    ):
        return False

    # A leading number alone can introduce a heading. Require independent layout evidence.
    box = block.bbox
    if line != block.text.strip() or not _in_margin(block) or line.split()[-1][0].islower():
        return True
    if prefix and box.y0 > box.page_height / 2 and _set_apart(block, page):
        if box.x1 <= box.page_width / 2 or _DIGITS_RE.search(line, prefix.end()):
            return False
    if not _numbered_line(line):
        return True
    if line.isupper() and _is_outermost(block, page):
        return False
    return not any(
        b.bbox.x0 >= box.x1 and b.bbox.y0 < box.y1 and b.bbox.y1 > box.y0
        and _in_margin(b) and _YEAR_RE.search(b.text or "") for b in page
    )


def _numbered_line(text: str) -> bool:
    words = text.split()
    if not 1 < len(words) <= config.FURNITURE_LONG_WORDS:
        return False
    for number, title in ((words[0], words[1]), (words[-1], words[0])):
        if (
            number.isdecimal() and not _YEAR_RE.fullmatch(number) and title[0].isupper()
            and (len(number) >= config.FURNITURE_MIN_DIGITS or text.isupper())
        ):
            return True
    return False


def _split_edges(block: Block, page: List[Block], ids: set[str]) -> List[Block]:
    rows = block.text.splitlines()
    box = block.bbox
    band = config.FURNITURE_MARGIN * box.page_height
    if len(rows) < 2 or (box.y0 >= band and box.y1 <= box.page_height - band):
        return [block]

    # Only the whole block has coordinates. Divide its height at the line boundaries.
    height = box.height / len(rows)

    def edge(side: str, bbox: BoundingBox, text: str) -> Block:
        key = f"{block.block_id}_{side}"
        while key in ids:
            key += "_"
        ids.add(key)
        return replace(
            block, block_id=key, label="furniture", text=text, bbox=bbox,
            caption_target_id=None, parts=None, table_data=None,
        )

    def joined(line: str) -> bool:
        line = line.strip()
        if _PAGE_NUMBER_RE.fullmatch(line):
            return bool(_DIGITS_RE.search(line) and not _YEAR_RE.fullmatch(line))
        if not _numbered_line(line) or _numbered_content(line, block, page):
            return False
        words = line.split()
        return len(words) == 2 or any(word[0].isupper() for word in words[1:-1])

    before, after = [], []
    if box.y0 < band and joined(rows[0]) and all(b.bbox.y1 > box.y0 for b in page):
        before.append(edge("top", replace(box, y1=box.y0 + height), rows.pop(0)))
        box = replace(box, y0=box.y0 + height)
    if (
        len(rows) > 1 and box.y1 > box.page_height - band and joined(rows[-1])
        and rows[-1].rstrip()[-1].isdigit() and all(b.bbox.y0 < box.y1 for b in page)
    ):
        after.append(edge("bottom", replace(box, y0=box.y1 - height), rows.pop()))
        box = replace(box, y1=box.y1 - height)
    if not before and not after:
        return [block]
    body = "\n".join(rows)
    if not body.strip():
        return before + after
    return [*before, replace(block, text=body, bbox=box), *after]


def _running_line(block: Block, page: List[Block], usual: float) -> bool:
    text = block.text.strip()
    rows = text.splitlines()
    box = block.bbox
    distance = min(box.y0, box.page_height - box.y1)
    if distance >= config.FURNITURE_NUMBERED_MARGIN * box.page_height:
        return False
    if len(rows) > config.FURNITURE_MAX_LINES or len(text.split()) > config.FURNITURE_LONG_WORDS:
        return False

    height = box.height / len(rows)
    if block.label == "header" and NUMBERED_HEADING_RE.fullmatch(_normalize(text)):
        return False
    numbered = _numbered_line(text) and (len(rows) == 1 or rows[-1].isdigit())
    dated = _YEAR_RE.search(text) and _DIGITS_RE.search(_YEAR_RE.sub("", text))
    if numbered and (dated or text.isupper()):
        return height <= config.FURNITURE_MASTHEAD_HEIGHT * box.page_height
    small = height <= config.FURNITURE_MAX_SIZE * usual
    if not small and height > config.FURNITURE_LINE_HEIGHT * box.page_height:
        return False
    if _PUBLICATION_ID_RE.search(text) or (dated and "©" in text):
        return True
    if not _in_margin(block):
        return False
    if numbered or (dated and len(rows) == 1 and any(c.isalpha() for c in text)):
        return True
    return (
        small and block.label == "text" and len(rows) == 1 and text[0].isupper()
        and not text.endswith((".", "?", "!")) and _is_outermost(block, page) and _set_apart(block, page)
    )


def _by_page(blocks: List[Block]) -> Dict[int, List[Block]]:
    pages: Dict[int, List[Block]] = defaultdict(list)
    for block in blocks:
        if block.label == "figure" or (block.text or "").strip():
            pages[block.page_num].append(block)
    return pages


def mark_page_furniture(
    blocks: List[Block], *, page_count: int | None = None, notes: Sequence[Block] = (),
) -> List[Block]:
    """Mark furniture and return the blocks, splitting off joined margin lines on short documents."""
    if not config.STRIP_PAGE_FURNITURE:
        return blocks

    if page_count is None:
        page_count = len({b.page_num for b in blocks})
    short = page_count < config.FURNITURE_MIN_PAGES
    pages = _by_page(blocks)
    candidates = blocks
    if short:
        ids = {b.block_id for b in [*blocks, *notes]}
        expanded = []
        for block in blocks:
            if block.label == "text" and (block.text or "").strip():
                expanded.extend(_split_edges(block, pages[block.page_num], ids))
            else:
                expanded.append(block)
        if len(expanded) != len(blocks):
            # Notes already occupy positions in the document but must not enter the margin tests.
            for order, block in enumerate(sorted([*expanded, *notes], key=lambda b: b.reading_order)):
                block.reading_order = order
        blocks = expanded
        pages = _by_page(blocks)
        candidates = [
            b for b in blocks if b.label not in ("text", "header") or not (b.text or "").strip()
            or not _numbered_content(b.text.strip().splitlines()[0].strip(), b, pages[b.page_num])
        ]

    lines = [
        b for b in candidates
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
    if short:
        for block in candidates:
            if block.label in ("text", "header") and (block.text or "").strip():
                if _running_line(block, pages[block.page_num], usual):
                    block.label = "furniture"
    for block in lines:
        # A title with a date on its own line can also be small and set apart.
        if short and "\n" in block.text and _YEAR_RE.search(block.text):
            continue
        band = block.bbox.y0 / config.FURNITURE_Y_TOLERANCE
        times = max(
            len(repeated[_normalize(block.text), near]) for near in (int(band - 0.5), int(band + 0.5))
        )
        small = block.bbox.height / len(block.text.splitlines()) <= config.FURNITURE_MAX_SIZE * usual
        if (
            _PAGE_NUMBER_RE.fullmatch(block.text.strip())
            or small and (
                times >= config.FURNITURE_MIN_PAGES
                or len(pages) < config.FURNITURE_MIN_PAGES
                and len(block.text.split()) <= config.FURNITURE_MAX_WORDS and (
                    _set_apart(block, pages[block.page_num])
                    or block.label == "text" and _WITH_PAGE_NUMBER_RE.fullmatch(block.text.strip())
                    and _is_outermost(block, pages[block.page_num])
                )
            )
        ):
            block.label = "furniture"
    return blocks
