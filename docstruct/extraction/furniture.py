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
from typing import Collection, Dict, List, Sequence

from docstruct import config
from docstruct.schema import Block, BoundingBox

_DIGITS_RE = re.compile(r"\d+")
_YEAR_RE = re.compile(r"\b(?:19|20)\d\d\b")
_ABBREVIATION_RE = re.compile(r"\b(?:et al|Co|No|Vol|ed|eds)\.$", re.IGNORECASE)
_COPYRIGHT_RE = re.compile(r"\u00a9|\bcopyright (?:\(c\) )?(?:19|20)\d\d\b|\ball rights reserved\b", re.IGNORECASE)
_CONFERENCE_RE = re.compile(r"\b[A-Z]+\s+['\u2019]\d\d,.*\d{4},\s+[A-Z]")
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


def _sentence(line: str, following: str = "") -> bool:
    line = line.strip()
    if _PAGE_NUMBER_RE.fullmatch(line):
        return False
    return (
        following.lstrip()[:1].islower() or line.endswith(("?", "!"))
        or line.endswith(".") and not (
            _ABBREVIATION_RE.search(line) or _CONFERENCE_RE.search(line) or _COPYRIGHT_RE.search(line)
        )
    )


def _has_sentence(text: str) -> bool:
    rows = text.strip().splitlines()
    return any(_sentence(line, following) for line, following in zip(rows, [*rows[1:], ""]))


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
            caption_target_id=None, parts=None, table_data=None, table_spans=None, header_rows=None,
        )

    def joined(line: str) -> bool:
        line = line.strip()
        if _PAGE_NUMBER_RE.fullmatch(line):
            return bool(_DIGITS_RE.search(line) and not _YEAR_RE.fullmatch(line))
        if not _numbered_line(line):
            return False
        words = line.split()
        return len(words) == 2 or any(word[0].isupper() for word in words[1:-1])

    before, after = [], []
    if (
        box.y0 < band and joined(rows[0]) and not _sentence(rows[0], rows[1])
        and all(b.bbox.y1 > box.y0 for b in page)
    ):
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
    if not any(row.strip() for row in rows):
        return before + after
    return [*before, replace(block, text="\n".join(rows), bbox=box), *after]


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
    if dated and "\u00a9" in text:
        return True
    if not _in_margin(block):
        return False
    if _PUBLICATION_ID_RE.search(text) or dated and _COPYRIGHT_RE.search(text):
        return True
    if numbered or (dated and len(rows) == 1 and any(c.isalpha() for c in text) and _is_outermost(block, page)):
        return True
    return (
        small and block.label == "text" and len(rows) == 1 and text[0].isupper()
        and not text.endswith((".", "?", "!")) and _is_outermost(block, page) and _set_apart(block, page)
    )


def _report_line(block: Block) -> bool:
    box = block.bbox
    rows = block.text.strip().splitlines()
    if not _in_margin(block) or box.height / len(rows) > config.FURNITURE_LINE_HEIGHT * box.page_height:
        return False
    if len(rows) > 1 and (len(rows) != 2 or not _PAGE_NUMBER_RE.fullmatch(rows[0])):
        return False
    # Tracking can leave a space between every pair of letters, even in the year.
    text = _WS_RE.sub("", block.text).lower()
    if "nextpage" in text and ("previouspage" in text or "contents" in text):
        return True
    if "annualreport" in text and _DIGITS_RE.search(text):
        return not _has_sentence(block.text)
    return text.endswith((",inc.", ",ltd.", ",corp.")) and all(
        not word[0].islower() or word.lower() in ("and", "of", "the")
        for word in rows[-1].split() if len(word) > 1
    )


def _by_page(blocks: List[Block]) -> Dict[int, List[Block]]:
    pages: Dict[int, List[Block]] = defaultdict(list)
    for block in blocks:
        if block.label == "figure" or (block.text or "").strip():
            pages[block.page_num].append(block)
    return pages


def mark_page_furniture(
    blocks: List[Block], *, page_count: int | None = None, notes: Sequence[Block] = (),
    read_pages: Collection[int] = (),
) -> List[Block]:
    """Mark furniture and return the blocks, splitting off joined margin lines on short documents."""
    if not config.STRIP_PAGE_FURNITURE:
        return blocks

    pages = _by_page(blocks)
    if page_count is None:
        page_count = len({b.page_num for b in blocks})
    short = page_count < config.FURNITURE_MIN_PAGES
    if short:
        ids = {b.block_id for b in [*blocks, *notes]}
        expanded = []
        for block in blocks:
            if block.label == "text" and (block.text or "").strip():
                parts = _split_edges(block, pages[block.page_num], ids)
                if (
                    len(parts) > 1 and block.page_num not in read_pages and _in_margin(block)
                    and len(block.text.split()) <= config.FURNITURE_LONG_WORDS
                    and not _has_sentence(block.text)
                    and any(b.label == "furniture" and b.text.strip().isdecimal() for b in parts)
                ):
                    for part in parts:
                        if part.text.lstrip()[:1].isupper():
                            part.label = "furniture"
                expanded.extend(parts)
            else:
                expanded.append(block)
        if expanded != blocks:
            # Notes already occupy positions in the document but must not enter the margin tests.
            for order, block in enumerate(sorted([*expanded, *notes], key=lambda b: b.reading_order)):
                block.reading_order = order
            blocks = expanded
            pages = _by_page(blocks)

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
    if short:
        targets = {b.caption_target_id for b in blocks if b.caption_target_id}
        for block in blocks:
            if (
                block.label == "figure" and block.page_num not in read_pages and block.block_id not in targets
                and _in_margin(block) and block.bbox.width >= config.FIGURE_BAND_WIDTH * block.bbox.page_width
                and any(c.isalpha() for c in block.text or "")
            ):
                block.label = "furniture"
            if block.label in ("text", "header") and (block.text or "").strip():
                if block.page_num not in read_pages and _report_line(block):
                    block.label = "furniture"
                elif (
                    block.page_num not in read_pages and block.label == "text"
                    and block.bbox.y1 <= config.FURNITURE_TITLE_INSET * block.bbox.page_height
                    and block.bbox.height <= config.FURNITURE_FINE_PRINT * block.bbox.page_height
                    and not _has_sentence(block.text) and _set_apart(block, pages[block.page_num])
                ):
                    block.label = "furniture"
                elif _running_line(block, pages[block.page_num], usual) and not _has_sentence(block.text):
                    block.label = "furniture"
    for block in lines:
        if short and block.label in ("text", "header") and _has_sentence(block.text):
            continue
        if (
            short and block.page_num not in read_pages and block.label == "header"
            and block.bbox.y1 <= config.FURNITURE_MARGIN * block.bbox.page_height
            and not _DIGITS_RE.search(block.text)
            and (
                block.bbox.y0 >= config.FURNITURE_TITLE_INSET * block.bbox.page_height
                or (block.font_size or 0) >= config.FURNITURE_TITLE_SIZE * block.bbox.page_height
            )
        ):
            continue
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
            or not _DIGITS_RE.search(block.text) and times >= max(
                config.FURNITURE_MIN_PAGES, min(config.FURNITURE_MANY_PAGES, config.FURNITURE_PAGE_SHARE * page_count)
            )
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
