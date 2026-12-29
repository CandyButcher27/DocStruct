"""Rules-based geometry detector (pdfplumber).

Produces ``List[Proposal]`` from a PDF using document-agnostic rules: font-size
ranking for headers (no hardcoded section names), column splitting at real gutters
(:mod:`docstruct.geometry.columns`, no fixed column count), ruled tables, tables found
from their words (:mod:`docstruct.geometry.tables`), and graphic-cluster figure
detection. Coordinates are top-left (pdfplumber ``top``/``bottom``).
"""

from __future__ import annotations

import logging
import math
import re
import statistics
import unicodedata
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Any, Dict, List

import numpy as np

from docstruct import config
from docstruct.chunking.hierarchy_builder import numbering_depth
from docstruct.extraction.table_extractor import find_tables
from docstruct.geometry.columns import group_rows
from docstruct.geometry.labels import LabelRegion, label_regions
from docstruct.geometry.table_breaks import TableEnd, continues_grid
from docstruct.geometry.tables import find_banded_tables, find_text_tables, is_table_title
from docstruct.schema import BoundingBox, Proposal
from docstruct.utils.geometry import bbox_intersection_area, bbox_overlap

_log = logging.getLogger(__name__)
_CODE_OR_CONTENTS_RE = re.compile(r"^>>>|^\.\.\. |(?:\.\s*){3,}\d+\s*$")


@dataclass
class _Line:
    words: List[Dict[str, Any]]
    x0: float
    x1: float
    top: float
    bottom: float
    size: float
    bold: bool
    text: str


def _to_bbox(x0, top, x1, bottom, page) -> BoundingBox:
    return BoundingBox(x0, top, x1, bottom, page.width, page.height)


def _words_bbox(words: List[Dict[str, Any]], page) -> BoundingBox:
    return _to_bbox(
        min(w["x0"] for w in words),
        min(w["top"] for w in words),
        max(w["x1"] for w in words),
        max(w["bottom"] for w in words),
        page,
    )


def _inside(inner: BoundingBox, outer: BoundingBox) -> bool:
    """Whether most of ``inner`` lies in ``outer``."""
    return bbox_intersection_area(inner, outer) > 0.5 * inner.area


def _lines(rows: List[List[Dict[str, Any]]]) -> List[_Line]:
    result: List[_Line] = []
    for group in rows:
        sizes = [w.get("size", 0.0) for w in group if w.get("size")]
        bolds = [
            any(m in (w.get("fontname", "") or "").lower() for m in config.BOLD_FONT_MARKERS)
            for w in group
        ]
        result.append(
            _Line(
                words=group,
                x0=min(w["x0"] for w in group),
                x1=max(w["x1"] for w in group),
                top=min(w["top"] for w in group),
                bottom=max(w["bottom"] for w in group),
                size=statistics.median(sizes) if sizes else 0.0,
                bold=sum(bolds) > len(bolds) / 2,
                text=" ".join(w["text"] for w in group),
            )
        )
    return result


def _is_caption(text: str) -> bool:
    return re.match(config.CAPTION_PREFIX_PATTERN, text, re.IGNORECASE) is not None


_WORD_RE = re.compile(r"[^\W\d_]{3}|[^\W\d_\x00-\x7f]{2}")
_NAME_RE = re.compile(r"(?:[A-Z][a-z]+\s+|[A-Z]\.\s*)[A-Z]\.\s+[A-Z][\w'’\-]+")


def _reads_as_title(line: _Line, body_median: float) -> bool:
    """Not a formula, a number, or the rest of a sentence."""
    text = line.text.strip()
    if not _WORD_RE.search(text) or any(unicodedata.category(c) == "Sm" and c not in "+|~<>" for c in text):
        return False
    solid = [c for c in text if not c.isspace()]
    # Vowel signs of Indian scripts are marks, not letters.
    if sum(unicodedata.category(c)[0] in "LM" for c in solid) < config.HEADER_MIN_LETTERS * len(solid):
        return False
    return not text[0].islower() or line.size >= config.OCR_SURE_HEADER * body_median


def _line_kind(line: _Line, body_median: float) -> str:
    if not _reads_as_title(line, body_median):
        return "body"
    # OCR gives type sizes with an error, enough to make a heading of any line.
    read = any(w.get("drawn", 0) is None for w in line.words[:1])
    ratio = config.OCR_HEADER_RATIO if read else config.HEADER_SIZE_RATIO
    if body_median > 0 and line.size > body_median * ratio:
        return "header"
    # A short, fully-bold line at body size is a numbered/styled section header.
    if (
        line.bold
        and len(line.words) <= config.HEADER_MAX_WORDS
        and (body_median == 0 or line.size >= body_median * (1 if read else config.HEADER_BOLD_RATIO))
    ):
        return "header"
    return "body"


_CAPTION_START_RE = re.compile(
    config.CAPTION_PREFIX_PATTERN + r"[a-z]?\s*(?:[.:|\-\u2013\u2014]|$)", re.IGNORECASE
)
_FIGURE_NUMBER = re.compile(r"fig(?:ure)?\.?\s*\d+", re.IGNORECASE)
_TABLE_NUMBER = re.compile(r"table\s*\d", re.IGNORECASE)
_PROSE_REFERENCE = re.compile(
    r"(?i:fig(?:ure)?\.?|table)\s*\d+(?:\s*(?:shows|lists|displays|considers)|\.\s*It\s*(?:shows|gives|is|was|can)"
    r"|\s*[-\u2010-\u2015]\s*(?i:figure\s+supplement)\b(?!\s*\d+\s*[.:|]\s*[A-Z])|[),])"
)
# Also with its spaces lost, as in "Fig.3Growth over time"; "Fig. 3A" is a panel.
_FIGURE_TITLE = re.compile(r"(?i:fig(?:ure)?\.?)\s*\d+(?:\s+[A-Z|]|[A-Z][a-z])")


def _opens_caption(line: _Line, kind: str, new: bool) -> bool:
    """Whether a caption begins with this line. "Table 3 shows" within a paragraph does
    not; "Table 3: Results" does anywhere, and so does "Table 3 Results" in bold or on
    its own."""
    if _PROSE_REFERENCE.match(line.text):
        return False
    if _CAPTION_START_RE.match(line.text):
        return True
    return (new or kind == "header") and _is_caption(line.text)


def _is_run_in_title(line: _Line, above: _Line | None, below: _Line | None, column: _Line, usual: float) -> bool:
    """A heading that only its place gives away: a few words on a line of their own,
    with space above, over a paragraph."""
    width = column.x1 - column.x0
    text = line.text.strip()
    digital = line.words[0].get("drawn", 0) is not None
    return (
        below is not None
        and len(line.words) <= config.HEADER_PLAIN_WORDS
        and line.x1 - line.x0 <= config.HEADER_PLAIN_WIDTH * width
        and below.x1 - below.x0 >= config.HEADER_PLAIN_BELOW * width
        and (text[:1].isupper() or text[:1].isdigit())
        and any(c.isalpha() for c in text)
        and text[-1:].isalnum()
        and (not digital or not _NAME_RE.fullmatch(text))
        and (above is None or line.top - above.bottom >= max(line.top - below.bottom, 0) + config.HEADER_PLAIN_GAP * usual)
        and (
            abs(line.x0 - column.x0) <= 3 * line.size
            or digital and text.istitle() and below.x0 < line.x0 and line.x1 < below.x1
            and below.text[:1].isupper() and len(below.words) >= config.HEADER_BODY_WORDS
            and line.words[0].get("fontname") == below.words[0].get("fontname")
        )
    )


def _is_face_title(line: _Line, below: _Line, following: _Line, body_median: float) -> bool:
    title = line.words[0].get("fontname")
    face = below.words[0].get("fontname")
    return (
        bool(title and face) and title != face and face == following.words[0].get("fontname")
        and not any(marker in face.lower() for marker in config.HEADER_ITALIC_MARKERS)
        and all(w.get("fontname") == title for w in line.words)
        and line.size >= config.HEADER_FACE_RATIO * body_median
        and len(line.words) <= config.HEADER_MAX_WORDS and _reads_as_title(line, body_median)
        and line.text.rstrip()[-1:] not in ",;:.-" and line.x0 <= below.x0 + config.TEXT_X_TOLERANCE_RATIO * line.size
        and below.text[:1].isupper() and len(below.words) >= config.HEADER_BODY_WORDS
        and config.HEADER_FACE_GAP * body_median <= below.top - line.bottom <= config.PARAGRAPH_GAP_FACTOR * body_median
    )


def _is_two_line_title(first: _Line, last: _Line, below: _Line, column: _Line) -> bool:
    width = column.x1 - column.x0
    return (
        first.text[:1].isupper() and ":" not in first.text and last.text.endswith(":") and below.text[:1].isupper()
        and len(first.words) + len(last.words) <= config.HEADER_MAX_WORDS
        and first.words[0].get("fontname") == last.words[0].get("fontname")
        and abs(first.x0 - last.x0) <= config.TEXT_X_TOLERANCE_RATIO * first.size
        and last.x1 - last.x0 <= config.HEADER_PLAIN_WIDTH * width
        and below.x1 - below.x0 >= config.HEADER_PLAIN_BELOW * width
        and below.top - last.bottom > last.top - first.bottom
    )


def _is_numbered_title(line: _Line) -> bool:
    """A section number with its dot, in bold or italic: "B. Anarchical A-terms"."""
    face = (line.words[0].get("fontname") or "").lower()
    return (
        "." in line.text.split()[0]
        and numbering_depth(line.text) is not None
        and len(line.words) <= config.HEADER_RUN_MAX_WORDS
        and _WORD_RE.search(line.text) is not None
        and (line.bold or any(m in face for m in config.HEADER_ITALIC_MARKERS))
    )


def _is_title_line(line: _Line, column: _Line) -> bool:
    """A heading set in the size and weight of the text: capitals or a section number on
    a short line of its own."""
    if len(line.words) > config.HEADER_MAX_WORDS or line.text.rstrip()[-1:] in ",;.:-":
        return False
    if line.x1 - line.x0 > config.HEADER_MAX_WIDTH * (column.x1 - column.x0):
        return False
    letters = [c for c in line.text if c.isalpha() and c.upper() != c.lower()]
    if len(letters) < config.HEADER_MIN_CAPITALS or not all(c.isupper() for c in letters):
        return False
    # Capitals flush left may be a label or a code; centred ones are a heading, and so are
    # numbered ones.
    middle = abs((line.x0 + line.x1) - (column.x0 + column.x1)) / 2
    centred = middle <= 2 * line.size and line.x0 - column.x0 > 2 * line.size
    return centred or numbering_depth(line.text) is not None


def _is_styled_title(line: _Line, above: _Line | None, below: _Line | None, body_median: float, spaced: bool) -> bool:
    """Headings that look unlike a title but are set apart by type and space."""
    text = line.text.strip()
    if spaced and line.bold and len(line.words) == 1 and text[:1].islower() and line.size > config.HEADER_SIZE_RATIO * body_median:
        return True  # the name of a command
    if below is None or len(line.words) > config.HEADER_MAX_WORDS:
        return False
    if spaced and len(text) == 1 and text.isupper() and (line.bold or below.text.startswith("\u2022")):
        return True  # a letter of an index
    # Bold in small type, over text that is no smaller. At the top it is a running header.
    if not (
        line.bold and _WORD_RE.search(text) and line.top > config.HEADER_SMALL_TOP * body_median
        and line.size < config.HEADER_BOLD_RATIO * body_median and below.size >= line.size
    ):
        return False
    if text.isupper():
        return spaced or above is not None and above.bold and above.text.isupper()
    return (
        spaced and below.text[:1].isupper() and text[-1:].isalpha() and line.size < below.size
        and line.words[0].get("fontname") == below.words[0].get("fontname")
    )


def _is_read_title(run: List[_Line], below: _Line | None, body_median: float, reach: float) -> bool:
    """Whether lines of a scan, with space above and below them, are a heading. The size and
    weight that OCR gives to a single line are too rough to tell; those of all together do."""
    text = " ".join(l.text.strip() for l in run)
    count = sum(len(l.words) for l in run)
    if (
        len(run) > config.OCR_TITLE_LINES or not 1 < count <= config.OCR_TITLE_WORDS
        or not re.search(r"[^\W_][)\]?!\"'\u201d\u2019]*$", text)
        or not (text[0].isupper() or text[0].isdigit() or text[0] in "[(")
        or not _reads_as_title(replace(run[0], text=text), body_median)
        or any(_is_caption(l.text) for l in run)
        or run[0].size > config.OCR_HEADER_RATIO * run[-1].size  # a heading and its text
    ):
        return False
    large = max(l.size for l in run) >= config.OCR_SURE_HEADER * body_median
    if below and not large and below.top - run[-1].bottom > reach:
        return False
    size = statistics.median(l.size for l in run)
    if size >= config.OCR_TITLE_RATIO * body_median:
        return True
    # A place or a rubric in small capitals over the line that sums the article up.
    if len(run) > 1 and run[0].text.isupper() and all(l.size >= config.OCR_HEADER_RATIO * run[0].size for l in run[1:]):
        return True
    capitals = text.isupper() and sum(c.isalpha() for c in text) >= config.HEADER_MIN_CAPITALS
    return size >= config.OCR_TITLE_STYLED * body_median and (capitals or 2 * sum(l.bold for l in run) > len(run))


def _read_titles(
    lines: List[_Line], body_median: float, median_line_height: float, page_height: float
) -> Dict[int, int]:
    """Position of each line that belongs to a heading, with the position of its first line."""
    starts = [0] + [
        n for n, (above, line) in enumerate(zip(lines, lines[1:]), 1)
        if line.top - above.bottom >= config.OCR_TITLE_GAP * max(median_line_height, above.bottom - above.top)
    ]
    reach = config.OCR_TITLE_REACH * median_line_height
    band = config.FURNITURE_MARGIN * page_height
    titles = {}
    for start, end in zip(starts, [*starts[1:], len(lines)]):
        below = lines[end] if end < len(lines) else None
        # With nothing below it, a line in the margin is a running header.
        if below is None and not band <= lines[start].top <= lines[end - 1].bottom <= page_height - band:
            continue
        if _is_read_title(lines[start:end], below, body_median, reach):
            titles.update(dict.fromkeys(range(start, end), start))
    return titles


def _larger_titles(lines: List[_Line], body_median: float, height: float) -> Dict[int, int]:
    titles = {}
    for start, first in enumerate(lines):
        face = first.words[0].get("fontname")
        if not face or first.size * config.HEADER_BOLD_RATIO <= body_median:
            continue
        if start and first.top - lines[start - 1].bottom < config.HEADER_PLAIN_GAP * height:
            continue
        if not _reads_as_title(first, body_median) or _is_caption(first.text) or _CODE_OR_CONTENTS_RE.search(first.text):
            continue
        end = start + 1
        while end < len(lines) and end - start <= config.HEADER_MAX_LINES:
            below = lines[end]
            if below.words[0].get("fontname") != face or not math.isclose(below.size, first.size):
                break
            end += 1
        if end == len(lines) or end - start > config.HEADER_MAX_LINES:
            continue
        if (
            below.words[0].get("fontname") != face and below.size < first.size * config.HEADER_BOLD_RATIO
            and below.size >= body_median * config.HEADER_BOLD_RATIO
            and below.text[:1].isupper() and lines[end - 1].text.rstrip()[-1:] not in ",;.-"
            and sum(len(line.words) for line in lines[start:end]) <= config.HEADER_RUN_MAX_WORDS
        ):
            titles.update(dict.fromkeys(range(start, end), start))
    return titles


def _is_edge_line(line: _Line, other: _Line, page_height: float) -> bool:
    """Whether ``line`` stands in the margin of the page with blank space before ``other``."""
    band = config.FURNITURE_MARGIN * page_height
    if line.bottom > band and line.top < page_height - band:
        return False
    top = line.bottom <= band
    # The first line of a scanned form or letter is often its title.
    if top and line.words[0].get("drawn", 0) is None:
        return False
    gap = other.top - line.bottom if top else line.top - other.bottom
    return gap >= config.FURNITURE_MIN_GAP * (line.bottom - line.top)


def _group_lines_into_blocks(
    lines: List[_Line], body_median: float, median_line_height: float, page_height: float = 0.0, figures=()
) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    current: Dict[str, Any] | None = None
    column = max(lines, key=lambda l: l.x1 - l.x0, default=None)

    lines = sorted(lines, key=lambda l: l.top)
    pitches = [b.bottom - a.bottom for a, b in zip(lines, lines[1:]) if b.bottom > a.bottom]
    pitch = statistics.median(pitches) if pitches else 0.0
    read = bool(lines) and lines[0].words[0].get("drawn", 0) is None
    play = 1.2 if read else 1.05
    if read and body_median:
        titles = _read_titles(lines, body_median, median_line_height, page_height)
    else:
        titles = _larger_titles(lines, body_median, median_line_height) if body_median else {}
    for n, line in enumerate(lines):
        kind = _line_kind(line, body_median)
        if (
            read and kind == "header" and current and current["kind"] == "body"
            and line.bottom - lines[n - 1].bottom <= config.OCR_TIGHT_PITCH * pitch
            and line.size < config.OCR_SURE_HEADER * body_median
        ):
            kind = "body"
        above = lines[n - 1] if n else None
        below = lines[n + 1] if n + 1 < len(lines) else None
        far = above is None or line.top - above.bottom > config.PARAGRAPH_GAP_FACTOR * median_line_height
        space = config.HEADER_PLAIN_GAP * median_line_height
        spaced = above is None or line.top - above.bottom >= space
        separated = spaced or below is not None and below.top - line.bottom >= space
        # Labels of the plot stand right above it, in another size than a caption's small print.
        under_plot = _FIGURE_TITLE.match(line.text) and (
            above is not None and line.size * play < body_median and _has_short_pieces(above.words)
            and max(line.size, above.size) > play * min(line.size, above.size)
            or any(
                0 <= line.top - f.y1 <= config.CAPTION_MAX_DISTANCE and line.x0 < f.x1 and line.x1 > f.x0
                for f in figures
            )
        )
        if _opens_caption(line, kind, far or under_plot):
            kind = "caption"
        elif current and current["kind"] == "caption" and not far and (
            line.size <= play * above.size
            or _FIGURE_NUMBER.fullmatch(above.text) and abs(line.x0 - above.x0) <= line.size
            and line.top - above.bottom <= config.CAPTION_LINE_GAP * line.size
        ):
            kind = "caption"
        elif not read and (
            _CODE_OR_CONTENTS_RE.search(line.text)
            or below and re.search(r"\s\d+$", line.text) and re.search(r"(?:\.\s*){3,}", below.text)
        ):
            kind = "body"
        elif (
            not read and kind == "body" and current and current["kind"] == "body"
            and len(current["lines"]) == 1 and not far and below and _is_two_line_title(above, line, below, column)
        ):
            current["kind"] = kind = "title"
        elif (
            not read and kind == "body" and n + 2 < len(lines)
            and (spaced or line.bold and current["kind"] == "header" and line.size < above.size)
            and _is_face_title(line, below, lines[n + 2], body_median)
        ):
            kind = "title"
        elif not read and kind == "body" and _is_styled_title(line, above, below, body_median, spaced):
            kind = "header"
        elif not read and kind == "body" and separated and _is_numbered_title(line):
            kind = "title"
        elif (
            not read and current and current["kind"] == "title" and not far
            and numbering_depth(current["lines"][0].text) is not None
            and above.bold and line.bold and line.text.isupper() and above.text.isupper()
            and line.words[0].get("fontname") == above.words[0].get("fontname")
        ):
            kind = "title"  # its second line
        elif _is_title_line(line, column) or kind == "body" and _is_run_in_title(
            line, above, below, column, median_line_height
        ):
            kind = "title"  # apart from the lines below, whatever their size
        if n in titles:
            kind = "header"
        elif (
            not read and kind == "header" and below and below.text[:1].islower()
            and below.top - line.bottom < space and line.size == below.size
            and line.x1 - line.x0 >= config.HEADER_PLAIN_BELOW * (column.x1 - column.x0)
            and len(line.words) >= config.HEADER_BODY_WORDS and not line.text.isupper()
            and _line_kind(below, body_median) == "body"
        ):
            kind = "body"
        elif (
            read and kind == "header" and below and below.top - line.bottom < config.OCR_TITLE_GAP * median_line_height
            and _line_kind(below, body_median) != "header"
            and (
                line.text.rstrip()[-1:] in "-,"
                or not line.bold and (line.text.rstrip()[-1:] == "." or below.text.lstrip()[:1].islower())
            )
        ):
            kind = "body"  # it goes on in the next line
        if current is None:
            current = {"kind": kind, "lines": [line], "sure": n in titles}
            continue

        gap = line.top - current["lines"][-1].bottom
        same_kind = kind == current["kind"]
        close_gap = gap <= config.PARAGRAPH_GAP_FACTOR * median_line_height
        if kind == "caption" and _opens_caption(line, "body", False):
            same_kind = False  # the next caption
        header_ok = current["kind"] in ("body", "caption") or len(current["lines"]) < config.HEADER_MAX_LINES

        if page_height and kind == "body" and (
            _is_edge_line(line, above, page_height) or _is_edge_line(above, line, page_height)
        ):
            close_gap = False
        if n in titles or n - 1 in titles:
            header_ok = titles.get(n) == titles.get(n - 1)
            same_kind = same_kind and header_ok
            close_gap = close_gap or header_ok
        if same_kind and close_gap and header_ok:
            current["lines"].append(line)
        else:
            blocks.append(current)
            current = {"kind": kind, "lines": [line], "continues": same_kind and close_gap, "sure": n in titles}

    if current is not None:
        blocks.append(current)
    if not read:
        _demote_directory(blocks, body_median)
    return _demote_paragraphs(blocks, body_median)


def _demote_directory(blocks: List[Dict[str, Any]], body_median: float) -> None:
    entries = []
    for block, detail in zip(blocks, blocks[1:]):
        line = block["lines"][0]
        below = detail["lines"][0]
        if (
            block["kind"] in ("header", "title") and len(block["lines"]) == 1
            and detail["kind"] == "body" and line.x0 < below.x0 and line.size <= body_median
            and below.top - line.bottom < config.HEADER_FACE_GAP * body_median
        ):
            entries.append(block)
    initials = sum(bool(_NAME_RE.match(b["lines"][0].text)) for b in entries)
    if initials >= config.HEADER_DIRECTORY_NAMES:
        for entry in entries:
            entry["kind"] = "body"


def _demote_paragraphs(blocks: List[Dict[str, Any]], body_median: float) -> List[Dict[str, Any]]:
    """Turn a long unbroken run of heading-like lines into body text.

    On a page of mostly small print, the normal paragraphs are the large text. A real
    heading on top of them differs in size or weight from the bulk of the run.
    """
    runs: List[List[Dict[str, Any]]] = []
    for block in blocks:
        if block.get("continues"):
            runs[-1].append(block)
        else:
            runs.append([block])
    out: List[Dict[str, Any]] = []
    for run in runs:
        lines = [l for b in run for l in b["lines"]]
        words = Counter()
        for l in lines:
            words[round(l.size), l.bold] += len(l.words)
        style, count = words.most_common(1)[0]
        sentence = lines[-1].text.rstrip().endswith(".") and len(lines) > 1
        small = style[0] < config.HEADER_LONG_RATIO * body_median and not style[1]
        limit = config.HEADER_MAX_WORDS if sentence or small else config.HEADER_RUN_MAX_WORDS
        if run[0]["kind"] != "header" or run[0].get("sure") or count <= limit:
            out += run
            continue
        start = next(i for i, l in enumerate(lines) if (round(l.size), l.bold) == style)
        if start:
            out.append({"kind": "header", "lines": lines[:start]})
        out.append({"kind": "body", "lines": lines[start:]})
    return out


def _is_pull_quote(lines: List[_Line]) -> bool:
    """A sentence of the text repeated in large type, which names no section."""
    return (
        lines[0].text.lstrip()[:1] in "\u201c\u201e\u00ab\""
        and sum(len(l.words) for l in lines) >= config.QUOTE_MIN_WORDS
    )


def _is_picture_text(
    lines: List[_Line], box: BoundingBox, body_median: float, figures: List[BoundingBox]
) -> bool:
    """Small print right under a picture and no wider than it, as in magazines."""
    size = statistics.median(l.size for l in lines)
    if sum(len(l.words) for l in lines) > config.CAPTION_MAX_WORDS or size >= config.CAPTION_MAX_SIZE * body_median:
        return False
    return any(
        -0.5 * size <= box.y0 - f.y1 <= config.CAPTION_MAX_GAP * size
        and f.x0 - size <= box.x0 and box.x1 <= f.x1 + size
        for f in figures
    )


def _cluster_graphics(boxes: List[tuple], gap: float) -> List[tuple]:
    """Merge graphic primitives whose boxes come within ``gap`` into figure regions.

    Primitives starting in one gap-sized cell already touch within the gap.
    Seed one cluster per occupied cell, then repeatedly merge any two clusters that
    are within ``gap`` until no pair is — a fixed point. A single greedy pass is
    order-dependent and non-transitive: two clusters that only grow into overlap
    after both have absorbed other primitives never merge, so figure fragmentation
    would depend on primitive order in the PDF stream. The fixed point removes that.
    """
    if not boxes or len(boxes) > config.FIGURE_CLUSTER_MAX_PRIMITIVES:
        return []
    if gap > 0:
        cells = {}
        for box in boxes:
            left, y, right, end = box
            key = math.floor(left / gap), math.floor(y / gap)
            if key not in cells:
                if len(cells) >= config.FIGURE_CLUSTER_MAX_CELLS:
                    return []
                cells[key] = box
                continue
            a, b, c, d = cells[key]
            cells[key] = min(a, left), min(b, y), max(c, right), max(d, end)
        boxes = list(cells.values())
    elif len(boxes) > config.FIGURE_CLUSTER_MAX_CELLS:
        return []
    x0, top, x1, bottom = np.array(boxes, dtype=float).T
    alive = np.ones(len(boxes), dtype=bool)

    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            while alive[i]:
                near = alive & ~(
                    (x1[i] < x0 - gap) | (x0[i] > x1 + gap)
                    | (bottom[i] < top - gap) | (top[i] > bottom + gap)
                )
                near[: i + 1] = False
                if not near.any():
                    break
                x0[i], top[i] = min(x0[i], x0[near].min()), min(top[i], top[near].min())
                x1[i], bottom[i] = max(x1[i], x1[near].max()), max(bottom[i], bottom[near].max())
                alive[near] = False
                merged = True
    return [tuple(c) for c in np.stack([x0, top, x1, bottom], axis=1)[alive].tolist()]


def _has_filled_rows(table, chars: List[Dict[str, Any]]) -> bool:
    """Whether at least TABLE_MIN_ROWS rows hold text in two or more cells.

    Shaded paragraphs, highlighted words and chart bars also form "tables" of boxes.
    """
    x0, top, x1, bottom = table.bbox
    points = sorted(
        ((c["top"] + c["bottom"]) / 2, (c["x0"] + c["x1"]) / 2)
        for c in chars
        if not c["text"].isspace()
        and c["x1"] > x0 and c["x0"] < x1 and c["bottom"] > top and c["top"] < bottom
    )
    filled = 0
    for row in table.rows:
        lo = bisect_left(points, (row.bbox[1],))
        hi = bisect_left(points, (row.bbox[3], float("inf")))
        xs = sorted(x for _, x in points[lo:hi])
        cells = sum(bisect_left(xs, c[0]) < bisect_right(xs, c[2]) for c in row.cells if c)
        filled += cells > 1
        if filled >= config.TABLE_MIN_ROWS:
            return True
    return False


def _misses_column(rows: List[List[Dict[str, Any]]], ruled: BoundingBox) -> bool:
    """Whether many rows of the ruled table go on outside it, as unruled labels do."""
    covered = beside = 0
    for row in rows:
        inside = [
            ruled.x0 <= (w["x0"] + w["x1"]) / 2 <= ruled.x1
            for w in row
            if ruled.y0 <= (w["top"] + w["bottom"]) / 2 <= ruled.y1
        ]
        covered += any(inside)
        beside += any(inside) and not all(inside)
    return beside > 0 and beside >= config.TABLE_COLUMN_FILL * covered


def _is_drawing(words: List[Dict[str, Any]], box: BoundingBox, page) -> bool:
    """Whether the words on a graphic are its labels, and not prose on a coloured box.

    Labels, axis ticks and legends are short pieces; a sidebar or a slide has lines of
    words that run on.
    """
    if not words:
        return True
    if box.area > config.FIGURE_MAX_AREA_RATIO * page.width * page.height:
        return False
    return _has_short_pieces(words)


def _has_short_pieces(words: List[Dict[str, Any]]) -> bool:
    em = statistics.median(w["bottom"] - w["top"] for w in words)
    pieces: List[int] = []
    for row in group_rows(words):
        reach = float("-inf")
        for w in row:
            if w["x0"] - reach > config.FIGURE_LABEL_GAP * em:
                pieces.append(0)
            pieces[-1] += 1
            reach = max(reach, w["x1"])
    running = sum(n for n in pieces if n > config.FIGURE_LABEL_WORDS)
    return running <= config.FIGURE_MAX_PROSE_SHARE * len(words)


def _is_edge_band(g: Dict[str, Any], words: List[Dict[str, Any]], page) -> bool:
    """A strip of colour along the top or bottom edge, printed over with the running header."""
    band = config.FURNITURE_NUMBERED_MARGIN * page.height
    width = g["x1"] - g["x0"]
    height = g["bottom"] - g["top"]
    tab = (
        g["object_type"] != "image" and g["bottom"] <= band
        and config.GUTTER_MAX_RULE_HEIGHT < height <= min(width, config.FIGURE_HEADER_HEIGHT)
    )
    return (
        (g["bottom"] <= band or g["top"] >= page.height - band)
        and (tab or width >= config.FIGURE_BAND_WIDTH * page.width)
        and any(
            g["x0"] <= (w["x0"] + w["x1"]) / 2 <= g["x1"] and g["top"] <= (w["top"] + w["bottom"]) / 2 <= g["bottom"]
            for w in words
        )
    )


def _picture_marks(everything, words, page):
    strips = {id(g): g for g in everything if _is_edge_band(g, words, page)}
    band = config.FURNITURE_NUMBERED_MARGIN * page.height
    budget = config.FIGURE_STRIP_MAX_CHECKS
    margin = config.FIGURE_SIDE_MARGIN * page.width
    thin = config.GUTTER_MAX_RULE_HEIGHT
    dots = defaultdict(list)
    marks, rules = [], []
    for g in everything:
        width = g["x1"] - g["x0"]
        height = g["bottom"] - g["top"]
        if width * height >= config.FIGURE_BACKGROUND_RATIO * page.width * page.height:
            continue
        if id(g) in strips:
            continue
        if strips and (g["bottom"] <= band or g["top"] >= page.height - band) and budget >= len(strips):
            budget -= len(strips)
            if any(
                s["x0"] <= g["x0"] and g["x1"] <= s["x1"]
                and s["top"] <= g["top"] and g["bottom"] <= s["bottom"]
                for s in strips.values()
            ):
                continue
        if g["object_type"] != "image":
            if (
                height <= thin and width >= config.FIGURE_RULE_SPAN * page.width
                or width <= thin and height >= config.FIGURE_RULE_SPAN * page.height
            ):
                rules.append(g)
                continue
            if max(width, height) <= thin and (g["x1"] <= margin or g["x0"] >= page.width - margin):
                dots[round(g["x0"])].append(g)
                continue
        marks.append(g)
    yield from marks
    if rules and marks:
        # The axis of a plot touches what is drawn on it; a rule between columns or under a header does not.
        x0, top, x1, bottom = np.array([[g[k] for k in ("x0", "top", "x1", "bottom")] for g in marks], dtype=float).T
        for g in rules:
            if g["bottom"] > band and g["top"] < page.height - band and np.any(
                (x0 <= g["x1"] + 1) & (x1 >= g["x0"] - 1) & (top <= g["bottom"] + 1) & (bottom >= g["top"] - 1)
            ):
                yield g
    for x, column in dots.items():
        ys = {round(g["top"]) for g in column}
        span = max(ys) - min(ys)
        isolated = not any(x - i in dots or x + i in dots for i in range(1, int(thin) + 1))
        repeated = span <= config.FIGURE_DOT_GAP * (len(ys) - 1)
        if isolated and repeated and span >= config.FIGURE_DOT_SPAN * page.height:
            continue
        yield from column


def _has_caption_below(box, markers):
    return any(
        box.x0 - config.FIGURE_PANEL_GAP <= w["x0"] <= box.x1 and 0 <= w["top"] - box.y1 <= config.FIGURE_PANEL_GAP
        for w in markers
    )


def _figure_markers(words):
    for row in group_rows(words):
        for i, word in enumerate(row):
            gap = config.FIGURE_LABEL_GAP * (word["bottom"] - word["top"])
            if i and word["x0"] - row[i - 1]["x1"] <= gap:
                continue
            if not word["text"].lower().startswith("fig"):
                continue
            end = i + 1
            while end < len(row) and row[end]["x0"] - row[end - 1]["x1"] <= gap:
                end += 1
            text = " ".join(w["text"] for w in row[i:end])
            if _FIGURE_NUMBER.match(text) and not _PROSE_REFERENCE.match(text):
                yield dict(word, title=text, right=row[end - 1]["x1"])


def _figure_panels(clusters, markers, page_area):
    gap = config.FIGURE_PANEL_GAP
    panels = [
        (x, y, right, bottom) for x, y, right, bottom in clusters
        if (right - x) * (bottom - y) >= config.FIGURE_PANEL_AREA * page_area
    ]
    if len(panels) < 2 or not markers:
        for panel in panels:
            yield panel, False
        return
    for group in _cluster_graphics(panels, gap):
        x, y, right, bottom = group
        members = [p for p in panels if x <= p[0] and y <= p[1] and p[2] <= right and p[3] <= bottom]
        nearby = [
            w for w in markers if x - gap <= w["x0"] <= right and y <= w["top"] <= bottom + gap
        ]
        fits = (right - x) * (bottom - y) <= config.FIGURE_MAX_AREA_RATIO * page_area
        if fits and len(members) > 1 and len(nearby) == 1 and nearby[0]["top"] >= bottom:
            yield group, True
        else:
            for member in members:
                yield member, False


def _centred(words, box):
    return [
        w for w in words if box.x0 <= (w["x0"] + w["x1"]) / 2 <= box.x1
        and box.y0 <= (w["top"] + w["bottom"]) / 2 <= box.y1
    ]


def _framed_figure(page, graphics, marker, words, tables):
    """A frame drawn around a whole figure, with the numbered caption right under it."""
    frames = {}
    for g in page.rects:
        box = _to_bbox(g["x0"], g["top"], g["x1"], g["bottom"], page)
        if (
            0 <= marker["top"] - box.y1 <= config.CAPTION_MAX_DISTANCE
            and box.x0 - config.FIGURE_CLUSTER_GAP <= marker["x0"] < box.x1
            and config.FIGURE_FRAME_AREA <= box.area / (page.width * page.height) <= config.FIGURE_FRAME_MAX_AREA
        ):
            frames[box.x0, box.y0, box.x1, box.y1] = box
    for box in list(frames.values())[:config.FIGURE_SEARCH_LIMIT]:
        if any(bbox_intersection_area(box, t) for t in tables):
            continue
        inside = _centred(words, box)
        marks = [
            m for m in graphics
            if box.x0 < m["x0"] and m["x1"] < box.x1 and box.y0 < m["top"] and m["bottom"] < box.y1
            # Level rules between words are the lines of a form to write on.
            and (not inside or m["bottom"] - m["top"] > config.GUTTER_MAX_RULE_HEIGHT)
        ]
        if len(marks) >= config.FIGURE_FRAME_MARKS:
            return box
    return None


def _recover_plots(page, graphics, markers, words, figures, tables, ruled):
    """Figures that a numbered caption without one above it points at: a frame, or panels
    too far apart or drawn too thinly for the clusters."""
    gap = config.FIGURE_SEARCH_GAP
    area = page.width * page.height
    titles = [
        row[0] for row in group_rows(words)
        if _TABLE_NUMBER.match(" ".join(w["text"] for w in row[:2])) and not _PROSE_REFERENCE.match(" ".join(w["text"] for w in row[:3]))
    ]
    titled = [
        t for t in tables
        if any(t.y0 - config.CAPTION_MAX_DISTANCE <= w["top"] <= t.y1 + config.CAPTION_MAX_DISTANCE and t.x0 <= w["x1"] and w["x0"] <= t.x1 for w in titles)
    ]
    for marker in markers[:config.FIGURE_SEARCH_LIMIT]:
        y, left, right = marker["top"], marker["x0"], marker["right"]
        if not (_FIGURE_TITLE.match(marker["title"]) or _CAPTION_START_RE.match(marker["title"])):
            continue
        if any(0 <= y - f.y1 <= config.CAPTION_MAX_DISTANCE and left < f.x1 and right > f.x0 for f in figures):
            continue
        frame = _framed_figure(page, graphics, marker, words, tables)
        if frame:
            figures[:] = [f for f in figures if not _inside(f, frame)] + [frame]
            continue
        # A table with a title is not a part of the figure, also with the title under it.
        start = max((t.y1 for t in titled if t.y1 < y and left < t.x1 and right > t.x0), default=0)
        marks = [
            g for g in graphics if start <= g["top"] <= g["bottom"] <= y
            and left - config.FIGURE_CLUSTER_GAP <= g["x0"] and g["x1"] <= right + gap
        ]
        boxes = [(g["x0"], g["top"], g["x1"], g["bottom"]) for g in marks]
        groups = _cluster_graphics(boxes, gap)
        nearby = [
            b for b in groups if y - b[3] <= gap and b[0] < right and b[2] > left
            and (b[2] - b[0]) * (b[3] - b[1]) >= config.FIGURE_MIN_AREA_RATIO * area
        ]
        if len(nearby) != 1:
            continue
        x, top, end, bottom = nearby[0]
        box = _to_bbox(x, top, end, bottom, page)
        if any(bbox_intersection_area(box, t) for t in ruled):
            continue
        if any(bbox_intersection_area(box, f) and not _inside(f, box) for f in figures):
            continue
        if any(top <= m["top"] <= bottom and x <= m["x0"] <= end for m in markers):
            continue
        panel = [g for g in marks if x <= g["x0"] <= end and top <= g["top"] <= bottom]
        paths = sum(g["object_type"] == "curve" for g in panel)
        raster = any(
            g["object_type"] == "image" and (g["x1"] - g["x0"]) * (g["bottom"] - g["top"])
            >= config.FIGURE_MIN_AREA_RATIO * area for g in panel
        )
        if paths < config.FIGURE_SEARCH_CURVES and not raster:
            continue
        if not _is_drawing(_centred(words, box), box, page):
            continue
        box = _with_axis_labels(box, words, page)
        # Labels read as a table reach past the drawing: they go into the figure whole, or
        # the words outside it would be in neither.
        for t in tables:
            if _inside(t, box):
                box = replace(
                    box, x0=min(box.x0, t.x0), y0=min(box.y0, t.y0), x1=max(box.x1, t.x1), y1=max(box.y1, t.y1)
                )
        if box.y1 > y or y - box.y1 > config.CAPTION_MAX_DISTANCE:
            continue
        if any(bbox_intersection_area(box, t) for t in [*ruled, *titled]):
            continue
        if any(bbox_intersection_area(box, t) and not _inside(t, box) for t in [*tables, *figures]):
            continue
        figures[:] = [f for f in figures if not _inside(f, box)]
        figures.append(box)


def _find_figures(
    page, page_num: int, words: List[Dict[str, Any]], tables: List[BoundingBox], ruled=()
) -> List[BoundingBox]:
    """Raster images and clusters of vector graphics, with the labels drawn on them."""
    page_area = page.width * page.height
    everything = page.images + page.curves + page.rects + page.lines
    if len(everything) > config.FIGURE_CLUSTER_MAX_PRIMITIVES:
        _log.warning("page %d: skipping clustering of %d primitives", page_num, len(everything))
        return []
    graphics = list(_picture_marks(everything, words, page))
    boxes = [(g["x0"], g["top"], g["x1"], g["bottom"]) for g in graphics]
    clusters = _cluster_graphics(boxes, config.FIGURE_CLUSTER_GAP)
    found = []
    markers = list(_figure_markers(words)) if clusters else []
    for (x0, top, x1, bottom), grouped in _figure_panels(clusters, markers, page_area):
        box = _to_bbox(max(x0, 0), max(top, 0), min(x1, page.width), min(bottom, page.height), page)
        if box.area < page_area * config.FIGURE_MIN_AREA_RATIO:
            continue
        if any(
            bbox_overlap(box, t) > 0.5 or _inside(box, t) and not _has_caption_below(t, markers) for t in tables
        ):
            continue
        contains_table = any(_inside(t, box) for t in tables)
        if contains_table and not grouped:
            continue
        inside = [
            w for w in words
            if x0 <= (w["x0"] + w["x1"]) / 2 <= x1 and top <= (w["top"] + w["bottom"]) / 2 <= bottom
        ]
        # Lines alone, with text between them, are the rules of a table or a form, and
        # shapes that together reach from side to side are the shading of its rows.
        bands = defaultdict(float)
        images = curves = 0
        has_image = False
        for g in graphics:
            if g["x1"] < x0 or g["x0"] > x1 or g["bottom"] < top or g["top"] > bottom:
                continue
            width = g["x1"] - g["x0"]
            height = g["bottom"] - g["top"]
            if g["object_type"] == "image":
                has_image = True
                images += width * height >= config.FIGURE_PANEL_AREA * page_area
            elif g["object_type"] != "line" and height > config.GUTTER_MAX_RULE_HEIGHT:
                bands[round(g["top"]), round(g["bottom"])] += width
            curves += g["object_type"] == "curve"
        dense_plot = curves >= config.FIGURE_PLOT_CURVES
        if contains_table and (images < 2 and not dense_plot or not _has_caption_below(box, markers)):
            continue
        drawn = has_image or (dense_plot and not bands) or any(
            width < config.FIGURE_BAND_WIDTH * (x1 - x0) for width in bands.values()
        )
        if drawn and any(w["text"].lower().startswith("fig") for w in inside):
            lines = _lines(group_rows(inside))
            for i, line in enumerate(lines):
                marker = _FIGURE_NUMBER.match(line.text)
                if not marker or line.top - top <= config.CAPTION_MIN_DEPTH * (bottom - top):
                    continue
                title = line.text[marker.end():].strip()
                if not title and i + 1 < len(lines) and abs(lines[i + 1].x0 - line.x0) <= line.size:
                    title = lines[i + 1].text
                if title.startswith(("(", "[", "|")) or title[:1].isupper() and _WORD_RE.search(title):
                    box = replace(box, y1=line.top)
                    inside = [w for w in inside if w["top"] < line.top]
                    break
        if (drawn or not inside) and _is_drawing(inside, box, page):
            found.append(_with_axis_labels(box, words, page))
    _recover_plots(page, graphics, markers, words, found, tables, ruled)
    return found


def _with_axis_labels(box: BoundingBox, words: List[Dict[str, Any]], page) -> BoundingBox:
    """The box of a plot with the numbers and the title beside its axes."""
    near = []
    for w in words:
        reach = config.FIGURE_AXIS_REACH * (w["bottom"] - w["top"])
        x, y = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
        below = box.x0 - reach <= x <= box.x1 + reach and 0 <= y - box.y1 <= reach
        left = box.y0 <= y <= box.y1 and 0 <= box.x0 - x <= reach
        right = box.y0 <= y <= box.y1 and 0 <= x - box.x1 <= reach
        if below or left or right:
            near.append((below, w))
    for side in (True, False):
        row = [w for below, w in near if below is side]
        # Ticks are numbers. Without at least two there is no axis on this side.
        if sum(w["text"][-1:].isdigit() for w in row) < max(2, len(row) / 2):
            continue
        if not _is_drawing(row, box, page):
            continue
        box = _to_bbox(
            min(box.x0, *(w["x0"] for w in row)), min(box.y0, *(w["top"] for w in row)),
            max(box.x1, *(w["x1"] for w in row)), max(box.y1, *(w["bottom"] for w in row)), page,
        )
    return box


def _caption_runs(words: List[dict], em: float) -> List[List[_Line]]:
    # The height of a line that was read goes up and down with its letters.
    read = bool(words) and words[0].get("drawn", 0) is None
    play = config.OCR_SURE_HEADER if read else config.HEADER_SIZE_RATIO
    runs = []
    active = []
    for row in group_rows(words):
        active = [r for r in active if min(w["top"] for w in row) <= r[-1].bottom + config.CAPTION_LINE_GAP * em]
        pieces = []
        for word in row:
            if not pieces or word["x0"] - pieces[-1][-1]["x1"] > config.GUTTER_SEGMENT_GAP * em:
                pieces.append([])
            pieces[-1].append(word)
        for line in _lines(pieces):
            for run in reversed(active):
                last = run[-1]
                if line.x1 <= last.x0 or line.x0 >= last.x1:
                    continue
                if (
                    last.top < line.top <= last.bottom + config.CAPTION_LINE_GAP * em
                    and _WORD_RE.search(last.text) and _WORD_RE.search(line.text)
                    and line.size <= play * last.size
                ):
                    run.append(line)
                    break
            else:
                active.append([line])
                runs.append(active[-1])
    return runs


def _photo_caption(lines: List[_Line], box: BoundingBox, photo: BoundingBox, em: float, distinct: bool) -> bool:
    size = statistics.median(l.size for l in lines)
    count = sum(len(l.words) for l in lines)
    if size >= config.OCR_SURE_HEADER * em or count > config.CAPTION_MAX_WORDS:
        return False
    short = count <= config.CAPTION_SHORT_WORDS
    narrow = box.width <= config.CAPTION_COLUMN_WIDTH * em
    aligned = abs(box.x0 - photo.x0) <= em and abs(box.x1 - photo.x1) <= em
    if not short and not (size < config.CAPTION_MAX_SIZE * em or narrow or aligned):
        return False
    reach = min(config.CAPTION_MAX_DISTANCE, config.CAPTION_MAX_GAP * em)
    overlap = min(box.x1, photo.x1) - max(box.x0, photo.x0)
    if overlap >= (1 - config.CAPTION_OVERHANG) * box.width:
        if -reach <= box.y0 - photo.y1 <= reach and box.y1 > photo.y1:
            return True
        centered = abs(box.x0 + box.x1 - photo.x0 - photo.x1) <= 2 * em
        if 0 <= photo.y0 - box.y1 <= reach and (distinct or centered or len(lines) > 1):
            return True
    return (
        0 <= -overlap <= config.CAPTION_MAX_DISTANCE
        and photo.y0 <= box.y0 and box.y1 <= photo.y1
        and box.y1 > config.FURNITURE_MARGIN * photo.page_height
        and box.width <= config.CAPTION_SIDE_WIDTH * photo.width
        and (distinct or narrow)
        and (short or size < config.CAPTION_MAX_SIZE * em)
    )


def _photos(page, words: List[dict], tables: List[BoundingBox], em: float) -> List[BoundingBox]:
    # A border can join several portraits into one cluster. Retain their individual edges.
    photos = []
    for g in page.images:
        box = _to_bbox(max(g["x0"], 0), max(g["top"], 0),
                       min(g["x1"], page.width), min(g["bottom"], page.height), page)
        if box.area < config.CAPTION_IMAGE_AREA * page.width * page.height:
            continue
        if any(_inside(box, t) for t in tables):
            continue
        if any(
            box.x0 < (w["x0"] + w["x1"]) / 2 < box.x1 and box.y0 + em < w["top"] < box.y1 - em
            for w in words
        ):
            continue
        photos.append(box)
    return photos


def _picture_captions(page, words, figures, tables, em):
    photos = _photos(page, words, tables, em)
    if not photos and not figures:
        return {}
    runs = _caption_runs(words, em)
    # Numbered layouts already have a caption convention, including continuation lines.
    if not runs or any(_is_caption(l.text) for run in runs for l in run):
        return {}

    charts = []
    for f in figures:
        ticks = [
            w["top"] for w in words
            if f.x0 - em <= w["x0"] <= f.x1 and f.y0 - em <= w["top"] <= f.y1
            and any(c.isdigit() for c in w["text"])
        ]
        if len(ticks) >= config.CAPTION_CHART_TICKS:
            charts.append((f, min(ticks)))
    face = Counter(w.get("fontname") for w in words).most_common(1)[0][0]
    reach = min(config.CAPTION_MAX_DISTANCE, config.CAPTION_MAX_GAP * em)
    captions = {}
    for run in runs:
        if not _WORD_RE.search(run[0].text):
            continue
        group = [w for l in run for w in l.words]
        box = _words_bbox(group, page)
        if any(bbox_intersection_area(box, t) for t in tables):
            continue
        # A piece torn out of a paragraph: a longer run goes on right above or below it.
        if any(
            sum(len(l.words) for l in other) > len(group)
            and any(
                min(l.x1, box.x1) > max(l.x0, box.x0)
                and -config.CAPTION_LINE_GAP * em < max(l.top - box.y1, box.y0 - l.bottom) <= config.CAPTION_TORN_GAP * em
                for l in other
            )
            for other in runs if other is not run
        ):
            continue
        distinct = run[0].size < config.CAPTION_MAX_SIZE * em or group[0].get("fontname") != face
        photo = next((p for p in photos if _photo_caption(run, box, p, em, distinct)), None)
        if photo:
            if not any(bbox_overlap(photo, f) > config.NMS_IOU_THRESHOLD for f in figures):
                figures.append(photo)
        elif not any(
            len(group) <= config.CAPTION_SHORT_WORDS
            and f.x0 - em <= box.x0 and box.x1 <= f.x1 + em
            and f.y0 - reach <= box.y1 <= top + config.LINE_Y_TOLERANCE
            and (distinct or run[0].bold)
            and box.y0 <= f.y0 + config.CAPTION_CHART_DEPTH * f.height
            for f, top in charts
        ):
            continue
        for w in group:
            captions[id(w)] = box
    return captions


def _table_title(row, em):
    return is_table_title(row) and all(
        b["x0"] - a["x1"] <= config.GUTTER_SEGMENT_GAP * em for a, b in zip(row, row[1:])
    )


def _text_ranges(rows, em):
    start = 0
    for end in [i for i, row in enumerate(rows) if _table_title(row, em)] + [len(rows)]:
        if start < end:
            for first, last in find_text_tables(rows[start:end], em):
                yield start + first, start + last
        start = end + 1


def detect_page(page, page_num: int, previous: TableEnd | None = None) -> List[Proposal]:
    """Detect layout proposals on a single pdfplumber page."""
    proposals: List[Proposal] = []
    counter = 0

    def _add(label: str, bbox: BoundingBox, conf: float, order: int = -1) -> None:
        nonlocal counter
        proposals.append(
            Proposal(
                label=label,
                confidence=round(min(conf, config.GEOMETRY_CONFIDENCE_CEIL), 4),
                bbox=bbox,
                page_num=page_num,
                proposal_id=f"geo_{page_num}_{counter}",
                reading_order=order,
            )
        )
        counter += 1

    # Drop rotated/vertical text (e.g. arXiv sidebars); it is not reading flow.
    upright_page = page.filter(lambda obj: obj.get("upright", True))
    words = upright_page.extract_words(extra_attrs=["fontname", "size"], return_chars=True)
    drawn = {id(c): n for n, c in enumerate(upright_page.chars)}
    for w in words:
        chars = w.pop("chars")
        first = chars[0]
        # OCR reads across the page, which says nothing about how it was drawn.
        w["drawn"] = None if "confidence" in first else drawn[id(first)]
        w["drawn_to"] = None if "confidence" in first else drawn[id(chars[-1])]
    rules = [
        (g["x0"], g["x1"], g["top"])
        for g in page.images + page.lines + page.rects
        if g["bottom"] - g["top"] <= config.GUTTER_MAX_RULE_HEIGHT
    ]
    em = statistics.median(w["bottom"] - w["top"] for w in words) if words else 0.0
    # Tables first; their region masks out text and graphics.
    table_boxes: List[BoundingBox] = []
    grids: List[tuple] = []
    boxed_rows = []
    ruled = {}
    for table in find_tables(page, config.TABLE_SETTINGS or None):
        single = len(table.rows) == 1
        sparse = single or not _has_filled_rows(table, page.chars)
        if sparse and not (previous and continues_grid(page, table, previous)):
            if single:
                boxes = [cell for cell in table.rows[0].cells if cell]
                if len(boxes) >= config.GUTTER_TABLE_MIN_COLUMNS:
                    boxed_rows.append(boxes)
            continue
        x0, top, x1, bottom = table.bbox
        px0, ptop, px1, pbottom = page.bbox
        if x0 < px0 or top < ptop or x1 > px1 or bottom > pbottom:
            continue  # page decoration
        for edge in (table.rows[0], table.rows[-1]):
            _, y0, _, y1 = edge.bbox
            if any(c and c[3] != y1 for c in edge.cells):
                continue
            title = group_rows([
                w for w in words if x0 <= (w["x0"] + w["x1"]) / 2 <= x1
                and y0 <= (w["top"] + w["bottom"]) / 2 <= y1
            ])
            merged = sum(c is not None for c in edge.cells) == 1
            if any(is_table_title(row) if merged else _table_title(row, em) for row in title):
                if y0 == top:
                    top = y1
                else:
                    bottom = y0
        box = _to_bbox(x0, top, x1, bottom, page)
        table_boxes.append(box)
        ruled[id(box)] = (sorted({cell[0] for cell in table.cells} | {x1}), sparse)
        # Boxed columns also come back as "tables", but with few cells per row.
        columns = max(sum(cell is not None for cell in row.cells) for row in table.rows)
        if columns >= config.GUTTER_TABLE_MIN_COLUMNS:
            grids.append(table.bbox)

    extra_rules = []
    if any(w["text"].lower().startswith("tab") for w in words):
        extra_rules = rules + [
            (g["x0"], g["x1"], g["top"]) for g in page.curves
            if g["bottom"] - g["top"] <= config.GUTTER_MAX_RULE_HEIGHT
        ]
        rows = group_rows(words)
        for first, last in find_banded_tables(rows, extra_rules, em, captioned=True):
            box = _words_bbox([w for row in rows[first:last + 1] for w in row], page)
            grids.append((box.x0, box.y0, box.x1, box.y1))

    regions: List[List[Any]] = []
    labels = {}
    for region in label_regions(words, rules, grids, table_boxes, page, em):
        if isinstance(region, LabelRegion):
            box = _words_bbox(region.words, page)
            labels[id(box)] = region.grid
            regions.append([box])
            continue
        parts: List[Any] = []
        done = 0
        rows = group_rows(region)
        found = list(_text_ranges(rows, em))
        bands = find_banded_tables(rows, rules, em, boxed_rows)
        captioned = find_banded_tables(rows, extra_rules, em, captioned=True) if extra_rules else []
        for first, last in bands + captioned:
            # The rules show the whole table, the numbers perhaps only a part of it.
            if any(a <= last < b or a < first <= b and (first, last) not in captioned for a, b in found):
                continue
            found = [(a, b) for a, b in found if b < first or a > last] + [(first, last)]
        for first, last in sorted(found):
            box = _words_bbox([w for row in rows[first : last + 1] for w in row], page)
            if any(
                _inside(box, tb) and not _misses_column(rows[first : last + 1], tb)
                for tb in table_boxes
            ):
                continue
            parts += [rows[done:first], box]
            done = last + 1
        parts.append(rows[done:])
        regions.append(parts)
    text_tables = [part for parts in regions for part in parts if isinstance(part, BoundingBox)]

    # A ruled fragment inside a larger table says nothing more.
    kept: List[BoundingBox] = []
    for tb in sorted(table_boxes, key=lambda b: -b.area):
        if not any(_inside(tb, other) for other in kept + text_tables):
            kept.append(tb)
    figures = _find_figures(page, page_num, words, kept + text_tables, kept)
    captions = _picture_captions(page, words, figures, kept + text_tables, em) if em else {}
    # A word is in the table or figure around its centre or in the text flow, never in neither.
    table_words: List[List[Dict[str, Any]]] = [[] for _ in kept]

    def _in_flow(word: Dict[str, Any]) -> bool:
        x, y = (word["x0"] + word["x1"]) / 2, (word["top"] + word["bottom"]) / 2
        for tb, inside in zip(kept, table_words):
            if tb.x0 <= x <= tb.x1 and tb.y0 <= y <= tb.y1:
                inside.append(word)
                return False
        return not any(f.x0 <= x <= f.x1 and f.y0 <= y <= f.y1 for f in figures)

    flow = []
    emitted = set()
    for parts in regions:
        for part in parts:
            if isinstance(part, BoundingBox):
                if not any(_inside(part, f) for f in figures):
                    flow.append(part)
                continue
            rows = []
            for row in part:
                left = []
                for w in row:
                    caption = captions.get(id(w))
                    if caption is None:
                        if _in_flow(w):
                            left.append(w)
                    elif id(caption) not in emitted:
                        emitted.add(id(caption))
                        if left:
                            rows.append(left)
                            left = []
                        flow.append(_lines(rows))
                        rows = []
                        flow.append(caption)
                if left:
                    rows.append(left)
            flow.append(_lines(rows))
    for tb, inside in zip(kept, table_words):
        box = _words_bbox(inside, page) if inside else tb
        _add(
            "table",
            _to_bbox(min(tb.x0, box.x0), min(tb.y0, box.y0),
                     max(tb.x1, box.x1), max(tb.y1, box.y1), page),
            config.GEOMETRY_CONFIDENCE["table"],
        )
        proposals[-1].ruled_edges, proposals[-1].continues_table = ruled[id(tb)]
    table_boxes = kept + text_tables
    lines = [l for part in flow if isinstance(part, list) for l in part]

    sizes = [l.size for l in lines if l.size]
    body_median = statistics.median(sizes) if sizes else 0.0
    heights = [l.bottom - l.top for l in lines if l.bottom > l.top]
    median_line_height = statistics.median(heights) if heights else 12.0

    order = 0
    for part in flow:
        if isinstance(part, BoundingBox):
            label = "caption" if id(part) in emitted else "table"
            if id(part) in labels and labels[id(part)] is None:
                label = "header"
            _add(label, part, config.GEOMETRY_CONFIDENCE[label], order)
            proposals[-1].label_grid = labels.get(id(part))
            order += 1
            continue
        for block in _group_lines_into_blocks(part, body_median, median_line_height, page.height, figures):
            blines = block["lines"]
            bbox = _to_bbox(
                min(l.x0 for l in blines),
                min(l.top for l in blines),
                max(l.x1 for l in blines),
                max(l.bottom for l in blines),
                page,
            )
            if block["kind"] == "caption":
                _add("caption", bbox, config.GEOMETRY_CONFIDENCE["caption"], order)
            elif block["kind"] != "body" and not _is_pull_quote(blines):
                conf = config.GEOMETRY_CONFIDENCE["header"]
                if any(l.bold for l in blines):
                    conf += config.HEADER_BOLD_BONUS
                _add("header", bbox, conf, order)
            elif not _PROSE_REFERENCE.match(blines[0].text) and _is_picture_text(blines, bbox, body_median, figures):
                _add("caption", bbox, config.GEOMETRY_CONFIDENCE["caption"], order)
            else:
                _add("text", bbox, config.GEOMETRY_CONFIDENCE["text"], order)
            order += 1

    for box in figures:
        _add("figure", box, config.GEOMETRY_CONFIDENCE["figure"])

    return proposals
