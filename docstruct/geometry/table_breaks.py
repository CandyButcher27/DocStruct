from __future__ import annotations

import re
from dataclasses import dataclass

from docstruct import config
from docstruct.chunking.assembler import _NOTE_RE
from docstruct.extraction.forms import _annotations, _string
from docstruct.extraction.furniture import _PAGE_NUMBER_RE, _has_sentence, _normalize
from docstruct.geometry.columns import group_rows
from docstruct.schema import Proposal


_NUMBERED_NOTE = re.compile(r"\d{1,3}\s+[^\W\d_]")


@dataclass
class TableEnd:
    edges: list[float]
    header: list[tuple[float, str]]


def _lines(chars):
    for row in group_rows(chars):
        yield row[0]["top"], "".join(c["text"] for c in row).strip()


def _holds_text(g, page):
    """Whether a shape lies behind printed text, as shading does and a chart's bar does not."""
    return any(
        g["x0"] <= (c["x0"] + c["x1"]) / 2 <= g["x1"] and g["top"] <= (c["top"] + c["bottom"]) / 2 <= g["bottom"]
        for c in page.chars if c["text"].strip()
    )


def last_table(page, proposals: list[Proposal]) -> TableEnd | None:
    last = max((p for p in proposals if p.ruled_edges), key=lambda p: p.bbox.y1, default=None)
    if last is None:
        return None
    bottom = last.bbox.y1
    below = [p for p in proposals if p.bbox.y1 > bottom]
    if any(p.label in ("figure", "table") for p in below):
        return None
    if below:
        footer = page.height * (1 - config.FURNITURE_MARGIN)
        noted = False  # a footnote goes on over several lines
        for y, line in _lines(c for c in page.chars if c["top"] >= bottom):
            if not line or _PAGE_NUMBER_RE.fullmatch(line):
                continue
            noted = noted or bool(_NOTE_RE.match(line) or _NUMBERED_NOTE.match(line))
            if noted and len(line.split()) <= config.TABLE_NOTE_WORDS:
                continue
            if y < footer or len(line.split()) > config.FURNITURE_MAX_WORDS or _has_sentence(line):
                return None
    limit = min(last.bbox.y0, config.TABLE_BREAK_TOP)
    header = []
    if any(p.bbox.y0 < limit for p in proposals):
        header = [(y, _normalize(line)) for y, line in _lines(c for c in page.chars if c["top"] < limit)]
    return TableEnd(last.ruled_edges, header)


def continues_grid(page, table, previous: TableEnd) -> bool:
    left, top, right, bottom = table.bbox
    inset = config.TABLE_BREAK_INSET * page.height
    if not inset <= top <= config.TABLE_BREAK_TOP or bottom > page.height - inset:
        return False
    edges = previous.edges
    if max(abs(left - edges[0]), abs(right - edges[-1])) > config.TABLE_BREAK_EDGE:
        return False
    if not any(sum(cell is not None for cell in row.cells) >= 2 for row in table.rows):
        inner = sorted({cell[0] for cell in table.cells if cell[0] > left})
        if not inner or len(inner) != len(edges) - 2:
            return False
        if any(abs(x - old) > config.TABLE_BREAK_EDGE for x, old in zip(inner, edges[1:-1])):
            return False
    # A form field, or a picture or drawing that fills much of the box. Ticks and icons are cells.
    if any(
        box["top"] < bottom and box["bottom"] > top and _string(data.get("Subtype")) == "Widget"
        for data, box in _annotations(page)
    ):
        return False
    drawn = sum(
        max(0, min(g["x1"], right) - max(g["x0"], left)) * max(0, min(g["bottom"], bottom) - max(g["top"], top))
        for g in page.images + page.curves
    )
    if drawn > config.TABLE_BREAK_DRAWN * (right - left) * (bottom - top):
        return False
    # Something drawn inside a cell is a form field or a chart. Many producers draw each cell's
    # own border and shading, which ends at the grid lines.
    xs = {x for cell in table.cells for x in (cell[0], cell[2])}
    # Underlines are as flat as a rule, and shading is as light as its text needs it to be.
    if any(
        top < g["top"] < g["bottom"] < bottom and left < g["x0"] < g["x1"] < right
        and min(g["bottom"] - g["top"], g["x1"] - g["x0"]) > config.GUTTER_MAX_RULE_HEIGHT
        and not _holds_text(g, page)
        and all(min(abs(g[side] - x) for x in xs) > config.TABLE_BREAK_EDGE for side in ("x0", "x1"))
        for g in page.lines + page.rects
    ):
        return False
    for y, line in _lines(c for c in page.chars if c["top"] < min(bottom, config.TABLE_BREAK_TOP)):
        if not line:
            continue
        repeated = any(
            abs(y - pos) <= config.FURNITURE_Y_TOLERANCE and _normalize(line) == text
            for pos, text in previous.header
        )
        if y < top:
            if not repeated and not _PAGE_NUMBER_RE.fullmatch(line):
                return False
        elif repeated:
            return False
    cells = [cell.strip() for row in table.extract() for cell in row if cell and cell.strip()]
    if any(cell.endswith(":") or "__" in cell for cell in cells):
        return False
    return bool(cells) and not any(
        cell.lower().startswith("page ") and _PAGE_NUMBER_RE.fullmatch(cell) for cell in cells
    )
