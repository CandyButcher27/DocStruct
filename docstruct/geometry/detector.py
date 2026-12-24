"""Rules-based geometry detector (pdfplumber).

Produces ``List[Proposal]`` from a PDF using document-agnostic rules: font-size
ranking for headers (no hardcoded section names), column splitting at real gutters
(:mod:`docstruct.geometry.columns`, no fixed column count), ruled tables, tables found
from their words (:mod:`docstruct.geometry.tables`), and graphic-cluster figure
detection. Coordinates are top-left (pdfplumber ``top``/``bottom``).
"""

from __future__ import annotations

import logging
import re
import statistics
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np

from docstruct import config
from docstruct.extraction.table_extractor import find_tables
from docstruct.geometry.columns import group_rows, split_regions
from docstruct.geometry.tables import find_text_tables
from docstruct.schema import BoundingBox, Proposal
from docstruct.utils.geometry import bbox_intersection_area, bbox_overlap

_log = logging.getLogger(__name__)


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


def _line_kind(line: _Line, body_median: float) -> str:
    if body_median > 0 and line.size > body_median * config.HEADER_SIZE_RATIO:
        return "header"
    # A short, fully-bold line at body size is a numbered/styled section header.
    if (
        line.bold
        and len(line.words) <= config.HEADER_MAX_WORDS
        and (body_median == 0 or line.size >= body_median)
    ):
        return "header"
    return "body"


def _group_lines_into_blocks(
    lines: List[_Line], body_median: float, median_line_height: float
) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = []
    current: Dict[str, Any] | None = None

    for line in sorted(lines, key=lambda l: l.top):
        kind = _line_kind(line, body_median)
        if current is None:
            current = {"kind": kind, "lines": [line]}
            continue

        gap = line.top - current["lines"][-1].bottom
        same_kind = kind == current["kind"]
        close_gap = gap <= config.PARAGRAPH_GAP_FACTOR * median_line_height
        header_ok = current["kind"] != "header" or len(current["lines"]) < config.HEADER_MAX_LINES

        if same_kind and close_gap and header_ok:
            current["lines"].append(line)
        else:
            blocks.append(current)
            current = {"kind": kind, "lines": [line], "continues": same_kind and close_gap}

    if current is not None:
        blocks.append(current)
    return _demote_paragraphs(blocks)


def _demote_paragraphs(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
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
        if run[0]["kind"] != "header" or count <= config.HEADER_RUN_MAX_WORDS:
            out += run
            continue
        start = next(i for i, l in enumerate(lines) if (round(l.size), l.bold) == style)
        if start:
            out.append({"kind": "header", "lines": lines[:start]})
        out.append({"kind": "body", "lines": lines[start:]})
    return out


def _cluster_graphics(boxes: List[tuple], gap: float) -> List[tuple]:
    """Merge graphic primitives whose boxes come within ``gap`` into figure regions.

    Seeds one cluster per primitive, then repeatedly merges any two clusters that
    are within ``gap`` until no pair is — a fixed point. A single greedy pass is
    order-dependent and non-transitive: two clusters that only grow into overlap
    after both have absorbed other primitives never merge, so figure fragmentation
    would depend on primitive order in the PDF stream. The fixed point removes that.
    """
    if not boxes:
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


def _find_figures(
    page, page_num: int, words: List[Dict[str, Any]], tables: List[BoundingBox]
) -> List[BoundingBox]:
    """Raster images and clusters of vector graphics, with the labels drawn on them."""
    boxes = [
        (g["x0"], g["top"], g["x1"], g["bottom"])
        for g in (page.images + page.curves + page.rects + page.lines)
    ]
    if len(boxes) > config.FIGURE_CLUSTER_MAX_PRIMITIVES:
        _log.warning(
            "page %d: %d graphic primitives exceeds cap %d; skipping figure clustering",
            page_num, len(boxes), config.FIGURE_CLUSTER_MAX_PRIMITIVES,
        )
        return []
    found = []
    for x0, top, x1, bottom in _cluster_graphics(boxes, config.FIGURE_CLUSTER_GAP):
        box = _to_bbox(max(x0, 0), max(top, 0), min(x1, page.width), min(bottom, page.height), page)
        if box.area < page.width * page.height * config.FIGURE_MIN_AREA_RATIO:
            continue
        if any(bbox_overlap(box, t) > 0.5 or _inside(t, box) for t in tables):
            continue
        inside = [
            w for w in words
            if x0 <= (w["x0"] + w["x1"]) / 2 <= x1 and top <= (w["top"] + w["bottom"]) / 2 <= bottom
        ]
        # Lines alone, with text between them, are the rules of a table or a form.
        drawn = any(
            g["x1"] >= x0 and g["x0"] <= x1 and g["bottom"] >= top and g["top"] <= bottom
            for g in page.images + page.curves + page.rects
        )
        if (drawn or not inside) and _is_drawing(inside, box, page):
            found.append(box)
    return found


def detect_page(page, page_num: int) -> List[Proposal]:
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

    # Tables first; their region masks out text and graphics.
    table_boxes: List[BoundingBox] = []
    grids: List[tuple] = []
    for table in find_tables(page, config.TABLE_SETTINGS or None):
        if not _has_filled_rows(table, page.chars):
            continue
        x0, top, x1, bottom = table.bbox
        px0, ptop, px1, pbottom = page.bbox
        if x0 < px0 or top < ptop or x1 > px1 or bottom > pbottom:
            continue  # page decoration
        table_boxes.append(_to_bbox(x0, top, x1, bottom, page))
        # Boxed columns also come back as "tables", but with few cells per row.
        columns = max(sum(cell is not None for cell in row.cells) for row in table.rows)
        if columns >= config.GUTTER_TABLE_MIN_COLUMNS:
            grids.append(table.bbox)

    # Drop rotated/vertical text (e.g. arXiv sidebars); it is not reading flow.
    upright_page = page.filter(lambda obj: obj.get("upright", True))
    words = upright_page.extract_words(extra_attrs=["fontname", "size"], return_chars=True)
    drawn = {id(c): n for n, c in enumerate(upright_page.chars)}
    for w in words:
        first = w.pop("chars")[0]
        # OCR reads across the page, which says nothing about how it was drawn.
        w["drawn"] = None if "confidence" in first else drawn[id(first)]
    rules = [
        (g["x0"], g["x1"], g["top"])
        for g in page.images + page.lines + page.rects
        if g["bottom"] - g["top"] <= config.GUTTER_MAX_RULE_HEIGHT
    ]
    # A region is a list of rows and, between them, the boxes of unruled tables.
    em = statistics.median(w["bottom"] - w["top"] for w in words) if words else 0.0
    regions: List[List[Any]] = []
    for region in split_regions(words, rules, grids):
        parts: List[Any] = []
        done = 0
        rows = group_rows(region)
        for first, last in find_text_tables(rows, em):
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
    figures = _find_figures(page, page_num, words, kept + text_tables)
    # A word is in the table or figure around its centre or in the text flow, never in neither.
    table_words: List[List[Dict[str, Any]]] = [[] for _ in kept]

    def _in_flow(word: Dict[str, Any]) -> bool:
        x, y = (word["x0"] + word["x1"]) / 2, (word["top"] + word["bottom"]) / 2
        for tb, inside in zip(kept, table_words):
            if tb.x0 <= x <= tb.x1 and tb.y0 <= y <= tb.y1:
                inside.append(word)
                return False
        return not any(f.x0 <= x <= f.x1 and f.y0 <= y <= f.y1 for f in figures)

    regions = [
        [
            part if isinstance(part, BoundingBox)
            else _lines([left for row in part if (left := [w for w in row if _in_flow(w)])])
            for part in parts
        ]
        for parts in regions
    ]
    for tb, inside in zip(kept, table_words):
        box = _words_bbox(inside, page) if inside else tb
        _add(
            "table",
            _to_bbox(min(tb.x0, box.x0), min(tb.y0, box.y0),
                     max(tb.x1, box.x1), max(tb.y1, box.y1), page),
            config.GEOMETRY_CONFIDENCE["table"],
        )
    table_boxes = kept + text_tables
    lines = [l for parts in regions for part in parts if isinstance(part, list) for l in part]

    sizes = [l.size for l in lines if l.size]
    body_median = statistics.median(sizes) if sizes else 0.0
    heights = [l.bottom - l.top for l in lines if l.bottom > l.top]
    median_line_height = statistics.median(heights) if heights else 12.0

    order = 0
    for part in (part for parts in regions for part in parts):
        if isinstance(part, BoundingBox):
            _add("table", part, config.GEOMETRY_CONFIDENCE["table"], order)
            order += 1
            continue
        for block in _group_lines_into_blocks(part, body_median, median_line_height):
            blines = block["lines"]
            bbox = _to_bbox(
                min(l.x0 for l in blines),
                min(l.top for l in blines),
                max(l.x1 for l in blines),
                max(l.bottom for l in blines),
                page,
            )
            text = " ".join(l.text for l in blines)
            if block["kind"] == "header":
                conf = config.GEOMETRY_CONFIDENCE["header"]
                if any(l.bold for l in blines):
                    conf += config.HEADER_BOLD_BONUS
                _add("header", bbox, conf, order)
            elif _is_caption(text):
                _add("caption", bbox, config.GEOMETRY_CONFIDENCE["caption"], order)
            else:
                _add("text", bbox, config.GEOMETRY_CONFIDENCE["text"], order)
            order += 1

    for box in figures:
        _add("figure", box, config.GEOMETRY_CONFIDENCE["figure"])

    return proposals
