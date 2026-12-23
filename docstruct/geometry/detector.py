"""Rules-based geometry detector (pdfplumber).

Produces ``List[Proposal]`` from a PDF using document-agnostic rules: font-size
ranking for headers (no hardcoded section names), column splitting at real gutters
(:mod:`docstruct.geometry.columns`, no fixed column count), ruled-table extraction,
and graphic-cluster figure detection. Coordinates are top-left (pdfplumber ``top``/``bottom``).
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from dataclasses import dataclass
from typing import Any, Dict, List

from docstruct import config
from docstruct.errors import open_pdf
from docstruct.geometry.columns import group_rows, split_regions
from docstruct.schema import BoundingBox, Proposal
from docstruct.utils.geometry import bbox_intersection_area, bbox_overlap

_CAPTION_RE = re.compile(config.CAPTION_PREFIX_PATTERN, re.IGNORECASE)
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


def _group_words_into_lines(words: List[Dict[str, Any]]) -> List[_Line]:
    result: List[_Line] = []
    for group in group_rows(words):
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
            current = {"kind": kind, "lines": [line]}

    if current is not None:
        blocks.append(current)
    return blocks


def _cluster_graphics(boxes: List[tuple], gap: float) -> List[tuple]:
    """Merge graphic primitives whose boxes come within ``gap`` into figure regions.

    Seeds one cluster per primitive, then repeatedly merges any two clusters that
    are within ``gap`` until no pair is — a fixed point. A single greedy pass is
    order-dependent and non-transitive: two clusters that only grow into overlap
    after both have absorbed other primitives never merge, so figure fragmentation
    would depend on primitive order in the PDF stream. The fixed point removes that.
    """
    clusters: List[List[float]] = [[x0, top, x1, bottom] for x0, top, x1, bottom in boxes]

    def _near(a: List[float], b: List[float]) -> bool:
        return not (
            a[2] < b[0] - gap or a[0] > b[2] + gap
            or a[3] < b[1] - gap or a[1] > b[3] + gap
        )

    merged = True
    while merged:
        merged = False
        i = 0
        while i < len(clusters):
            j = i + 1
            while j < len(clusters):
                if _near(clusters[i], clusters[j]):
                    a, b = clusters[i], clusters[j]
                    a[0], a[1] = min(a[0], b[0]), min(a[1], b[1])
                    a[2], a[3] = max(a[2], b[2]), max(a[3], b[3])
                    clusters.pop(j)
                    merged = True
                else:
                    j += 1
            i += 1
    return [tuple(c) for c in clusters]


def detect_page(page, page_num: int) -> List[Proposal]:
    """Detect layout proposals on a single pdfplumber page."""
    proposals: List[Proposal] = []
    counter = 0
    page_area = page.width * page.height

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
    for table in page.find_tables(config.TABLE_SETTINGS or None):
        if len(table.rows) < config.TABLE_MIN_ROWS:
            continue
        x0, top, x1, bottom = table.bbox
        bbox = _to_bbox(x0, top, x1, bottom, page)
        table_boxes.append(bbox)
        # Boxed columns and page decoration also come back as "tables", but with few
        # cells per row or running off the page.
        columns = max(sum(cell is not None for cell in row.cells) for row in table.rows)
        px0, ptop, px1, pbottom = page.bbox
        on_page = x0 >= px0 and top >= ptop and x1 <= px1 and bottom <= pbottom
        if columns >= config.GUTTER_TABLE_MIN_COLUMNS and on_page:
            grids.append(table.bbox)
        _add("table", bbox, config.GEOMETRY_CONFIDENCE["table"])

    def _in_table(bbox: BoundingBox) -> bool:
        return any(bbox_overlap(bbox, tb) > 0.5 for tb in table_boxes)

    # Drop rotated/vertical text (e.g. arXiv sidebars); it is not reading flow.
    upright_page = page.filter(lambda obj: obj.get("upright", True))
    words = upright_page.extract_words(extra_attrs=["fontname", "size"], return_chars=True)
    drawn = {id(c): n for n, c in enumerate(upright_page.chars)}
    for w in words:
        w["drawn"] = drawn[id(w.pop("chars")[0])]
    rules = [
        (g["x0"], g["x1"], g["top"])
        for g in page.images + page.lines + page.rects
        if g["bottom"] - g["top"] <= config.GUTTER_MAX_RULE_HEIGHT
    ]
    regions = [
        [l for l in _group_words_into_lines(region)
         if not _in_table(_to_bbox(l.x0, l.top, l.x1, l.bottom, page))]
        for region in split_regions(words, rules, grids)
    ]
    lines = [l for region in regions for l in region]

    if lines:
        sizes = [l.size for l in lines if l.size]
        body_median = statistics.median(sizes) if sizes else 0.0
        heights = [l.bottom - l.top for l in lines if l.bottom > l.top]
        median_line_height = statistics.median(heights) if heights else 12.0

        order = 0
        for region in regions:
            for block in _group_lines_into_blocks(region, body_median, median_line_height):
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
                elif _CAPTION_RE.match(text):
                    _add("caption", bbox, config.GEOMETRY_CONFIDENCE["caption"], order)
                else:
                    _add("text", bbox, config.GEOMETRY_CONFIDENCE["text"], order)
                order += 1

    # Figures: raster images plus clustered vector graphics.
    graphic_boxes = [
        (g["x0"], g["top"], g["x1"], g["bottom"])
        for g in (page.images + page.curves + page.rects + page.lines)
    ]
    if len(graphic_boxes) > config.FIGURE_CLUSTER_MAX_PRIMITIVES:
        _log.warning(
            "page %d: %d graphic primitives exceeds cap %d; skipping figure clustering",
            page_num, len(graphic_boxes), config.FIGURE_CLUSTER_MAX_PRIMITIVES,
        )
        graphic_boxes = []
    for x0, top, x1, bottom in _cluster_graphics(graphic_boxes, config.FIGURE_CLUSTER_GAP):
        bbox = _to_bbox(x0, top, x1, bottom, page)
        if bbox.area < page_area * config.FIGURE_MIN_AREA_RATIO:
            continue
        if _in_table(bbox):
            continue
        line_bboxes = [_to_bbox(l.x0, l.top, l.x1, l.bottom, page) for l in lines]
        if config.FIGURE_OVERLAP_BY_AREA:
            covered = math.fsum(bbox_intersection_area(bbox, lb) for lb in line_bboxes)
            if bbox.area > 0 and covered / bbox.area > config.FIGURE_MAX_TEXT_OVERLAP:
                continue
        else:
            text_overlap = sum(1 for lb in line_bboxes if bbox_overlap(bbox, lb) > 0)
            if lines and text_overlap / max(len(lines), 1) > config.FIGURE_MAX_TEXT_OVERLAP:
                continue
        _add("figure", bbox, config.GEOMETRY_CONFIDENCE["figure"])

    return proposals


def detect(pdf_path: str, *, password: str | None = None) -> List[Proposal]:
    """Detect layout proposals across every page of a PDF."""
    proposals: List[Proposal] = []
    with open_pdf(pdf_path, password=password) as pdf:
        for page_num, page in enumerate(pdf.pages):
            proposals.extend(detect_page(page, page_num))
    return proposals
