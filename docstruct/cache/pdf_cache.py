"""Disk cache for geometry proposals, keyed by PDF content hash.

Detection is deterministic, so caching by file hash lets tests and re-runs skip
re-detection entirely. Proposals serialize to JSON via dataclass dicts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from dataclasses import asdict
from typing import Callable, List, Optional

import pdfminer
import pdfplumber

import docstruct
from docstruct import config
from docstruct.errors import open_file
from docstruct.schema import BoundingBox, Proposal

# Every config value that can change block output (detection, deduplication, reading order,
# text/table extraction, furniture, containment). Chunking keys are deliberately
# absent — they are what the block cache exists to let us vary cheaply.
_LAYOUT_CONFIG_KEYS = (
    "CLIP_TOLERANCE_PT",
    "CID_MIN_IOU",
    "NMS_IOU_THRESHOLD",
    "BLOCK_CONFIDENCE_SCALE",
    "CAPTION_MAX_DISTANCE",
    "GUTTER_MIN_WIDTH",
    "GUTTER_MIN_LINES",
    "GUTTER_MIN_LETTERS",
    "GUTTER_MAX_DIGIT_SHARE",
    "GUTTER_SEGMENT_GAP",
    "GUTTER_SUBROW_DISTANCE",
    "GUTTER_MAX_SWITCHES",
    "GUTTER_MIN_LINES_DRAWN_ACROSS",
    "GUTTER_MIN_LETTERS_DRAWN_ACROSS",
    "GUTTER_PARAGRAPH_GAP",
    "GUTTER_GRID_MIN_SHARED",
    "GUTTER_GRID_SHARE",
    "GUTTER_GRID_MIN_SWITCHES",
    "GUTTER_TABLE_MIN_COLUMNS",
    "GUTTER_MIN_RULE",
    "GUTTER_MAX_RULE_HEIGHT",
    "GUTTER_EDGE_GAP",
    "GUTTER_MAX_SPLITS",
    "LINE_Y_TOLERANCE",
    "PARAGRAPH_GAP_FACTOR",
    "HEADER_SIZE_RATIO",
    "HEADER_BOLD_RATIO",
    "HEADER_SMALL_TOP",
    "HEADER_ITALIC_MARKERS",
    "HEADER_MAX_LINES",
    "HEADER_MAX_WORDS",
    "HEADER_MIN_LETTERS",
    "QUOTE_MIN_WORDS",
    "HEADER_PLAIN_WORDS",
    "HEADER_PLAIN_WIDTH",
    "HEADER_PLAIN_BELOW",
    "HEADER_PLAIN_GAP",
    "HEADER_FACE_RATIO",
    "HEADER_FACE_GAP",
    "HEADER_BODY_WORDS",
    "HEADER_DIRECTORY_NAMES",
    "CAPTION_MAX_WORDS",
    "CAPTION_MAX_SIZE",
    "CAPTION_MAX_GAP",
    "CAPTION_MIN_DEPTH",
    "CAPTION_IMAGE_AREA",
    "CAPTION_LINE_GAP",
    "CAPTION_TORN_GAP",
    "CAPTION_SHORT_WORDS",
    "CAPTION_COLUMN_WIDTH",
    "CAPTION_OVERHANG",
    "CAPTION_SIDE_WIDTH",
    "CAPTION_CHART_DEPTH",
    "CAPTION_CHART_TICKS",
    "HEADER_LONG_RATIO",
    "HEADER_MAX_WIDTH",
    "HEADER_MIN_CAPITALS",
    "HEADER_RUN_MAX_WORDS",
    "BOLD_FONT_MARKERS",
    "HEADER_BOLD_BONUS",
    "HEADER_RANK_BY_WEIGHT",
    "GEOMETRY_CONFIDENCE_CEIL",
    "GEOMETRY_CONFIDENCE",
    "FIGURE_BACKGROUND_RATIO",
    "FIGURE_MIN_AREA_RATIO",
    "FIGURE_CLUSTER_GAP",
    "FIGURE_CLUSTER_MAX_PRIMITIVES",
    "FIGURE_CLUSTER_MAX_CELLS",
    "FIGURE_STRIP_MAX_CHECKS",
    "FIGURE_RULE_SPAN",
    "FIGURE_HEADER_HEIGHT",
    "FIGURE_SIDE_MARGIN",
    "FIGURE_DOT_SPAN",
    "FIGURE_DOT_GAP",
    "FIGURE_PLOT_CURVES",
    "FIGURE_PANEL_AREA",
    "FIGURE_PANEL_GAP",
    "FIGURE_FRAME_AREA",
    "FIGURE_FRAME_MAX_AREA",
    "FIGURE_FRAME_MARKS",
    "FIGURE_SEARCH_GAP",
    "FIGURE_SEARCH_CURVES",
    "FIGURE_SEARCH_LIMIT",
    "FIGURE_MAX_AREA_RATIO",
    "FIGURE_BAND_WIDTH",
    "FIGURE_LABEL_GAP",
    "FIGURE_AXIS_REACH",
    "FIGURE_LABEL_WORDS",
    "FIGURE_MAX_PROSE_SHARE",
    "LABEL_MIN_PAIRS",
    "LABEL_MARKED_SHARE",
    "LABEL_EDGE_PLAY",
    "LABEL_SPLIT_GAP",
    "LABEL_MIN_WIDTH",
    "LABEL_MAX_WIDTH",
    "LABEL_ROW_PITCH",
    "LABEL_VALUE_DELAY",
    "LABEL_BREAK",
    "LABEL_EXTRA_GAP",
    "LABEL_MAX_LINES",
    "LABEL_ALIGNED_SHARE",
    "LABEL_ODD_SHARE",
    "TABLE_MIN_ROWS",
    "TABLE_BREAK_EDGE",
    "TABLE_BREAK_TOP",
    "TABLE_BREAK_INSET",
    "TABLE_BREAK_DRAWN",
    "TABLE_NOTE_WORDS",
    "TABLE_GRID_MIN_COVERAGE",
    "TABLE_CELL_GAP",
    "TABLE_NARROW_GAP",
    "TABLE_COLUMN_GAP",
    "TABLE_ROWS_PER_CROSSING",
    "TABLE_MIN_DATA_ROWS",
    "TABLE_NUMERIC_SHARE",
    "TABLE_COLUMN_FILL",
    "TABLE_SHORT_CELL",
    "TABLE_MAX_LABEL_ROWS",
    "TABLE_ROW_GAP",
    "TABLE_MAX_HEADER_ROWS",
    "TABLE_WRAP_PITCH",
    "TABLE_SPAN_PLAY",
    "TABLE_HEAD_SPACE",
    "TABLE_HEAD_GAP",
    "TABLE_EDGE_PLAY",
    "TABLE_CURRENCY_GAP",
    "TABLE_WORD_ROWS",
    "TABLE_BOX_HEADER_GAP",
    "TABLE_CENTRE_PLAY",
    "TABLE_WORD_GAP",
    "TABLE_WORD_ALIGNED",
    "FORM_TEXT_SIZE",
    "FORM_GAP",
    "FORM_LABEL_WORDS",
    "FORM_MIN_PAIRS",
    "TABLE_BAND_PLAY",
    "TABLE_RULE_GAP",
    "TABLE_BAND_GAP",
    "TABLE_MISRULED_CELLS",
    "TABLE_SETTINGS",
    "TABLE_MAX_INTERSECTIONS",
    "TABLE_SERIALIZATION",
    "MERGE_MULTIPAGE_TABLES",
    "MULTIPAGE_TABLE_X_TOLERANCE",
    "TEXT_X_TOLERANCE_RATIO",
    "SCRIPT_MIN_SIZE",
    "SCRIPT_MAX_SIZE",
    "SCRIPT_MAX_GAP",
    "DEDUPE_CHARS",
    "NORMALIZE_TEXT",
    "DEHYPHENATE",
    "STRIP_PAGE_FURNITURE",
    "FURNITURE_MARGIN",
    "FURNITURE_MIN_GAP",
    "FURNITURE_MAX_WORDS",
    "FURNITURE_MAX_SIZE",
    "FURNITURE_LONG_WORDS",
    "FURNITURE_MAX_LINES",
    "FURNITURE_MIN_DIGITS",
    "FURNITURE_NUMBERED_MARGIN",
    "FURNITURE_LINE_HEIGHT",
    "FURNITURE_MASTHEAD_HEIGHT",
    "FURNITURE_TITLE_INSET",
    "FURNITURE_TITLE_SIZE",
    "FURNITURE_FINE_PRINT",
    "FURNITURE_MIN_PAGES",
    "FURNITURE_PAGE_SHARE",
    "FURNITURE_MANY_PAGES",
    "FURNITURE_Y_TOLERANCE",
    "LABEL_AWARE_CONTAINMENT",
    "CONTAINMENT_MIN_RATIO",
    "CAPTION_PREFIX_PATTERN",
    "EXTRACTION_BACKEND",
    "OCR_LANGUAGES",
    "OCR_DPI",
    "OCR_MAX_SIDE",
    "OCR_MIN_CONFIDENCE",
    "OCR_MIN_CONFIDENCE_INDIC",
    "OCR_MIN_CHARS",
    "OCR_GARBLED_SHARE",
    "OCR_CHECKBOX_SIZE",
    "OCR_CHECKBOX_SIDES",
    "OCR_CHECKBOX_MARK",
    "OCR_CHECKBOX_FULL",
    "OCR_HEADER_RATIO",
    "OCR_TIGHT_PITCH",
    "OCR_SURE_HEADER",
    "OCR_STRAY_SIGNS",
    "OCR_MIN_IMAGE_AREA",
    "OCR_BLANK_ROW",
    "OCR_MAX_SKEW",
    "OCR_MIN_RULE",
    "OCR_MAX_RULE_WIDTH",
    "OCR_MIN_PICTURE_INK",
    "OCR_BOLD_STROKE",
    "OCR_SOLID_LINE",
    "OCR_TITLE_GAP",
    "OCR_TITLE_REACH",
    "OCR_TITLE_LINES",
    "OCR_TITLE_WORDS",
    "OCR_TITLE_RATIO",
    "OCR_TITLE_STYLED",
)


def layout_config_fingerprint() -> str:
    """Short hash of everything besides the PDF that can change block output: the
    config values and the versions docs/API.md lists as limits of determinism."""
    versions = (
        2,  # Block table span and header metadata
        docstruct.__version__,
        pdfplumber.__version__,
        pdfminer.__version__,
        sys.version_info[:2],
    )
    keys = _LAYOUT_CONFIG_KEYS
    if config.LAYOUT_BACKEND is not None:
        keys += (
            "LAYOUT_BACKEND", "LAYOUT_MIN_SCORE", "LAYOUT_DUPLICATE",
            "LAYOUT_DPI",
            "LAYOUT_AMOUNT_SHARE", "LAYOUT_MIN_AMOUNTS", "LAYOUT_PHOTO_SHARE",
        )
    payload = json.dumps(
        {"versions": versions, **{k: getattr(config, k) for k in keys}},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def file_hash(path: str) -> str:
    """SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open_file(path) as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_entry(path: str, decode: Callable):
    """``decode`` of a cache file's text, or ``None`` (a miss: re-derive the entry) when
    the file is absent, being replaced by another process, or corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return decode(fh.read())
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write_atomic(path: str, text: str) -> None:
    """Write ``text`` to ``path`` so readers and other writers never see half a file."""
    tmp = f"{path}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except PermissionError:
        # Windows refuses to replace a file another process has open. That file is the
        # same entry (the name is a content hash), so losing this write costs nothing.
        if not os.path.exists(path):
            raise
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def proposals_to_json(proposals: List[Proposal]) -> str:
    return json.dumps([asdict(p) for p in proposals])


def proposals_from_json(payload: str) -> List[Proposal]:
    data = json.loads(payload)
    return [
        Proposal(**{**d, "bbox": BoundingBox(**d["bbox"])})
        for d in data
    ]


class ProposalCache:
    """JSON-on-disk cache of ``List[Proposal]`` keyed by file hash + layout config."""

    def __init__(self, cache_dir: str) -> None:
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _path(self, pdf_path: str) -> str:
        name = f"{file_hash(pdf_path)}.geometry.{layout_config_fingerprint()}.json"
        return os.path.join(self.cache_dir, name)

    def get(self, pdf_path: str) -> Optional[List[Proposal]]:
        return read_entry(self._path(pdf_path), proposals_from_json)

    def set(self, pdf_path: str, proposals: List[Proposal]) -> None:
        write_atomic(self._path(pdf_path), proposals_to_json(proposals))
