"""Fill block text (and header font size) by cropping the source PDF."""

from __future__ import annotations

import re
import statistics
import unicodedata
from typing import List

from pdfplumber.utils import crop_to_bbox

from docstruct import config
from docstruct.schema import Block, BoundingBox

_HYPHEN_BREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")


def _text_kwargs() -> dict:
    ratio = config.TEXT_X_TOLERANCE_RATIO
    return {"x_tolerance_ratio": ratio} if ratio else {}


def _clean_text(text: str) -> str:
    """Apply the gated, deterministic text-normalization passes to extracted text."""
    if config.DEHYPHENATE:
        text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    if config.NORMALIZE_TEXT:
        text = unicodedata.normalize("NFKC", text).replace(chr(0x00AD), "")
    return text


def crop_objects(page, bbox: BoundingBox, kinds=("char",)):
    """``page.crop`` clamped to the page and holding only ``kinds``, or None if empty.

    pdfplumber's own crop runs its clipping arithmetic on every object of the page for
    every block. Rejecting the objects that miss the box first leaves the same region.
    """
    x0 = max(0, bbox.x0)
    top = max(0, bbox.y0)
    x1 = min(page.width, bbox.x1)
    bottom = min(page.height, bbox.y1)
    if x1 <= x0 or bottom <= top:
        return None
    region = page.crop((x0, top, x1, bottom))
    region._objects = {
        kind: crop_to_bbox(
            [
                o for o in page.objects[kind]
                if o["x1"] >= x0 and o["x0"] <= x1 and o["bottom"] >= top and o["top"] <= bottom
            ],
            region.bbox,
        )
        for kind in kinds
        if kind in page.objects
    }
    return region


def _crop(page, bbox: BoundingBox):
    region = crop_objects(page, bbox)
    if region is None:
        return None
    if config.DEDUPE_CHARS:
        region = region.dedupe_chars(tolerance=1)
    # Exclude rotated/vertical glyphs so margin text doesn't pollute block text.
    return region.filter(lambda obj: obj.get("upright", True))


def is_mostly_rotated(page) -> bool:
    """Whether most of a page's characters are sideways, so extraction skips them."""
    chars = page.chars
    return sum(not c.get("upright", True) for c in chars) > len(chars) / 2


def extract_text(page, bbox: BoundingBox) -> str:
    """Extract text contained in a bbox on a pdfplumber page."""
    region = _crop(page, bbox)
    if region is None:
        return ""
    return _clean_text((region.extract_text(**_text_kwargs()) or "").strip())


def median_font_size(page, bbox: BoundingBox) -> float | None:
    """Median character size inside a bbox, used to rank header levels."""
    region = _crop(page, bbox)
    if region is None:
        return None
    sizes = [c.get("size") for c in region.chars if c.get("size")]
    return round(statistics.median(sizes), 2) if sizes else None


def is_bold_region(page, bbox: BoundingBox) -> bool | None:
    """Whether a majority of a bbox's characters are bold, or None if no chars."""
    region = _crop(page, bbox)
    if region is None:
        return None
    fonts = [(c.get("fontname", "") or "").lower() for c in region.chars]
    if not fonts:
        return None
    bold = sum(any(m in f for m in config.BOLD_FONT_MARKERS) for f in fonts)
    return bold > len(fonts) / 2


def populate_text(page, blocks: List[Block]) -> None:
    """Set ``text`` on one page's text-bearing blocks and ``font_size`` on headers."""
    for block in blocks:
        if block.label in ("text", "header", "caption"):
            block.text = extract_text(page, block.bbox)
        if block.label == "header":
            block.font_size = median_font_size(page, block.bbox)
            if config.HEADER_RANK_BY_WEIGHT:
                block.is_bold = is_bold_region(page, block.bbox)
