"""Fill block text (and header font size) by cropping the source PDF."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from typing import List

import numpy as np
from pdfplumber.utils import crop_to_bbox

from docstruct import config
from docstruct.schema import Block, BoundingBox

_HYPHEN_BREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_MIRROR = str.maketrans("()[]{}<>«»‹›〈〉《》【】（）", ")(][}{><»«›‹〉〈》《】【）（")
_RUN = re.compile(r"L+(?:[ .'-]+L+)*N*|N+(?:[.,:/+\-٬٫]N+)*L*|.", re.DOTALL)
_DIRECTION = {"R": "R", "AL": "R", "EN": "N", "AN": "N", "L": "L"}


def _logical_line(line: str, region) -> str:
    classes = [unicodedata.bidirectional(c) for c in line]
    if "R" not in classes and "AL" not in classes:
        return line
    if region is not None and any(
        ("confidence" in c or c["fontname"] == "Form") and c["text"] in line
        and any(unicodedata.bidirectional(ch) in ("R", "AL") for ch in c["text"])
        for c in region.chars
    ):
        return line
    glyphs, kinds = [], []
    for c, kind in zip(line, classes):
        if kind == "NSM" and glyphs:
            glyphs[-1] += c
            continue
        glyphs.append(c)
        kinds.append(_DIRECTION.get(kind, c))
    order = "".join(kinds)
    strong = re.sub("[^LR]", "", order)
    rtl = strong.startswith("R") or (strong.endswith("R") and strong.count("R") > strong.count("L"))
    spans = [(0, len(order))] if rtl else [m.span() for m in re.finditer("R(?:[^L]*R)?", order)]
    for start, end in reversed(spans):
        runs = ["".join(glyphs[m.start():m.end()]) for m in _RUN.finditer(order, start, end)]
        glyphs[start:end] = ["".join(reversed(runs)).translate(_MIRROR)]
    return "".join(glyphs)


def reading_order(text: str, region=None) -> str:
    if text.isascii():
        return text
    return "\n".join(_logical_line(line, region) for line in text.split("\n"))


def _text_kwargs() -> dict:
    ratio = config.TEXT_X_TOLERANCE_RATIO
    return {"x_tolerance_ratio": ratio} if ratio else {}


def region_text(region) -> str:
    text = (region.extract_text(**_text_kwargs()) or "").strip()
    words = text.split()
    singles = sum(len(w) == 1 and w.isalpha() for w in words)
    if config.TEXT_X_TOLERANCE_RATIO and singles >= max(
        config.TEXT_MIN_SINGLE_LETTERS, config.TEXT_SINGLE_LETTER_SHARE * len(words)
    ):
        plain = (region.extract_text() or "").strip()
        other = plain.split()
        if (
            "".join(other) == "".join(words)
            and Counter(w for w in words if len(w) > 1) <= Counter(other)
            and sum(len(w) == 1 and w.isalpha() for w in other) < singles
        ):
            text = plain
    return reading_order(text, region)


def _clean_text(text: str) -> str:
    """Apply the gated, deterministic text-normalization passes to extracted text."""
    if config.DEHYPHENATE:
        text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    if config.NORMALIZE_TEXT:
        text = unicodedata.normalize("NFKC", text).replace(chr(0x00AD), "")
    return text


def attach_scripts(chars: List[dict]) -> None:
    """Move subscripts and superscripts onto the row of the character they follow.

    ``chars`` are in drawing order, which puts a script right after its base. A script
    under or over another one (a small fraction, or both limits of a sum) is left alone,
    together with its partner: on one row their characters would interleave.
    """
    base, run = None, []
    for char in [*chars, None]:
        if char is not None and base is not None and _is_small_beside(char, base):
            end = (run[-1] if run else base)["x1"]
            middle = (char["top"] + char["bottom"]) / 2
            if (
                base["top"] <= middle <= base["bottom"]
                and abs(char["x0"] - end) <= config.SCRIPT_MAX_GAP * base["size"]
            ):
                run.append(char)
                continue
            if (
                run and run[0]["x0"] < char["x1"] and char["x0"] < end
                and abs(char["top"] - base["top"]) < base["size"]
            ):
                run, base = [], None
                continue
        for script in run:
            for key in ("top", "bottom", "doctop"):
                script[key] = base[key]
        run = []
        base = char


def _is_small_beside(char: dict, base: dict) -> bool:
    low, high = (r * base["size"] for r in (config.SCRIPT_MIN_SIZE, config.SCRIPT_MAX_SIZE))
    return (
        low <= char["size"] <= high
        and char["upright"]
        and base["upright"]
        and not char["text"].isspace()
        and not base["text"].isspace()
    )


def crop_objects(page, bbox: BoundingBox, kinds=("char",), chars=None):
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
                o for o in (chars if chars is not None and kind == "char" else page.objects[kind])
                if o["x1"] >= x0 and o["x0"] <= x1 and o["bottom"] >= top and o["top"] <= bottom
            ],
            region.bbox,
        )
        for kind in kinds
        if kind in page.objects
    }
    return region


def _own_chars(page, blocks: List[Block]) -> List[List[dict]]:
    """The characters of each block. Boxes of tight lines overlap, and a character in two
    of them would be read twice: it goes to the one that covers more of its height."""
    chars = page.chars
    if not chars or not blocks:
        return [[] for _ in blocks]
    c = np.array([(o["x0"], o["top"], o["x1"], o["bottom"]) for o in chars], dtype=float)
    b = np.array([(k.bbox.x0, k.bbox.y0, k.bbox.x1, k.bbox.y1) for k in blocks], dtype=float)
    x = (c[:, 0] + c[:, 2]) / 2
    beside = (b[:, 0, None] <= x) & (x <= b[:, 2, None])
    shared = np.minimum(b[:, 3, None], c[:, 3]) - np.maximum(b[:, 1, None], c[:, 1])
    share = np.where(beside, shared / np.maximum(c[:, 3] - c[:, 1], 1e-6), 0.0)
    # Of two that hold it whole, the smaller box is the closer one.
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    rank = np.round(share, 2) - (area / (area.max() + 1.0) * 1e-3)[:, None]
    owner = np.where(share.max(axis=0) > 0, rank.argmax(axis=0), -1)
    return [[chars[i] for i in np.flatnonzero((owner == n) | (owner == -1))] for n in range(len(blocks))]


def _crop(page, bbox: BoundingBox, chars=None):
    region = crop_objects(page, bbox, chars=chars)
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


def extract_text(page, bbox: BoundingBox, chars=None) -> str:
    """Extract text contained in a bbox on a pdfplumber page."""
    region = _crop(page, bbox, chars)
    if region is None:
        return ""
    return _clean_text(region_text(region))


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
    for block, chars in zip(blocks, _own_chars(page, blocks)):
        if block.label in ("text", "header", "caption", "figure"):
            block.text = extract_text(page, block.bbox, chars)
        if block.label == "header":
            block.font_size = median_font_size(page, block.bbox)
            if config.HEADER_RANK_BY_WEIGHT:
                block.is_bold = is_bold_region(page, block.bbox)
