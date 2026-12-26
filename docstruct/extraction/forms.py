"""Form fields: what was typed or ticked in a fillable form, and "label: value" pairs.

The content of a fillable field is stored beside the page, not on it, so reading the page
alone returns an empty form. The same goes for text that a PDF viewer lets one type
anywhere on a page. Both are put on the page here, at the place where a viewer shows them.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from typing import Any, Iterator, List, Optional, Tuple

from pdfminer.pdftypes import resolve1
from pdfminer.psparser import PSLiteral
from pdfminer.utils import decode_text

from docstruct import config
from docstruct.geometry.tables import group_rows

CHECKED, UNCHECKED = "\u2611", "\u2610"
_HIDDEN = 1 << 1
_PUSH_BUTTON = 1 << 16


def _inherited(field: dict, key: str) -> Any:
    """A value of a field, which may be written on one of its parents."""
    for _ in range(8):
        if key in field:
            return resolve1(field[key])
        parent = resolve1(field.get("Parent"))
        if not isinstance(parent, dict):
            return None
        field = parent
    return None


def _string(value: Any) -> str:
    value = resolve1(value)
    if isinstance(value, PSLiteral):
        value = value.name
    if isinstance(value, list):
        return ", ".join(filter(None, map(_string, value)))
    if isinstance(value, bytes):
        value = decode_text(value)
    return value.replace("\r\n", "\n").replace("\r", "\n").strip() if isinstance(value, str) else ""


def _field_value(field: dict) -> Optional[str]:
    kind = _string(_inherited(field, "FT"))
    if kind == "Btn":
        if int(_inherited(field, "Ff") or 0) & _PUSH_BUTTON:
            return None
        state = _string(field.get("AS")) or _string(_inherited(field, "V"))
        return UNCHECKED if state in ("", "Off") else CHECKED
    return _string(_inherited(field, "V")) if kind in ("Tx", "Ch") else None


def _write(page, text: str, annot: dict) -> None:
    """Put text on the page, inside the box of an annotation, a character object per word."""
    lines = text.split("\n")
    height = annot["bottom"] - annot["top"]
    size = max(min(0.75 * height / len(lines), config.FORM_TEXT_SIZE), 1.0)
    chars = page.objects.setdefault("char", [])
    # One line stands in the middle of its field, several start at the top.
    top = (annot["top"] + annot["bottom"] - size) / 2 if len(lines) == 1 else annot["top"]
    for n, line in enumerate(lines):
        words = line.split()
        advance = min(size / 2, (annot["x1"] - annot["x0"]) / max(len(" ".join(words)), 1))
        x = annot["x0"]
        for word in " ".join(words).replace(" ", "\0 \0").split("\0"):
            y0, x1 = top + n * 1.2 * size, x + advance * len(word)
            chars.append({
                "object_type": "char", "text": word, "fontname": "Form", "size": round(size, 1),
                "upright": True, "x0": x, "x1": x1, "top": y0, "bottom": y0 + size,
                "doctop": y0 + page.initial_doctop, "y0": page.height - y0 - size,
                "y1": page.height - y0, "width": x1 - x, "height": size,
            })
            x = x1


def _annotations(page) -> Iterator[Tuple[dict, dict]]:
    """Each annotation with its box. ``page.annots`` resolves everything an annotation
    points to, and never returns when two of them point to each other."""
    for ref in resolve1(page.page_obj.annots) or []:
        data = resolve1(ref)
        rect = resolve1(data.get("Rect")) if isinstance(data, dict) else None
        if not isinstance(rect, list) or len(rect) != 4:
            continue
        rect = [resolve1(v) for v in rect]
        if not all(isinstance(v, (int, float)) for v in rect):
            continue
        left, low, right, high = page.page_obj.mediabox
        width, height = right - left, high - low
        points = [(rect[0] - left, rect[1] - low), (rect[2] - left, rect[3] - low)]
        for _ in range(page.page_obj.rotate // 90 % 4):
            points = [(y, width - x) for x, y in points]
            width, height = height, width
        (ax, ay), (bx, by) = points
        dx, dy = page.mediabox[0], page.mediabox[1]
        yield data, {
            "x0": min(ax, bx) + dx, "x1": max(ax, bx) + dx,
            "top": height - max(ay, by) + dy, "bottom": height - min(ay, by) + dy,
        }


def _label_near(words: List[dict], box: dict, button: bool) -> str:
    """The printed text that says what a field is for: to the right of a checkbox, to the
    left of or above any other field."""
    if not words:
        return ""
    em = statistics.median(w["bottom"] - w["top"] for w in words)
    y = (box["top"] + box["bottom"]) / 2

    def run(row: List[dict], step: int) -> str:
        """Words from the field outwards, up to a wide gap."""
        out: List[dict] = []
        edge = box["x1"] if step > 0 else box["x0"]
        for w in sorted(row, key=lambda w: step * w["x0"]):
            gap = w["x0"] - edge if step > 0 else edge - w["x1"]
            if gap < -em or gap > (1.5 if out else 3) * em or len(out) == config.FORM_LABEL_WORDS:
                break
            out.append(w)
            edge = w["x1"] if step > 0 else w["x0"]
        return " ".join(w["text"] for w in sorted(out, key=lambda w: w["x0"])).strip(" :")

    row = [w for w in words if w["top"] - 2 <= y <= w["bottom"] + 2]
    right = [w for w in row if w["x0"] >= box["x1"] - em / 2]
    left = [w for w in row if w["x1"] <= box["x0"] + em / 2]
    if label := run(right, 1) if button else run(left, -1):
        return label
    above = [
        w for w in words
        if -em / 2 <= box["top"] - w["bottom"] <= 1.5 * em and w["x1"] > box["x0"] - em and w["x0"] < box["x1"]
    ]
    if button or not above:
        return run(left, -1) if button else ""
    lowest = max(w["bottom"] for w in above)
    line = [w for w in above if lowest - w["bottom"] < em / 2]
    return " ".join(w["text"] for w in sorted(line, key=lambda w: w["x0"])[: config.FORM_LABEL_WORDS]).strip(" :")


def read_annotations(page) -> Tuple[List[dict], List[str]]:
    """Write the fields of a page on it. Returns the fields, and the notes pinned to it."""
    fields: List[dict] = []
    notes: List[str] = []
    words: Optional[List[dict]] = None
    for data, annot in _annotations(page):
        if int(resolve1(data.get("F")) or 0) & _HIDDEN:
            continue
        kind = _string(data.get("Subtype"))
        if kind == "Text":
            if note := _string(data.get("Contents")):
                notes.append(note)
        elif kind == "FreeText":
            if text := _string(data.get("Contents")):
                _write(page, text, annot)
        elif kind == "Widget":
            value = _field_value(data)
            if value is None:
                continue
            if words is None:  # before any value is written among them
                found = page.filter(lambda o: o.get("upright", True)).extract_words()
                words = [w for w in found if any(c.isalnum() for c in w["text"])]  # no dot leaders
            label = _string(_inherited(data, "TU")) or _label_near(words, annot, value in (CHECKED, UNCHECKED))
            if value:
                _write(page, value, annot)
            name = _string(_inherited(data, "T"))
            box = [round(annot[k], 1) for k in ("x0", "top", "x1", "bottom")]
            fields.append({
                "name": label or name, "value": value, "page": page.page_number - 1, "bbox": box, "field": name,
            })
    return fields, notes


def _segments(row: List[dict], em: float) -> List[List[dict]]:
    """Words of a row, cut at wide gaps and after a word that ends with a colon."""
    out: List[List[dict]] = []
    for word in row:
        if (
            not out
            or out[-1][-1]["text"].endswith(":")
            or word["x0"] - out[-1][-1]["x1"] > config.FORM_GAP * em
        ):
            out.append([])
        out[-1].append(word)
    return out


def _span(words: List[dict]) -> List[float]:
    return [min(w["x0"] for w in words), min(w["top"] for w in words),
            max(w["x1"] for w in words), max(w["bottom"] for w in words)]


def find_pairs(page) -> List[dict]:
    """The "label: value" pairs of a page, if it has as many as a form has.

    The value stands to the right of its label or, in a form with boxes, below it.
    """
    words = [w for w in page.filter(lambda o: o.get("upright", True)).extract_words() if w["text"].strip()]
    if not words:
        return []
    em = statistics.median(w["bottom"] - w["top"] for w in words)
    rows = [_segments(row, em) for row in group_rows(words)]

    def is_label(segment: List[dict]) -> bool:
        return (
            segment[-1]["text"].endswith(":")
            and len(segment) <= config.FORM_LABEL_WORDS
            and any(c.isalpha() for w in segment for c in w["text"])
        )

    pairs = []
    for n, row in enumerate(rows):
        for i, label in enumerate(row):
            if not is_label(label):
                continue
            value: List[dict] = []
            for segment in row[i + 1:]:
                if is_label(segment):
                    break
                value += segment
            if not value and n + 1 < len(rows):
                x0, _, _, bottom = _span(label)
                value = next((
                    s for s in rows[n + 1]
                    if not is_label(s) and abs(s[0]["x0"] - x0) <= 2 * em and s[0]["top"] - bottom <= 1.5 * em
                ), [])
            if value:
                pairs.append({
                    "name": " ".join(w["text"] for w in label).rstrip(" :"),
                    "value": " ".join(w["text"] for w in value),
                    "page": page.page_number - 1,
                    "bbox": [round(v, 1) for v in _span(label + value)],
                })
    return pairs if len(pairs) >= config.FORM_MIN_PAIRS else []


def _field_rows(block, lines, height):
    box = block.bbox
    tokens = list(re.finditer(r"\S+", block.text))
    words = [t.group() for t in tokens]
    starts = {}
    occupied = set()
    for x, y, phrase in lines:
        if not (box.x0 <= x <= box.x1 and box.y0 <= y <= box.y1):
            continue
        for i, word in enumerate(words):
            if word != phrase[0] or words[i:i + len(phrase)] != phrase:
                continue
            span = range(i, i + len(phrase))
            if occupied.isdisjoint(span):
                occupied.update(span)
                starts[i] = x, y
                break
    if len(starts) < 2:
        return
    indices = sorted(starts)
    cells = [(*starts[i], block.text[tokens[i].start():tokens[end - 1].end()])
             for i, end in zip(indices, indices[1:] + [len(tokens)])]
    rows = []
    for cell in sorted(cells, key=lambda c: c[1]):
        if not rows or cell[1] - rows[-1][0][1] > config.FORM_ROW_OFFSET * height:
            rows.append([])
        rows[-1].append(cell)
    if all(len(row) == 1 for row in rows):
        return
    for row in rows:
        row.sort(key=lambda c: c[0])
    for row, below in zip(rows, rows[1:]):
        if len(row) < 2 or not all(t.isupper() for _, _, t in row):
            continue
        for label in row.copy():
            x, y, _ = label
            value = min(below, key=lambda c: abs(c[0] - x), default=None)
            if value and abs(value[0] - x) < height and 0 < value[1] - y <= config.FORM_VALUE_GAP * height:
                below.remove(value)
                row.insert(row.index(label) + 1, value)
    if cells != [cell for row in rows for cell in row]:
        prefix = block.text[:tokens[indices[0]].start()]
        block.text = prefix + "\n".join(" ".join(t for _, _, t in row) for row in rows if row)


def order_fields(blocks, words):
    height = statistics.median(w.bottom - w.top for w in words)
    grouped = defaultdict(list)
    for w in words:
        grouped[w.line].append(w)
    lines = [(ws[0].x0, (ws[0].top + ws[0].bottom) / 2, [w.text for w in ws]) for ws in grouped.values()]
    lines.sort(key=lambda line: -len(line[2]))
    for block in blocks:
        if block.text and block.label not in ("caption", "furniture"):
            _field_rows(block, lines, height)
