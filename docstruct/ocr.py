"""Read the text of page images, and hand it to the rest of the pipeline as page objects.

A backend only turns a picture into words with positions. Everything after it (columns,
headings, tables, reading order, chunks) is the same code that runs on a digital page:
the words become pdfplumber characters, and the ruled lines and pictures found in the
image become the page's graphics.

A backend is a function from a page image and language codes to words::

    def my_ocr(image, languages):      # PIL image, ("en", "hi")
        return [Word("Total", 120, 40, 190, 62, confidence=0.98, line=0), ...]

    docstruct.parse("scan.pdf", extraction_backend=my_ocr)
"""

from __future__ import annotations

import csv
import functools
import io
import logging
import os
import re
import statistics
import subprocess
import unicodedata
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Sequence, Tuple, Union

from docstruct import config
from docstruct.errors import DocStructError

_log = logging.getLogger(__name__)
_INDIC_OR_ARABIC = re.compile(r"[\u0900-\u0d7f\u0600-\u06ff]")


class ExtractionBackendError(DocStructError):
    """The OCR backend is unknown, not installed, or failed on a page."""


@dataclass
class Word:
    """One recognised word, in pixels of the image, origin at the top left."""

    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    confidence: float = 1.0
    line: int = 0  # words of one printed line share a number


Backend = Callable[[object, Tuple[str, ...]], Sequence[Word]]


# --- Backends ---------------------------------------------------------------

_TESSERACT_CODES = {
    "en": "eng", "hi": "hin", "ta": "tam", "te": "tel", "mr": "mar", "ne": "nep", "sa": "san",
    "bn": "ben", "as": "asm", "gu": "guj", "pa": "pan", "or": "ori", "kn": "kan", "ml": "mal",
    "ur": "urd", "fr": "fra", "de": "deu", "es": "spa", "it": "ita", "pt": "por", "zh": "chi_sim",
}
# One PaddleOCR recognition model covers a script, and each of these also reads English.
_PADDLE_MODELS = {
    "en": "en", "hi": "devanagari", "mr": "devanagari", "ne": "devanagari", "sa": "devanagari",
    "ta": "ta", "te": "te", "fr": "latin", "de": "latin", "es": "latin", "it": "latin",
    "pt": "latin", "zh": "ch",
}


def tesseract(image, languages: Tuple[str, ...]) -> List[Word]:
    """Tesseract, through its command line program."""
    codes = "+".join(_TESSERACT_CODES.get(code, code) for code in languages)
    png = io.BytesIO()
    image.save(png, "PNG")
    command = ["tesseract", "stdin", "stdout", "-l", codes, "--dpi", str(config.OCR_DPI), "-c", "tessedit_create_tsv=1"]
    try:
        # Its own threads make one page no faster, and many times slower when several
        # processes read pages at once.
        run = subprocess.run(command, input=png.getvalue(), capture_output=True, check=True,
                             env={"OMP_THREAD_LIMIT": "1", **os.environ})
    except FileNotFoundError as exc:
        raise ExtractionBackendError("the tesseract program is not installed or not on PATH") from exc
    except subprocess.CalledProcessError as exc:
        reason = exc.stderr.decode("utf-8", "replace").strip()
        raise ExtractionBackendError(f"tesseract failed: {reason}") from exc
    lines: Dict[tuple, int] = {}
    words = []
    table = io.StringIO(run.stdout.decode("utf-8"))
    for row in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE):
        if row["level"] != "5" or not row["text"].strip():
            continue
        x0, top = int(row["left"]), int(row["top"])
        key = (row["block_num"], row["par_num"], row["line_num"])
        words.append(Word(
            row["text"], x0, top, x0 + int(row["width"]), top + int(row["height"]),
            float(row["conf"]) / 100, lines.setdefault(key, len(lines)),
        ))
    return words


@functools.lru_cache(maxsize=4)
def _paddle_engine(model: str):
    try:
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    except ImportError as exc:
        raise ExtractionBackendError('paddleocr needs: pip install "docstruct-rag[ocr]"') from exc
    return RapidOCR(params={
        "Rec.lang_type": LangRec(model),
        "Rec.ocr_version": OCRVersion.PPOCRV5,
        "Rec.model_type": ModelType.MOBILE,
        "Global.return_word_box": True,
        "Global.log_level": "error",
        "Global.text_score": 0.0,  # OCR_MIN_CONFIDENCE decides
    })


@functools.lru_cache(maxsize=1)
def _warn_devanagari() -> None:
    _log.warning(
        "PaddleOCR reads Devanagari poorly: 37%% of the characters on 25 Hindi test images, "
        "against 82%% for extraction_backend=\"tesseract\"."
    )


def paddleocr(image, languages: Tuple[str, ...]) -> List[Word]:
    """PaddleOCR's PP-OCR models, run on the CPU by RapidOCR and ONNX Runtime.

    With languages in several scripts every line is read once per script, and the reading
    the model is most sure of is kept.
    """
    import numpy as np

    unknown = [code for code in languages if code not in _PADDLE_MODELS]
    if unknown:
        raise ExtractionBackendError(
            f"paddleocr has no model for {unknown}; use one of {sorted(_PADDLE_MODELS)}, "
            'or extraction_backend="tesseract"'
        )
    models = list(dict.fromkeys(_PADDLE_MODELS[code] for code in languages))
    if "devanagari" in models:
        _warn_devanagari()
    if len(models) > 1 and "en" in models:
        models.remove("en")
    pixels = np.asarray(image.convert("RGB"))[:, :, ::-1]
    best: Dict[tuple, tuple] = {}
    for model in models:
        result = _paddle_engine(model)(pixels)
        if result.boxes is None:
            continue
        for box, score, words in zip(result.boxes, result.scores, result.word_results):
            key = tuple(box.ravel().tolist())
            if key not in best or score > best[key][0]:
                best[key] = (score, words)
    out = []
    for line, key in enumerate(sorted(best, key=lambda box: (min(box[1::2]), min(box[::2])))):
        for text, score, corners in best[key][1]:
            if text.strip():
                xs, ys = [p[0] for p in corners], [p[1] for p in corners]
                out.append(Word(text, min(xs), min(ys), max(xs), max(ys), float(score), line))
    return out


BACKENDS: Dict[str, Backend] = {"paddleocr": paddleocr, "tesseract": tesseract}


def get_backend(backend: Union[str, Backend]) -> Backend:
    if callable(backend):
        return backend
    if backend not in BACKENDS:
        raise ExtractionBackendError(
            f"unknown extraction backend {backend!r}; use one of {sorted(BACKENDS)} or a function"
        )
    return BACKENDS[backend]


# --- Which pages need it ----------------------------------------------------

def _is_unreadable(char: dict) -> bool:
    text = char["text"]
    return text.startswith("(cid:") or any(unicodedata.category(c) in ("Co", "Cn", "Cc") or c == "\ufffd" for c in text)


# Fonts that draw Indian letters at the codes of Latin ones: their text is "Hkkjr", not "\u092d\u093e\u0930\u0924".
_LEGACY_FONTS = re.compile(
    r"kruti|devlys|chanakya|shree-?(?:dev|lipi|tam|tel)|bamini|tscii|tab-|tam-|vanavil|anupama"
    r"|ismcti|dv-?tt|yogesh|walkman|aps-|akruti|hemalatha|suchitra",
    re.IGNORECASE,
)


def _is_garbled(chars: List[dict]) -> bool:
    if sum(map(_is_unreadable, chars)) > config.OCR_GARBLED_SHARE * len(chars):
        return True
    fonts = {c["fontname"] for c in chars}
    legacy = {f for f in fonts if _LEGACY_FONTS.search(f)}
    if legacy and sum(c["fontname"] in legacy for c in chars) > config.OCR_GARBLED_SHARE * len(chars):
        return True
    # A vowel sign always follows its consonant in correct text. Many PDFs list signs where
    # they are drawn, some of them before the consonant.
    signs = strays = 0
    for before, char in zip([{"text": " "}, *chars], chars):
        if unicodedata.category(char["text"][0]) in ("Mn", "Mc") and ord(char["text"][0]) >= 0x900:
            signs += 1
            strays += not (before["text"][-1].isalpha() or unicodedata.category(before["text"][-1])[0] == "M")
    return signs >= config.OCR_MIN_CHARS and strays > config.OCR_STRAY_SIGNS * signs


def reason_to_read(page) -> str | None:
    """Why a page needs OCR: "scanned", "garbled", "images", or None when it does not."""
    if sum(not c["text"].isspace() for c in page.chars) >= config.OCR_MIN_CHARS:
        if _is_garbled([c for c in page.chars if c["text"]]):
            return "garbled"
        return "images" if _pictures(page) else None
    return "scanned" if page.images or page.curves or page.rects or page.lines else None


def _pictures(page) -> List[dict]:
    """Images large enough to hold text, without native text already on top (a scan that
    was made searchable)."""
    found = []
    for image in page.images:
        x0, x1 = max(image["x0"], 0), min(image["x1"], page.width)
        top, bottom = max(image["top"], 0), min(image["bottom"], page.height)
        if (x1 - x0) * (bottom - top) < config.OCR_MIN_IMAGE_AREA * page.width * page.height:
            continue
        if x1 <= x0 or bottom <= top:
            continue
        on_top = sum(
            x0 <= (c["x0"] + c["x1"]) / 2 <= x1 and top <= (c["top"] + c["bottom"]) / 2 <= bottom
            for c in page.chars
        )
        if on_top < config.OCR_MIN_CHARS:
            found.append(image)
    return found


# --- The page image ---------------------------------------------------------

def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise ExtractionBackendError('OCR needs: pip install "docstruct-rag[ocr]"') from exc
    return cv2


def _resolution(page) -> float:
    """Pixels per point: OCR_DPI, or less for a page the size of a poster."""
    return min(config.OCR_DPI / 72, config.OCR_MAX_SIDE / max(page.width, page.height))


def render(document, page_num: int, page, *, dpi=None):
    """The page as an image whose pixels line up with pdfplumber's coordinates."""
    pdfium_page = document[page_num]
    x0, y0, x1, y1 = page.page_obj.mediabox
    pdfium_page.set_cropbox(x0, y0, x1, y1)
    scale = _resolution(page)
    if dpi is not None:
        scale = min(scale, dpi / 72)
    return pdfium_page.render(scale=scale).to_pil().convert("RGB")


def _ink(gray, scale: float):
    """White on black, whatever the paper's shade; a dark page is inverted first."""
    import numpy as np

    cv2 = _cv2()
    if np.median(gray) < 110:
        gray = 255 - gray
    window = int(18 * scale) * 2 + 1
    return cv2.adaptiveThreshold(
        cv2.GaussianBlur(gray, (3, 3), 0), 255,
        cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, window, 15,
    )


def _rotate(pixels, angle: float, fill):
    cv2 = _cv2()
    height, width = pixels.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    return cv2.warpAffine(pixels, matrix, (width, height), flags=cv2.INTER_LINEAR, borderValue=fill)


def find_skew(gray, scale: float) -> float:
    """Degrees to turn the page anticlockwise so that its lines are level.

    Rows of level text alternate between full and empty, so the angle at which the ink
    per row varies most is the right one.
    """
    import numpy as np

    cv2 = _cv2()
    shrink = min(1.0, 1000 / max(gray.shape))
    small = cv2.resize(gray, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
    ink = _ink(small, scale * shrink)

    def sharpness(angle: float) -> float:
        rows = _rotate(ink, angle, 0).sum(axis=1, dtype=np.float64)
        return float(((rows[1:] - rows[:-1]) ** 2).sum())

    limit = config.OCR_MAX_SKEW
    coarse = max(np.arange(-limit, limit + 0.1, 0.5), key=lambda a: (sharpness(a), -abs(a)))
    fine = max(coarse + np.arange(-0.4, 0.41, 0.1), key=lambda a: (sharpness(a), -abs(a)))
    if abs(fine) < 0.15 or sharpness(fine) < 1.05 * sharpness(0.0):
        return 0.0
    return round(float(fine), 1)


def _components(mask) -> List[Tuple[int, int, int, int]]:
    cv2 = _cv2()
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[1:]]


def find_rules(ink, scale: float) -> List[Tuple[int, int, int, int]]:
    """Straight horizontal and vertical lines, as boxes in pixels."""
    cv2 = _cv2()
    length, thick = int(config.OCR_MIN_RULE * scale), config.OCR_MAX_RULE_WIDTH * scale
    rules = []
    for shape in ((length, 1), (1, length)):
        # Closing first bridges the gaps that noise leaves in a printed line.
        bridge = tuple(5 if side > 1 else 1 for side in shape)
        joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, bridge))
        lines = cv2.morphologyEx(joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, shape))
        for x0, y0, x1, y1 in _components(lines):
            if (y1 - y0 if shape[0] > 1 else x1 - x0) <= thick:
                rules.append((x0, y0, x1, y1))
    return rules


def find_checkboxes(ink, scale: float) -> List[Tuple[int, int, int, int, bool]]:
    """Small printed squares, as boxes in pixels, and whether there is a mark in each."""
    import numpy as np

    cv2 = _cv2()
    low, high = config.OCR_CHECKBOX_SIZE[0] * scale, config.OCR_CHECKBOX_SIZE[1] * scale
    # The white inside of a square is a hole in the ink. A mark that touches the sides
    # cuts it up, so squares are looked for by their four sides instead.
    side = max(3, int(0.8 * low))
    across = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (side, 1)))
    down = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, side)))
    found = []
    for x0, y0, x1, y1 in _components(cv2.bitwise_or(across, down)):
        w, h = x1 - x0, y1 - y0
        if not (low <= w <= high and low <= h <= high and max(w, h) <= 1.25 * min(w, h)):
            continue
        t = max(2, round(0.18 * min(w, h)))  # where a side may lie
        box = ink[y0:y1, x0:x1] > 0
        sides = (box[:t].any(axis=0), box[-t:].any(axis=0), box[:, :t].any(axis=1), box[:, -t:].any(axis=1))
        if min(float(np.mean(s)) for s in sides) < config.OCR_CHECKBOX_SIDES:
            continue
        # The corners tell a square from a round letter, and straight sides from "B" or "8".
        corner = [box[:t, :t], box[:t, -t:], box[-t:, :t], box[-t:, -t:]]
        if not all(c.any() for c in corner) or max(_bend(box[:t]), _bend(box[-t:][::-1])) > t / 2:
            continue
        # How far the sides reach in, which at a low resolution is a good part of the box.
        views = (box, box[::-1], box.T, box.T[::-1])
        stroke = int(max(np.median(np.where(v.all(axis=0), len(v), v.argmin(axis=0))) for v in views))
        if 2 * stroke + 4 >= min(w, h):
            continue
        inside = box[stroke + 1: -stroke - 1, stroke + 1: -stroke - 1]
        filled = float(inside.mean()) if inside.size else 0.0
        if filled <= config.OCR_CHECKBOX_FULL:
            found.append((x0, y0, x1, y1, filled >= config.OCR_CHECKBOX_MARK))
    return found


def _bend(edge) -> float:
    """How far the outline of a horizontal side is from straight, in pixels."""
    import numpy as np

    first = np.where(edge.any(axis=0), edge.argmax(axis=0), edge.shape[0])
    return float(np.quantile(first, 0.9) - np.quantile(first, 0.1))


def _with_checkboxes(words: List[Word], boxes) -> List[Word]:
    """Words with a ballot box for each square, in place of what OCR made of it."""
    line = max((w.line for w in words), default=0)
    out = []
    for word in words:
        x, y = (word.x0 + word.x1) / 2, (word.top + word.bottom) / 2
        if not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] and len(word.text) <= 2 for b in boxes):
            out.append(word)
    for n, (x0, y0, x1, y1, marked) in enumerate(boxes, line + 1):
        out.append(Word("\u2611" if marked else "\u2610", x0, y0, x1, y1, 1.0, n))
    return out


def find_pictures(ink, words: Sequence[Word], rules, scale: float) -> List[Tuple[int, int, int, int]]:
    """Large areas of ink that are neither words nor ruled lines."""
    cv2 = _cv2()
    rest = ink.copy()
    pad = int(1.5 * scale)
    for word in words:
        rest[max(0, int(word.top) - pad): int(word.bottom) + pad,
             max(0, int(word.x0) - pad): int(word.x1) + pad] = 0
    for x0, y0, x1, y1 in rules:
        rest[max(0, y0 - 2): y1 + 2, max(0, x0 - 2): x1 + 2] = 0
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)))
    gap = int(7 * scale) + 1
    joined = cv2.dilate(rest, cv2.getStructuringElement(cv2.MORPH_RECT, (gap, gap)))
    smallest = config.FIGURE_MIN_AREA_RATIO * ink.size
    # A box covering the whole page is its border or the shadow of the scanner lid.
    return [
        box for box in _components(joined)
        if smallest <= (box[2] - box[0]) * (box[3] - box[1]) <= 0.9 * ink.size
        and rest[box[1]: box[3], box[0]: box[2]].mean() / 255 >= config.OCR_MIN_PICTURE_INK
    ]


# --- Words to page objects --------------------------------------------------

@dataclass
class _Line:
    words: List[Word]
    size: float  # type size
    stroke: float  # width of a stroke, relative to the type size

    @property
    def span(self) -> Tuple[float, float]:
        return self.words[0].top, self.words[0].bottom


def _body_height(text: str) -> float:
    """Height of most of a line's ink, as a share of its type size."""
    letters = [c for c in text if c.isalnum()]
    if any(ord(c) > 0x900 for c in letters):
        return 0.6
    return 0.5 if 2 * sum(c.islower() for c in letters) > len(letters) else 0.72


def _measure(words: List[Word], ink) -> _Line:
    """The fit of a line, or of its negative where white letters stand on a dark band."""
    line = _fit(words, ink)
    height = max(w.bottom for w in words) - min(w.top for w in words)
    if line.size * _body_height("".join(w.text for w in words)) >= config.OCR_SOLID_LINE * height:
        negative = _fit(words, 255 - ink)
        if height / 2 <= negative.size < line.size:
            return replace(negative, stroke=float("inf"))  # reversed type stands out like bold
    return line


def _fit(words: List[Word], ink) -> _Line:
    """Fit a line's boxes to its ink, and tell its type size and weight from it.

    The box a model draws is loose and as high as its letters happen to be. The rows
    between the baseline and the top of the small letters hold most of the ink, and their
    number does not depend on which letters there are.
    """
    import numpy as np

    cv2 = _cv2()
    words = sorted(words, key=lambda w: w.x0)
    top, bottom = max(0, int(min(w.top for w in words))), int(max(w.bottom for w in words)) + 1
    crop = ink[top:bottom, max(0, int(words[0].x0)): int(max(w.x1 for w in words)) + 1]
    if not crop.any():
        return _Line([replace(w, top=top, bottom=bottom) for w in words], bottom - top, 0.0)

    def body(ink):
        amount = ink.sum(axis=1, dtype=np.float64)
        # A loose box also holds slivers of the rows above and below, or a rule: keep the
        # tallest band.
        inked = np.pad(amount > config.OCR_BLANK_ROW * amount.max(), 1).astype(np.int8)
        starts, ends = np.flatnonzero(np.diff(inked) == 1), np.flatnonzero(np.diff(inked) == -1)
        if len(starts) > 1:
            tallest = int(np.argmax(ends - starts))
            amount[: starts[tallest]] = amount[ends[tallest]:] = 0
        rows = np.flatnonzero(amount > 0.45 * np.quantile(amount[amount > 0], 0.9)) if amount.any() else []
        return (int(rows[0]), int(rows[-1])) if len(rows) else (0, len(amount) - 1)

    first, last = body(crop)
    size = (last - first + 1) / _body_height("".join(w.text for w in words))
    # Brackets, fractions and figures spoil the estimate of a whole line; its ordinary
    # words agree with each other.
    left = max(0, int(words[0].x0))
    plain = []
    for word in words:
        part = crop[:, max(0, int(word.x0) - left): max(1, int(word.x1) - left)]
        if len(word.text) > 2 and word.text.strip(".,;:").isalpha() and part.any():
            start, end = body(part)
            plain.append(((end - start + 1) / _body_height(word.text), end))
    if len(plain) > 1:
        size = statistics.median(p[0] for p in plain)
        last = int(statistics.median(p[1] for p in plain))
    base = top + last + 1
    inside = cv2.distanceTransform(np.pad(crop[first: last + 1], 1), cv2.DIST_L2, 3)
    ridge = inside[(inside > 0) & (inside == cv2.dilate(inside, np.ones((3, 3))))]
    top, bottom = base - 0.75 * size, base + 0.2 * size
    return _Line(
        [replace(w, top=top, bottom=bottom) for w in words], size,
        float(ridge.mean() * 2 / size) if len(ridge) else 0.0,
    )


def _level(lines: List[_Line]) -> None:
    """Give lines printed side by side, such as the cells of a table row, one top."""
    rows: List[List[_Line]] = []
    for line in sorted(lines, key=lambda l: (sum(l.span), l.words[0].x0)):
        top, bottom = line.span
        for row in rows[-3:]:
            first = row[0].span
            shared = min(bottom, first[1]) - max(top, first[0])
            if shared >= 0.6 * min(bottom - top, first[1] - first[0]) and all(
                line.words[0].x0 >= other.words[-1].x1 or line.words[-1].x1 <= other.words[0].x0
                for other in row
            ):
                row.append(line)
                break
        else:
            rows.append([line])
    for row in rows:
        top = statistics.median(line.span[0] for line in row)
        for line in row:
            shift = top - line.span[0]
            line.words = [replace(w, top=w.top + shift, bottom=w.bottom + shift) for w in line.words]


def _box(page, x0, top, x1, bottom) -> dict:
    return {
        "x0": x0, "x1": x1, "top": top, "bottom": bottom, "doctop": page.initial_doctop + top,
        "y0": page.height - bottom, "y1": page.height - top,
        "width": x1 - x0, "height": bottom - top,
    }


def _to_chars(page, words: List[Word], ink, unit: float) -> List[dict]:
    """One character object per word, and a blank between the words of a line.

    Splitting a word further would mean guessing where its letters are, and would tear
    the vowel signs of Indian scripts from their consonants.
    """
    grouped: Dict[int, List[Word]] = {}
    for word in words:
        grouped.setdefault(word.line, []).append(word)
    lines = [_measure(line, ink) for line in grouped.values()]
    _level(lines)
    # By words, so that the many short cells of a table do not outvote the prose.
    usual = statistics.median([line.stroke for line in lines for _ in line.words if line.stroke < float("inf")] or [1.0])
    chars = []
    for line in lines:
        font = "OCR-Bold" if line.stroke > config.OCR_BOLD_STROKE * usual > 0 else "OCR"
        for i, word in enumerate(line.words):
            style = {"object_type": "char", "fontname": font, "size": round(line.size * unit, 1),
                     "upright": True, "confidence": word.confidence}
            box = [v * unit for v in (word.x0, word.top, word.x1, word.bottom)]
            chars.append({**style, "text": word.text, **_box(page, *box)})
            if i + 1 < len(line.words):
                gap = [word.x1 * unit, box[1], max(word.x1, line.words[i + 1].x0) * unit, box[3]]
                chars.append({**style, "text": " ", **_box(page, *gap)})
    return chars


def read_page(page, page_num: int, document) -> dict | None:
    """Add what OCR finds to a pdfplumber page. Returns what was done, or None."""
    import numpy as np

    reason = reason_to_read(page)
    if reason is None:
        return None
    backend = get_backend(config.EXTRACTION_BACKEND)
    cv2 = _cv2()
    from PIL import Image

    image = render(document, page_num, page)
    scale = _resolution(page)
    unit = 1 / scale  # points per pixel
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    whole = reason != "images"
    skew = find_skew(gray, scale) if whole else 0.0
    if skew:
        image = Image.fromarray(_rotate(np.asarray(image), skew, (255, 255, 255)))
        gray = _rotate(gray, skew, 255)

    words = [
        w for w in backend(image, tuple(config.OCR_LANGUAGES))
        if w.text.strip() and w.confidence >= (
            config.OCR_MIN_CONFIDENCE_INDIC if _INDIC_OR_ARABIC.search(w.text) else config.OCR_MIN_CONFIDENCE
        )
    ]
    ink = _ink(gray, scale)
    rules = find_rules(ink, scale)
    words = _with_checkboxes(words, find_checkboxes(ink, scale))
    if whole:
        page._form_words = [replace(w, x0=w.x0 * unit, x1=w.x1 * unit, top=w.top * unit, bottom=w.bottom * unit)
                            for w in words]
        objects = page.objects
        # The scan itself is not a figure, and drawn letters are the text just read.
        for kind in ("char", "image", "curve", "rect", "line"):
            objects[kind] = []
        objects["image"] = [
            {"object_type": "image", **_box(page, *(v * unit for v in box))}
            for box in find_pictures(ink, words, rules, scale)
        ]
    else:
        pictures = [[v * scale for v in (p["x0"], p["top"], p["x1"], p["bottom"])] for p in _pictures(page)]

        def inside(x0, top, x1, bottom) -> bool:
            x, y = (x0 + x1) / 2, (top + bottom) / 2
            return any(p[0] <= x <= p[2] and p[1] <= y <= p[3] for p in pictures)

        words = [w for w in words if inside(w.x0, w.top, w.x1, w.bottom)]
        rules = [r for r in rules if inside(*r)]
    page.objects.setdefault("char", []).extend(_to_chars(page, words, ink, unit))
    for x0, y0, x1, y1 in rules:
        if x1 - x0 >= y1 - y0:
            y0 = y1 = (y0 + y1) / 2
        else:
            x0 = x1 = (x0 + x1) / 2
        page.objects.setdefault("line", []).append(
            {"object_type": "line", **_box(page, *(v * unit for v in (x0, y0, x1, y1)))}
        )
    return {
        "reason": reason,
        "skew": skew,
        "words": len(words),
        "confidence": round(statistics.fmean(w.confidence for w in words), 4) if words else None,
    }
