import unicodedata

import numpy as np
import pypdfium2 as pdfium
from pdfminer.utils import apply_matrix_rect

from docstruct import config
from docstruct.layout import _same_fonts_everywhere


def _scores(box, others):
    x0, y0, x1, y1 = box
    left, bottom, right, top = others
    width = np.minimum(right, x1) - np.maximum(left, x0)
    height = np.minimum(top, y1) - np.maximum(bottom, y0)
    overlap = width.clip(min=0) * height.clip(min=0)
    union = (right - left) * (top - bottom) + (x1 - x0) * (y1 - y0) - overlap
    return overlap / np.where(union > 0, union, np.inf)


def repair_cids(page, matrix, missing):
    boxes = {}
    try:
        with _same_fonts_everywhere(), pdfium.PdfDocument(
            page.pdf.stream.name, password=page.pdf.password
        ) as doc:
            source = doc[page.page_number - 1]
            source.set_cropbox(*page.page_obj.mediabox)
            text = source.get_textpage()
            for i in range(text.count_chars()):
                if pdfium.raw.FPDFText_IsGenerated(text, i):
                    continue
                box = apply_matrix_rect(matrix, text.get_charbox(i, loose=True))
                invalid = pdfium.raw.FPDFText_HasUnicodeMapError(text, i)
                code = 0 if invalid else pdfium.raw.FPDFText_GetUnicode(text, i)
                boxes[box] = boxes.get(box, "") + chr(code)
    except (pdfium.PdfiumError, OSError, ValueError):
        return
    if not boxes:
        return
    values = list(boxes.values())
    theirs = np.array(list(boxes)).T
    ours = np.array([(c["x0"], c["y0"], c["x1"], c["y1"]) for c in page.chars]).T
    for char in missing:
        score = _scores((char["x0"], char["y0"], char["x1"], char["y1"]), theirs)
        best = score.argmax()
        value = values[best]
        if score[best] < config.CID_MIN_IOU or _scores(theirs[:, best], ours).max() > score[best]:
            continue
        if all(c != "\ufffd" and not unicodedata.category(c).startswith("C") for c in value):
            char["text"] = value
