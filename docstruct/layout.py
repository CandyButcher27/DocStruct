import re
from collections import defaultdict
from contextlib import contextmanager
from functools import lru_cache
from statistics import median_low

from docstruct import config
from docstruct.blocks import blocks_from_proposals
from docstruct.extraction.table_extractor import populate_tables
from docstruct.extraction.text_extractor import (
    _clean_text, _crop, _own_chars, _text_kwargs, median_font_size, populate_text,
)
from docstruct.ocr import ExtractionBackendError, render
from docstruct.schema import BoundingBox, Proposal
from docstruct.utils.geometry import bbox_intersection_area, turn_back

_KINDS = {
    "header": "title section_header doc_title paragraph_title",
    "caption": "caption figure_title",
    "table": "table document_index",
    "figure": "picture image chart",
    "furniture": "page_header page_footer header footer number",
    "keep": "form key_value_region checkbox_selected checkbox_unselected",
}
_KIND = {name: kind for kind, names in _KINDS.items() for name in names.split()}


def _regions(boxes, page, skew):
    w, h = page.width, page.height
    sheet = BoundingBox(0, 0, w, h, w, h)
    kept = []
    ranked = sorted(boxes, key=lambda b: (_KIND.get(b[0]) != "keep", -b[1]))
    for label, score, x, y, right, bottom in ranked:
        if score < config.LAYOUT_MIN_SCORE:
            continue
        a, b, c, d = turn_back((x * w, y * h, right * w, bottom * h), -skew, sheet)
        box = BoundingBox(max(0, a), max(0, b), min(w, c), min(h, d), w, h)
        kind = _KIND.get(label.lower().replace("-", "_"), "text")
        if box.area and not any(
            bbox_intersection_area(box, other) > config.LAYOUT_DUPLICATE * max(box.area, other.area)
            for _, other, _ in kept
        ):
            kept.append((kind, box, score))
    priority = {"header": 0, "furniture": 0, "caption": 0, "keep": 1, "table": 2}
    return sorted(kept, key=lambda r: (priority.get(r[0], 3), r[1].area))


def _words(page, blocks, regions):
    for i, chars in enumerate(_own_chars(page, blocks)):
        block = blocks[i]
        if block.label == "table":
            if not any(k == "header" and bbox_intersection_area(b, block.bbox) for k, b, _ in regions):
                continue
            chars = None
        region = _crop(page, block.bbox, chars)
        if region is None:
            continue
        # Keep the same word boundaries as extract_text, even when model boxes overlap.
        mapping = region.get_textmap(**_text_kwargs())
        if block.label == "table":
            if mapping.as_string.strip() != block.text:
                continue
            block.label = "text"
            block.table_data = block.table_spans = block.header_rows = None
        for match in re.finditer(r"\S+", mapping.as_string):
            glyphs = [c for _, c in mapping.tuples[match.start():match.end()] if c]
            x = (min(c["x0"] for c in glyphs) + max(c["x1"] for c in glyphs)) / 2
            y = (min(c["top"] for c in glyphs) + max(c["bottom"] for c in glyphs)) / 2
            yield i, x, y, match.group(), mapping.as_string[match.end():match.end() + 1]


def has_amounts(page):
    tokens = page.extract_words()
    amounts = sum(bool(re.fullmatch(r"\D*\d+[.,]\d{2,3}", w["text"])) for w in tokens)
    return amounts >= max(config.LAYOUT_MIN_AMOUNTS, config.LAYOUT_AMOUNT_SHARE * len(tokens))


@lru_cache(maxsize=1)
def _no_fonts():
    import pypdfium2.raw as pdfium

    # "No font found" makes it use the fonts it brings along.
    answers = {"EnumFonts": None, "MapFont": None, "GetFont": None, "GetFontData": 0, "GetFaceName": 0,
               "GetFontCharset": 0, "DeleteFont": None}
    types = dict(pdfium.FPDF_SYSFONTINFO._fields_)
    none = pdfium.FPDF_SYSFONTINFO(version=1)
    for name, answer in answers.items():
        setattr(none, name, types[name](lambda *_, answer=answer: answer))
    return none


@contextmanager
def _same_fonts_everywhere():
    """A font missing from the PDF would come from the system, and the model would see another page on each machine."""
    import pypdfium2.raw as pdfium

    pdfium.FPDF_SetSystemFontInfo(_no_fonts())
    try:
        yield
    finally:
        # A new one each time: pdfium releases a source when another takes its place.
        pdfium.FPDF_SetSystemFontInfo(pdfium.FPDF_GetDefaultSystemFontInfo())


def predict(images, pending, read_pages, skipped):
    backend = config.LAYOUT_BACKEND
    if backend != "heron" and not callable(backend):
        raise ExtractionBackendError(f"unknown layout backend: {backend}")
    inputs = {}
    for n, page, *_ in pending:
        if has_amounts(page):
            skipped["amounts"] += 1
            continue
        dpi = config.LAYOUT_DPI if backend == "heron" and n not in read_pages else None
        with _same_fonts_everywhere():
            inputs[n] = render(images, n, page, dpi=dpi)
    if len(inputs) > 1:
        results = _heron_batch(inputs.values())
    else:
        model = heron if backend == "heron" else backend
        results = [model(image, n) for n, image in inputs.items()]
    return dict(zip(inputs, results))


def apply_layout(page, page_num, proposals, skew, boxes):
    regions = _regions(boxes, page, skew)
    blocks = blocks_from_proposals(proposals)
    populate_tables(page, blocks)
    photo = any(k == "figure" and b.area >= config.LAYOUT_PHOTO_SHARE * page.width * page.height
                for k, b, _ in regions)
    if not regions or photo:
        populate_text(page, blocks)
        return blocks

    if any(b[0] == "form" and b[1] >= config.LAYOUT_MIN_SCORE for b in boxes):
        regions = [(k, b, s) for k, b, s in regions if k != "furniture" or b.height > b.width]
    result = []
    for proposal, text in _proposals(page, page_num, blocks, regions):
        block, = blocks_from_proposals([proposal])
        if block.label == "header":
            block.font_size = median_font_size(page, block.bbox)
        if block.label == "table":
            populate_tables(page, [block])
        block.text = text
        result.append(block)
    result.extend(b for b in blocks if b.label == "table")
    return sorted(result, key=lambda b: (b.reading_order, b.bbox.y0, b.bbox.x0))


def _proposals(page, page_num, blocks, regions):
    has_heading = any(k == "header" for k, _, _ in regions)
    groups = defaultdict(list)
    protected = set()
    for i, x, y, word, space in _words(page, blocks, regions):
        owner = next((j for j, (_, b, _) in enumerate(regions)
                      if b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1), None)
        if owner is None or regions[owner][0] == "keep":
            if owner is not None:
                protected.add(i)
            owner = len(regions) + i
        groups[owner].append((i, word, space))

    for j, (kind, _, _) in enumerate(regions):
        if kind == "figure":
            groups.setdefault(j, [])
    for j, parts in groups.items():
        if j >= len(regions):
            i = j - len(regions)
            block = blocks[i]
            kind, box, score = block.label, block.bbox, block.confidence.geometry_score
            if kind == "header" and (i in protected or has_heading):
                kind = "text"
        else:
            kind, box, score = regions[j]
        parts.sort(key=lambda p: blocks[p[0]].reading_order)
        order = -1 if kind == "figure" else median_low([blocks[i].reading_order for i, _, _ in parts])
        text = "".join(word + (space or "\n") for _, word, space in parts).strip()
        yield Proposal(kind, score, box, page_num, f"layout_{page_num}_{j}", order), _clean_text(text)


_LABELS = (
    "caption footnote formula list_item page_footer page_header picture section_header "
    "table text title document_index code checkbox_selected checkbox_unselected form key_value_region"
).split()
_REVISION = "40bde044036bb181c130ddf6c51792187268748f"
_SHA256 = "59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a"


def _verify(path):
    import hashlib

    with path.open("rb") as file:
        if path.stat().st_size != 171220471 or hashlib.file_digest(file, "sha256").hexdigest() != _SHA256:
            raise ExtractionBackendError(f"invalid Heron model size or SHA-256: {path}")


@lru_cache(maxsize=1)
def _load(folder):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ExtractionBackendError('heron needs: pip install "docstruct-rag[layout]"') from exc

    from pathlib import Path

    root = Path(folder) if folder else Path.home() / ".cache" / "docstruct" / "heron" / _REVISION
    path = root / "model.onnx"
    if folder or path.exists():
        _verify(path)
    else:
        import tempfile
        from urllib.request import urlretrieve

        root.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/docling-project/docling-layout-heron-onnx/resolve/{_REVISION}/model.onnx"
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            download = Path(tmp) / "model.onnx"
            urlretrieve(url, download)
            _verify(download)
            download.replace(path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def heron(image, page_number):
    return _heron_batch([image])[0]


def _heron_batch(images):
    import os

    import numpy as np
    from PIL import Image

    session = _load(os.getenv("DOCSTRUCT_MODELS"))
    pixels = [np.asarray(image.resize((640, 640), Image.Resampling.BILINEAR)) for image in images]
    labels, boxes, scores = session.run(["labels", "boxes", "scores"], {
        "images": np.stack(pixels).transpose(0, 3, 1, 2),
        "orig_target_sizes": np.full((len(pixels), 2), 640, dtype=np.int64),
    })
    return [
        [(_LABELS[label], float(score), *(box / 640).tolist())
         for label, box, score in zip(ls, bs, ss) if score >= config.LAYOUT_MIN_SCORE]
        for ls, bs, ss in zip(labels, boxes, scores)
    ]
