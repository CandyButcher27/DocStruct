"""PDF parsers behind one interface, for scripts/compare.py.

A system is ``run(path, languages) -> {"elements": [...], "chunks": [...] | None}``. Elements
are in the reading order the tool gives, each {"kind", "text"} with "html" for tables; the
kind is heading, caption, table, furniture or text. Labels are mapped by the tables below and
nothing is guessed: a tool that gives no captions has none. ``chunks`` come from the tool's own
chunker, or are None when it has none. Settings are the documented defaults with OCR on.
"""

from __future__ import annotations

import functools
import html
import re
from pathlib import Path

TESSERACT = {
    "en": "eng", "hi": "hin", "ta": "tam", "te": "tel", "mr": "mar", "ne": "nep", "sa": "san", "bn": "ben",
    "as": "asm", "gu": "guj", "pa": "pan", "or": "ori", "kn": "kan", "ml": "mal", "ur": "urd",
}


class Unsupported(Exception):
    """The tool has no model for the language."""


def element(kind, text, markup=None):
    return {"kind": kind, "text": text or "", **({"html": markup} if markup else {})}


def grid_html(rows, spans=None, header_rows=None) -> str:
    from docstruct.document import table_to_html

    return table_to_html(rows, spans, header_rows)


def plain(markup: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", " ", markup or ""))


# --- DocStruct ----------------------------------------------------------------

def _docstruct(backend, path, languages):
    import docstruct
    from docstruct.ocr import ExtractionBackendError

    try:
        doc = docstruct.parse(path, extraction_backend=backend, languages=list(languages))
    except ExtractionBackendError as exc:
        if "no model for" in str(exc):
            raise Unsupported(str(exc)) from exc
        raise
    kinds = {"header": "heading", "caption": "caption", "table": "table", "furniture": "furniture"}
    elements = [
        element(kinds.get(b.label, "text"), b.text,
                grid_html(b.table_data, b.table_spans, b.header_rows) if b.table_data else None)
        for b in sorted(doc.blocks, key=lambda b: b.reading_order)
    ]
    return {"elements": elements, "chunks": [c["text"] for c in doc.records()]}


# --- Docling ------------------------------------------------------------------

_DOCLING = {"title": "heading", "section_header": "heading", "caption": "caption", "page_header": "furniture",
            "page_footer": "furniture"}


@functools.lru_cache(1)
def _docling_converter(engine, languages):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions, TesseractCliOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    if engine == "tesseract":
        options.ocr_options = TesseractCliOcrOptions(lang=[TESSERACT[c] for c in languages])
    elif engine == "easyocr":
        options.ocr_options = EasyOcrOptions(lang=list(languages))
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})


@functools.lru_cache(1)
def _docling_chunker():
    from docling.chunking import HybridChunker

    return HybridChunker()


def _docling(engine, path, languages):
    from docling_core.types.doc import ContentLayer, TableItem

    doc = _docling_converter(engine, tuple(languages)).convert(path).document
    elements = []
    for item, _ in doc.iterate_items(
        included_content_layers={ContentLayer.BODY, ContentLayer.FURNITURE}, traverse_pictures=True
    ):
        if isinstance(item, TableItem):
            markup = item.export_to_html(doc=doc, add_caption=False)
            elements.append(element("table", plain(markup), markup))
        elif getattr(item, "text", None):
            elements.append(element(_DOCLING.get(str(item.label.value), "text"), item.text))
    chunker = _docling_chunker()
    return {"elements": elements, "chunks": [chunker.contextualize(c) for c in chunker.chunk(doc)]}


# --- unstructured -------------------------------------------------------------

_UNSTRUCTURED = {"Title": "heading", "FigureCaption": "caption", "Table": "table", "Header": "furniture",
                 "Footer": "furniture", "PageNumber": "furniture"}


def unstructured(path, languages):
    from unstructured.chunking.title import chunk_by_title
    from unstructured.partition.pdf import partition_pdf

    found = partition_pdf(
        filename=path, strategy="hi_res", infer_table_structure=True, languages=[TESSERACT[c] for c in languages]
    )
    return {
        "elements": [
            element(_UNSTRUCTURED.get(e.category, "text"), e.text, getattr(e.metadata, "text_as_html", None))
            for e in found
        ],
        "chunks": [c.text for c in chunk_by_title(found)],
    }


# --- PaddleOCR PP-StructureV3 ---------------------------------------------------

_PADDLE = {"doc_title": "heading", "paragraph_title": "heading", "figure_title": "caption", "table_title": "caption",
           "chart_title": "caption", "figure_table_chart_title": "caption", "table": "table", "header": "furniture",
           "footer": "furniture", "number": "furniture", "header_image": "furniture", "footer_image": "furniture"}
_READERS = {"ta": "ta", "te": "te", "ur": "arabic"}
PADDLE_LANGUAGES = {"en", "hi", "mr", "ne", "sa", "ta", "te", "ur"}


@functools.lru_cache(1)
def _ppstructure(language):
    from paddleocr import PPStructureV3

    # Paddle 3.3 raises NotImplementedError with oneDNN on.
    # Its defaults for Indian languages are an older reader and a page flattening that garbles
    # short pictures. This is the better setting, to its advantage.
    better = {} if language == "en" else {
        "text_recognition_model_name": _READERS.get(language, "devanagari") + "_PP-OCRv5_mobile_rec",
        "text_detection_model_name": "PP-OCRv5_server_det", "use_doc_unwarping": False, "use_doc_orientation_classify": False}
    return PPStructureV3(lang=language, device="cpu", enable_mkldnn=False, **better)


def _paddle_pages(path, most=2400):
    """The PDF, or its pages as smaller pictures when the tool would run out of memory.

    It renders at twice the page size, and 3600x4600 pixels took more than 31 GB."""
    import numpy as np
    import pypdfium2

    with pypdfium2.PdfDocument(path) as pdf:
        if all(2 * max(page.get_size()) <= most for page in pdf):
            return path
        return [
            np.asarray(page.render(scale=min(2, most / max(page.get_size()))).to_pil().convert("RGB"))[:, :, ::-1]
            for page in pdf
        ]


def ppstructure(path, languages):
    if languages[0] not in PADDLE_LANGUAGES:
        raise Unsupported(languages[0])
    elements = []
    for page in _ppstructure(languages[0]).predict(_paddle_pages(path)):
        for block in page.json["res"]["parsing_res_list"]:
            kind, text = _PADDLE.get(block["block_label"], "text"), block["block_content"] or ""
            # A figure may come back as an image tag.
            markup = text if kind == "table" and "<t" in text else None
            elements.append(element(kind, plain(text) if "<" in text else text, markup))
    return {"elements": elements, "chunks": None}


# --- pymupdf4llm ----------------------------------------------------------------

_PYMUPDF = {"title": "heading", "section-header": "heading", "caption": "caption", "table": "table",
            "page-header": "furniture", "page-footer": "furniture"}


def pymupdf4llm(path, languages):
    import json

    import pymupdf4llm as tool

    options = {}
    if tuple(languages) != ("en",):
        from pymupdf4llm.ocr import tesseract_api

        options = {"ocr_language": "+".join(TESSERACT[c] for c in languages), "ocr_function": tesseract_api.exec_ocr}
    elements = []
    for page in json.loads(tool.to_json(path, **options))["pages"]:
        for box in page["boxes"]:
            kind = _PYMUPDF.get(box["boxclass"], "text")
            if table := box.get("table"):
                rows = table.get("extract") or []
                elements.append(element("table", " ".join(str(c or "") for r in rows for c in r), grid_html(rows)))
            else:
                lines = [" ".join(s["text"] for s in line["spans"]) for line in box.get("textlines") or []]
                elements.append(element(kind, "\n".join(lines)))
    return {"elements": elements, "chunks": [c.text for c in tool.to_chunks(path, **options).chunks]}


# --- MinerU ---------------------------------------------------------------------

_MINERU = {"header": "furniture", "footer": "furniture", "page_number": "furniture", "aside_text": "furniture",
           "discarded": "furniture"}


def mineru(path, languages):
    """The pipeline backend. Its other ones ask a vision language model."""
    import json

    from mineru.cli.common import do_parse

    if languages[0] != "en":
        raise Unsupported(languages[0])
    folder = Path(path).with_suffix("")
    do_parse(str(folder), ["page"], [Path(path).read_bytes()], ["en"], backend="pipeline",
             f_draw_layout_bbox=False, f_draw_span_bbox=False, f_dump_middle_json=False,
             f_dump_model_output=False, f_dump_orig_pdf=False)
    elements = []
    for b in json.loads(next(folder.rglob("*_content_list.json")).read_text(encoding="utf-8")):
        kind = b["type"]
        for part in b.get(f"{kind}_caption") or []:
            elements.append(element("caption", part))
        if kind == "table":
            elements.append(element("table", plain(b.get("table_body") or ""), b.get("table_body")))
        elif kind == "list":
            elements.append(element("text", "\n".join(b.get("list_items") or [])))
        elif text := b.get("text"):
            elements.append(element("heading" if b.get("text_level") else _MINERU.get(kind, "text"), text))
        for part in b.get(f"{kind}_footnote") or []:
            elements.append(element("text", part))
    return {"elements": elements, "chunks": None}


# --- Marker ---------------------------------------------------------------------

_MARKER = {"SectionHeader": "heading", "Caption": "caption", "Table": "table", "TableOfContents": "table",
           "PageHeader": "furniture", "PageFooter": "furniture"}


@functools.lru_cache(1)
def _marker():
    from marker.config.parser import ConfigParser
    from marker.converters.pdf import PdfConverter
    from marker.models import create_model_dict

    settings = ConfigParser({"output_format": "json", "use_llm": False, "disable_image_extraction": True})
    return PdfConverter(config=settings.generate_config_dict(), artifact_dict=create_model_dict(),
                        processor_list=settings.get_processors(), renderer=settings.get_renderer())


def marker(path, languages):
    elements = []

    def walk(block):
        # A group, such as a figure with its caption, only points to its members.
        if block.children and not block.block_type.startswith("Table"):
            for child in block.children:
                walk(child)
        elif block.html:
            kind = _MARKER.get(block.block_type, "text")
            elements.append(element(kind, plain(block.html), block.html if "<table" in block.html else None))

    for page in _marker()(path).children:
        walk(page)
    return {"elements": elements, "chunks": None}


# --- Floors: the text alone -------------------------------------------------------

def _bare(backend, path, languages):
    """What the OCR engine reads, line by line, or the text of a digital page as it is stored."""
    import pypdfium2
    from docstruct.ocr import ExtractionBackendError, get_backend

    lines = []
    with pypdfium2.PdfDocument(path) as pdf:
        for page in pdf:
            text = page.get_textpage().get_text_range()
            if len(text.strip()) >= 20:
                lines.append(text)
                continue
            try:
                found = get_backend(backend)(page.render(scale=200 / 72).to_pil().convert("RGB"), tuple(languages))
            except ExtractionBackendError as exc:
                raise Unsupported(str(exc)) from exc
            by_line = {}
            for word in found:
                by_line.setdefault(word.line, []).append(word)
            lines += [" ".join(w.text for w in sorted(row, key=lambda w: w.x0)) for row in by_line.values()]
    return {"elements": [element("text", "\n".join(lines))], "chunks": None}


def easyocr(path, languages):
    import numpy as np
    import pypdfium2

    reader = _easyocr(tuple(languages))
    with pypdfium2.PdfDocument(path) as pdf:
        text = "\n".join(
            line for page in pdf
            for line in reader.readtext(np.asarray(page.render(scale=200 / 72).to_pil().convert("RGB")), detail=0)
        )
    return {"elements": [element("text", text)], "chunks": None}


@functools.lru_cache(1)
def _easyocr(languages):
    import easyocr as tool

    try:
        return tool.Reader(list(languages), gpu=False)
    except ValueError as exc:
        raise Unsupported(str(exc)) from exc


SYSTEMS = {
    "docstruct_paddle": functools.partial(_docstruct, "paddleocr"),
    "docstruct_tesseract": functools.partial(_docstruct, "tesseract"),
    "docling": functools.partial(_docling, "default"),
    "docling_tesseract": functools.partial(_docling, "tesseract"),
    "unstructured": unstructured,
    "ppstructure": ppstructure,
    "pymupdf4llm": pymupdf4llm,
    "bare_paddle": functools.partial(_bare, "paddleocr"),
    "bare_tesseract": functools.partial(_bare, "tesseract"),
    "easyocr": easyocr,
    "mineru": mineru,
    "marker": marker,
}
