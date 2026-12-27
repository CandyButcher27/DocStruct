"""Typed exception hierarchy so callers can catch DocStruct failures without
importing pdfminer/pdfplumber internals.

Every entry point that opens a PDF routes through :func:`open_pdf`, which
translates the ragged pdfminer exception surface (``PDFSyntaxError``,
``PDFPasswordIncorrect``, bare ``Exception`` from corrupt xref tables) into
these classes.
"""

from __future__ import annotations

import contextlib
import math
from typing import BinaryIO, Iterator, Optional

import pdfplumber
from pdfminer.pdfdocument import PDFEncryptionError

from docstruct.utils.page_objects import parse_layout


class DocStructError(Exception):
    """Base class for every error DocStruct raises."""


class InvalidPDFError(DocStructError):
    """The file is missing, unreadable, corrupt, or not a PDF."""


class EncryptedPDFError(DocStructError):
    """The PDF is password-protected and no (or a wrong) password was given."""


class EmptyDocumentError(DocStructError):
    """For callers that want to reject a document with no text.

    DocStruct never raises this itself: a scan parses to a Document with
    ``diagnostics["likely_scanned"]`` set, so a batch job can route it to OCR.
    """


def open_file(path: str) -> BinaryIO:
    """Open a file for reading; a missing file or a directory is an InvalidPDFError."""
    try:
        return open(path, "rb")
    except OSError as exc:
        raise InvalidPDFError(f"{path}: could not read file ({exc.strerror})") from exc


def _is_encryption_error(exc: Optional[BaseException]) -> bool:
    # pdfplumber wraps the real cause in a generic PdfminerException.
    while exc is not None:
        if isinstance(exc, PDFEncryptionError):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _move_origin_to_top_left(page) -> None:
    """Make page coordinates run from (0, 0) at the top-left, whatever the MediaBox.

    pdfminer reports positions relative to the MediaBox corner, and pdfplumber adds the
    corner back, so a page whose box does not start at 0 has negative or shifted
    coordinates. pdfminer also takes the corner as written: a MediaBox given by its
    other diagonal ([612 792 0 0]) is legal but moves everything off the page.
    Must run before the page's content is parsed.
    """
    x0, y0, x1, y1 = page.page_obj.mediabox
    if x0 > x1 or y0 > y1:
        page.page_obj.mediabox = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    if page.bbox[0] or page.bbox[1]:
        page.bbox = page.mediabox = (0, 0, page.width, page.height)


@contextlib.contextmanager
def open_pdf(pdf_path: str, *, password: Optional[str] = None) -> Iterator["pdfplumber.PDF"]:
    """Open a PDF, translating pdfminer/pdfplumber failures into DocStruct errors."""
    with open_file(pdf_path) as stream:
        try:
            pdf = pdfplumber.open(stream, password=password or "")
            # pdf.pages is built lazily; a malformed page tree or MediaBox raises here.
            for page in pdf.pages:
                _move_origin_to_top_left(page)
        except Exception as exc:  # pdfminer raises a wide, undocumented surface
            if _is_encryption_error(exc):
                raise EncryptedPDFError(
                    f"{pdf_path}: PDF is encrypted or password is wrong"
                ) from exc
            raise InvalidPDFError(f"{pdf_path}: could not open PDF ({exc})") from exc
        if not pdf.pages:  # pdfminer recovers what it can from a truncated file
            raise InvalidPDFError(f"{pdf_path}: no pages found (truncated or corrupt)")
        try:
            yield pdf
        finally:
            pdf.close()


def load_page(page) -> None:
    """Parse a page's content now, so a corrupt one raises InvalidPDFError here rather
    than a pdfminer error from whichever pdfplumber call touches the page first."""
    try:
        matrix = parse_layout(page)
        objects = page.objects
    except Exception as exc:  # content streams fail as widely as the file itself
        raise InvalidPDFError(
            f"{page.pdf.stream.name}: could not read page {page.page_number} ({exc})"
        ) from exc
    # A number too large for a float makes a glyph's position infinite or NaN; it has no
    # place on the page, and NaN breaks every comparison after this.
    for kind in objects.values():
        kind[:] = [
            o for o in kind if math.isfinite(o["x0"] + o["x1"] + o["top"] + o["bottom"])
        ]
    missing = [c for c in objects.get("char", ()) if c["text"].startswith("(cid:")]
    if missing:
        from docstruct.extraction.cid import repair_cids

        repair_cids(page, matrix, missing)
