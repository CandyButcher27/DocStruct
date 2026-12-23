"""Typed exception hierarchy so callers can catch DocStruct failures without
importing pdfminer/pdfplumber internals.

Every entry point that opens a PDF routes through :func:`open_pdf`, which
translates the ragged pdfminer exception surface (``PDFSyntaxError``,
``PDFPasswordIncorrect``, bare ``Exception`` from corrupt xref tables) into
these classes.
"""

from __future__ import annotations

import contextlib
from typing import BinaryIO, Iterator, Optional

import pdfplumber
from pdfminer.pdfdocument import PDFEncryptionError


class DocStructError(Exception):
    """Base class for every error DocStruct raises."""


class InvalidPDFError(DocStructError):
    """The file is missing, unreadable, corrupt, or not a PDF."""


class EncryptedPDFError(DocStructError):
    """The PDF is password-protected and no (or a wrong) password was given."""


class EmptyDocumentError(DocStructError):
    """The PDF parsed but yielded no extractable content (e.g. scanned/image-only)."""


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


@contextlib.contextmanager
def open_pdf(pdf_path: str, *, password: Optional[str] = None) -> Iterator["pdfplumber.PDF"]:
    """Open a PDF, translating pdfminer/pdfplumber failures into DocStruct errors."""
    with open_file(pdf_path) as stream:
        try:
            pdf = pdfplumber.open(stream, password=password or "")
            pdf.pages  # built lazily; a malformed page tree or MediaBox raises here
        except Exception as exc:  # pdfminer raises a wide, undocumented surface
            if _is_encryption_error(exc):
                raise EncryptedPDFError(
                    f"{pdf_path}: PDF is encrypted or password is wrong"
                ) from exc
            raise InvalidPDFError(f"{pdf_path}: could not open PDF ({exc})") from exc
        try:
            yield pdf
        finally:
            pdf.close()


def load_page(page) -> None:
    """Parse a page's content now, so a corrupt one raises InvalidPDFError here rather
    than a pdfminer error from whichever pdfplumber call touches the page first."""
    try:
        page.objects
    except Exception as exc:  # content streams fail as widely as the file itself
        raise InvalidPDFError(
            f"{page.pdf.stream.name}: could not read page {page.page_number} ({exc})"
        ) from exc
