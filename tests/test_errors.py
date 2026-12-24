import os
import time
import tomllib
import uuid
from pathlib import Path

import pytest

import docstruct
from docstruct.errors import (
    EncryptedPDFError,
    InvalidPDFError,
    open_pdf,
)
from tests.raw_pdf import text, write_pdf


def test_version_matches_pyproject():
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert docstruct.__version__ == declared


def test_open_zero_byte_file_raises_invalid(tmp_path):
    empty = tmp_path / "empty.pdf"
    empty.write_bytes(b"")
    with pytest.raises(InvalidPDFError):
        with open_pdf(str(empty)):
            pass


def test_open_corrupt_file_raises_invalid(tmp_path):
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"%PDF-1.4\nnot a real pdf body\n%%EOF")
    with pytest.raises(InvalidPDFError):
        with open_pdf(str(corrupt)):
            pass


def test_open_encrypted_file_raises_encrypted(tmp_path):
    fitz = pytest.importorskip("fitz")
    enc = tmp_path / "enc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "secret")
    doc.save(str(enc), encryption=fitz.PDF_ENCRYPT_AES_256,
             owner_pw="owner", user_pw="user")
    doc.close()
    with pytest.raises(EncryptedPDFError):
        with open_pdf(str(enc)):
            pass


def test_encrypted_file_opens_with_password(tmp_path):
    fitz = pytest.importorskip("fitz")
    enc = tmp_path / "enc.pdf"
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "secret")
    doc.save(str(enc), encryption=fitz.PDF_ENCRYPT_AES_256,
             owner_pw="owner", user_pw="user")
    doc.close()
    with open_pdf(str(enc), password="user") as pdf:
        assert len(pdf.pages) == 1


def _write_encrypted(path):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "secret words")
    doc.save(str(path), encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
    doc.close()


def test_cache_never_bypasses_the_password(tmp_path):
    enc, cache = tmp_path / "enc.pdf", tmp_path / "cache"
    _write_encrypted(enc)
    assert "secret words" in docstruct.parse(enc, password="user", cache_dir=str(cache)).text
    for password in (None, "wrong"):
        with pytest.raises(EncryptedPDFError):
            docstruct.parse(enc, password=password, cache_dir=str(cache))
    assert not cache.exists() or not any(cache.iterdir())


@pytest.mark.parametrize("name", ["missing.pdf", "my_password_list.pdf", "a_directory"])
@pytest.mark.parametrize("cached", [False, True])
def test_unreadable_path_is_invalid_with_and_without_cache(tmp_path, name, cached):
    (tmp_path / "a_directory").mkdir()
    cache_dir = str(tmp_path / "cache") if cached else None
    with pytest.raises(InvalidPDFError) as err:
        docstruct.parse(tmp_path / name, cache_dir=cache_dir)
    assert isinstance(err.value.__cause__, OSError)


def test_parse_bytes_error_names_the_upload():
    with pytest.raises(InvalidPDFError, match="^upload.pdf: could not open PDF"):
        docstruct.parse_bytes(b"%PDF-1.4 garbage", name="upload.pdf")


def test_parse_bytes_accepts_what_parse_accepts(tmp_path):
    fitz = pytest.importorskip("fitz")
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "hello words")
    data = b"\n\n" + doc.tobytes()
    doc.close()
    padded = tmp_path / "padded.pdf"
    padded.write_bytes(data)
    assert "hello words" in docstruct.parse(padded).text
    assert docstruct.parse_bytes(data).text == docstruct.parse(padded).text


@pytest.mark.parametrize("attrs, content", [
    (b"", text(72, 700, "no MediaBox")),
    (b"/MediaBox[0 0 612]", text(72, 700, "short MediaBox")),
    (b"/MediaBox[0 0 612 792]/Rotate/Foo", text(72, 700, "bad Rotate")),
])
def test_malformed_page_is_an_invalid_pdf(tmp_path, attrs, content):
    pdf = write_pdf(tmp_path / "bad.pdf", [(attrs, content)])
    with pytest.raises(InvalidPDFError, match="bad.pdf") as err:
        docstruct.parse(pdf)
    assert err.value.__cause__ is not None


def test_pdf_without_pages_is_invalid(tmp_path):
    with pytest.raises(InvalidPDFError, match="no pages found"):
        docstruct.parse(write_pdf(tmp_path / "none.pdf", []))


def test_corrupt_page_content_is_an_invalid_pdf(tmp_path):
    pdf = write_pdf(tmp_path / "bad.pdf", [(b"/MediaBox[0 0 612 792]", text(72, 700, "words"))])
    pdf.write_bytes(pdf.read_bytes().replace(b"<</Length", b"<</Filter/Nope/Length"))
    with pytest.raises(InvalidPDFError, match="could not read page 1") as err:
        docstruct.parse(pdf)
    assert err.value.__cause__ is not None


def test_parse_many_checks_on_error_when_called():
    with pytest.raises(ValueError):
        docstruct.parse_many([], on_error="explode")


def _leave_a_marker(i, n):
    open(os.path.join(os.environ["MARKER_DIR"], uuid.uuid4().hex), "w").close()
    time.sleep(0.2)


@pytest.mark.parametrize("stop_early", [False, True])
def test_parse_many_cancels_queued_work_when_it_stops(tmp_path, monkeypatch, stop_early):
    markers = tmp_path / "markers"
    markers.mkdir()
    monkeypatch.setenv("MARKER_DIR", str(markers))
    good = write_pdf(tmp_path / "good.pdf", [(b"/MediaBox[0 0 612 792]", text(72, 700, "words"))])
    if stop_early:
        results = docstruct.parse_many([good] * 12, workers=1, on_page=_leave_a_marker)
        next(results)
        results.close()
    else:
        paths = [tmp_path / "missing.pdf"] + [good] * 12
        with pytest.raises(InvalidPDFError):
            list(docstruct.parse_many(paths, workers=1, on_page=_leave_a_marker))
    assert len(list(markers.iterdir())) < 8


def test_glyph_with_an_impossible_position_is_ignored(tmp_path):
    stray = b"BT /F 10 Tf " + b"9" * 400 + b".0 700 Td (x) Tj ET\n"
    path = write_pdf(
        tmp_path / "stray.pdf",
        [(b"/MediaBox[0 0 612 792]", text(72, 700, "Visible body text.") + stray)],
    )
    assert [c.content for c in docstruct.parse(str(path)).chunks] == ["Visible body text."]


def test_parse_many_does_not_fork(tmp_path, monkeypatch):
    # Forking a process that has other threads can deadlock the worker.
    monkeypatch.setattr(os, "fork", lambda: pytest.fail("forked"), raising=False)
    page = (b"/MediaBox[0 0 612 792]", text(72, 700, "Some text."))
    path = str(write_pdf(tmp_path / "a.pdf", [page]))
    ((_, doc),) = docstruct.parse_many([path], workers=1)
    assert doc.chunks


@pytest.mark.parametrize("profile", [b"4 0 R", b"99 0 R"])  # a stream without /N; no such object
def test_colour_profile_without_component_count_is_ignored(tmp_path, profile):
    attrs = (b"/MediaBox[0 0 612 792]/Resources<</Font<</F1 3 0 R>>"
             b"/ColorSpace<</C0[/ICCBased " + profile + b"]>>>>")
    content = b"/C0 cs 1 0 0 scn " + text(72, 700, "Visible body text.")
    path = write_pdf(tmp_path / "icc.pdf", [(attrs, content)])
    assert [c.content for c in docstruct.parse(str(path)).chunks] == ["Visible body text."]
