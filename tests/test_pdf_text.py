import pypdfium2 as pdfium
import pytest
from pdfminer.encodingdb import EncodingDB

import docstruct
from docstruct.errors import load_page, open_pdf
from docstruct.extraction.text_extractor import reading_order
from docstruct.layout import _same_fonts_everywhere
from docstruct.ocr import reason_to_read
from tests.raw_pdf import text, write_pdf

FONT = (
    b"<</Type/Font/Subtype/Type1/BaseFont/ABCDEF+Courier"
    b"/FontDescriptor<</FontName/Courier/FontBBox[0 -200 600 800]/Ascent 800/Descent -200>>"
    b"/FirstChar 32/LastChar 222/Widths[" + b"600 " * 191 + b"]"
)
RTL = FONT + (
    b"/Encoding<</BaseEncoding/WinAnsiEncoding/Differences"
    b"[97/uni05D0/uni05D1/uni05D2/uni05D3/uni0628/uni062A/uni062C/uni062D]>>>>"
)
PAGE = b"/MediaBox[0 0 600 800]"
MAC = FONT + b"/Encoding/MacRomanEncoding>>"


def test_label_cell_order(tmp_path):
    labels = ["NAME:", "CITY:", "TOWN:", "PORT:"]
    content = b"".join(text(50, y, label) + text(250, y, value)
                       for y, label, value in zip(range(700, 600, -25), labels, ["dcba", "hgfe"] * 2))
    doc = docstruct.parse(write_pdf(tmp_path / "labels.pdf", [(PAGE, content)], RTL))
    table, = [b for b in doc.blocks if b.is_label_table]
    expected = [[label, value] for label, value in zip(labels, ["אבגד", "بتجح"] * 2)]
    assert table.table_data == expected
    for label, value in expected:
        assert f"{label} {value}" in " ".join(table.text.split())
        assert any(f"{label} {value}" in " ".join(c.content.split()) for c in doc.chunks)



def reference(path):
    with _same_fonts_everywhere(), pdfium.PdfDocument(path) as pdf:
        return pdf[0].get_textpage().get_text_bounded().splitlines()


def test_mixed_lines(tmp_path, monkeypatch):
    content = text(40, 700, "dc 123 ABC ba") + text(40, 686, "hg ABC 123 fe")
    path = write_pdf(tmp_path / "rtl.pdf", [(PAGE, content)], RTL)
    lines = reference(path)
    assert lines == ["אב ABC 123 גד", "بت 123 ABC جح"]
    monkeypatch.setattr(pdfium, "PdfDocument", lambda *a, **kw: pytest.fail("no CID"))
    doc = docstruct.parse(path)
    for actual in (
        " ".join(b.text for b in doc.blocks),
        " ".join(c.content for c in doc.chunks),
        " ".join(e["text"] for e in doc.structure()["elements"]),
    ):
        assert " ".join(lines) in " ".join(actual.split())


def test_position_order_and_brackets(tmp_path):
    content = b"".join(text(100 - i * 6, 700, c, 10) for i, c in enumerate("abcd"))
    path = write_pdf(tmp_path / "logical.pdf", [(PAGE, content)], RTL)
    assert docstruct.parse(path).text.strip() == "אבגד"
    assert reading_order("דג (ABC) ١٢٣ בא") == "אב ١٢٣ (ABC) גד"
    assert reading_order("ABC דג בא XYZ") == "ABC אב גד XYZ"
    assert reading_order("ﺕﺏ") == "ﺏﺕ"


def test_hebrew_cells(tmp_path):
    content = b"".join(b"%d %d 100 30 re S\n" % (x, y) + text(x + 5, y + 10, word)
                       for y in (700, 670, 640) for x, word in [(40, "ba"), (140, "dc")])
    path = write_pdf(tmp_path / "cells.pdf", [(PAGE, content)], RTL)
    doc = docstruct.parse(path)
    assert doc.blocks[0].table_data == [["אב", "גד"]] * 3
    assert "אב" in doc.chunks[0].content


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_builtin_encoding(tmp_path, angle):
    attrs = b"/MediaBox[100 200 700 1000]/CropBox[110 210 650 950]/Rotate %d" % angle
    content = b"BT /F1 12 Tf 130 700 Td <ADB0B2> Tj ET"
    path = write_pdf(tmp_path / "cid.pdf", [(attrs, content)], MAC)
    with open_pdf(str(path)) as pdf:
        assert all(c["text"].startswith("(cid:") for c in pdf.pages[0].chars)
    with open_pdf(str(path)) as pdf:
        page = pdf.pages[0]
        load_page(page)
        assert "".join(c["text"] for c in page.chars) == reference(path)[0] == "≠∞≤"


def test_ligature_shares_one_box(tmp_path, monkeypatch):
    monkeypatch.delitem(EncodingDB.mac2unicode, 222)
    content = b"BT /F1 12 Tf 130 700 Td <DE4142> Tj ET"
    path = write_pdf(tmp_path / "ligature.pdf", [(PAGE, content)], MAC)
    with open_pdf(str(path)) as pdf:
        page = pdf.pages[0]
        load_page(page)
        assert [c["text"] for c in page.chars] == ["fi", "A", "B"]


@pytest.mark.parametrize("code", [0xE000, 0xFFFD, 1])
def test_unresolved_still_garbled(tmp_path, monkeypatch, code):
    content = b"BT /F1 12 Tf 130 700 Td <" + b"AD" * 25 + b"> Tj ET"
    path = write_pdf(tmp_path / "bad.pdf", [(PAGE, content)], MAC)
    monkeypatch.setattr(pdfium.raw, "FPDFText_GetUnicode", lambda *args: code)
    with open_pdf(str(path)) as pdf:
        page = pdf.pages[0]
        load_page(page)
        assert reason_to_read(page) == "garbled"


def test_invalid_mapping_over_a_letter(tmp_path):
    content = text(130, 700, "A") + b"BT /F1 12 Tf 131 700 Td <D5> Tj ET"
    path = write_pdf(tmp_path / "accent.pdf", [(PAGE, content)], FONT + b">>")
    with open_pdf(str(path)) as pdf:
        page = pdf.pages[0]
        load_page(page)
        assert [c["text"] for c in page.chars] == ["A", "(cid:213)"]
