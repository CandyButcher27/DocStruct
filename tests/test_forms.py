import docstruct
import pytest
from docstruct.extraction.forms import CHECKED, UNCHECKED
from tests.raw_pdf import text, write_pdf

fitz = pytest.importorskip("fitz")


def _widget(page, kind, name, rect, value):
    widget = fitz.Widget()
    widget.field_type, widget.field_name, widget.rect = kind, name, fitz.Rect(rect)
    widget.field_value = value
    page.add_widget(widget)


def test_fillable_fields_are_read_next_to_their_labels(tmp_path):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((150, 100), "Full name:")
    page.insert_text((216, 130), "I agree")
    page.insert_text((216, 160), "Send mail")
    _widget(page, fitz.PDF_WIDGET_TYPE_TEXT, "name", (210, 88, 400, 104), "Asha Rao")
    _widget(page, fitz.PDF_WIDGET_TYPE_CHECKBOX, "agree", (200, 118, 212, 130), True)
    _widget(page, fitz.PDF_WIDGET_TYPE_CHECKBOX, "mail", (200, 148, 212, 160), False)
    page.add_freetext_annot(fitz.Rect(72, 200, 300, 220), "typed on the page")
    page.add_text_annot((500, 50), "Remember to mention the budget.")
    pdf.save(str(tmp_path / "a.pdf"))
    doc = docstruct.parse(str(tmp_path / "a.pdf"))
    assert [(f["name"], f["value"], f["page"]) for f in doc.fields] == [
        ("Full name", "Asha Rao", 1), ("I agree", CHECKED, 1), ("Send mail", UNCHECKED, 1)]
    assert [f["field"] for f in doc.fields] == ["name", "agree", "mail"]
    for line in ("Full name: Asha Rao", f"{CHECKED} I agree", f"{UNCHECKED} Send mail", "typed on the page"):
        assert line in doc.text
    assert doc.text.endswith("Remember to mention the budget.")
    fields = {k: v for r in doc.records() for k, v in r["metadata"].get("fields", {}).items()}
    assert fields == {"Full name": "Asha Rao", "I agree": CHECKED, "Send mail": UNCHECKED}


def test_label_value_pairs_of_a_flat_form(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [(b"/MediaBox[0 0 612 792]", b"".join([
        text(72, 700, "Name:"), text(130, 700, "Asha Rao"), text(300, 700, "Date:"), text(350, 700, "1 May 2024"),
        text(72, 680, "City:"), text(72, 666, "Chennai"),
    ]))])
    assert [(f["name"], f["value"]) for f in docstruct.parse(path).fields] == [
        ("Name", "Asha Rao"), ("Date", "1 May 2024"), ("City", "Chennai")]


def test_each_slide_is_one_chunk(tmp_path):
    slides = [
        (b"/MediaBox[0 0 720 405]", text(40, 340, f"Slide title {n}", 28)
         + b"".join(text(60, 280 - 30 * i, f"Point {i} of slide {n} in a few words", 16) for i in range(3)))
        for n in range(3)
    ]
    doc = docstruct.parse(write_pdf(tmp_path / "a.pdf", slides))
    assert [(c.page_num, c.page_end, c.section_path.h1) for c in doc.chunks] == [
        (n, n, f"Slide title {n}") for n in range(3)]


def test_annotations_that_point_to_each_other(tmp_path):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 100), "Some text")
    note = page.add_text_annot((300, 50), "A comment.")
    other = page.add_text_annot((300, 90), "An answer.")
    pdf.xref_set_key(note.xref, "IRT", f"{other.xref} 0 R")
    pdf.xref_set_key(other.xref, "IRT", f"{note.xref} 0 R")
    pdf.save(str(tmp_path / "a.pdf"))
    assert "A comment.\n\nAn answer." in docstruct.parse(str(tmp_path / "a.pdf")).text


def test_field_on_a_turned_page(tmp_path):
    pdf = fitz.open()
    page = pdf.new_page(width=300, height=500)
    _widget(page, fitz.PDF_WIDGET_TYPE_TEXT, "name", (100, 50, 200, 70), "Asha")
    page.set_rotation(90)
    pdf.save(str(tmp_path / "a.pdf"))
    assert docstruct.parse(str(tmp_path / "a.pdf")).fields[0]["bbox"] == [430, 100, 450, 200]
