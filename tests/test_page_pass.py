"""The per-page pass must be faster than plain pdfplumber use, never different from it."""

import pytest

import docstruct

fitz = pytest.importorskip("fitz")


def _write_pdf(path, pages=3, password=None):
    doc = fitz.open()
    for n in range(pages):
        page = doc.new_page()
        page.insert_text((72, 60), f"{n + 1} Heading", fontsize=18)
        for i in range(8):
            page.insert_text((72, 100 + 14 * i), f"Body line {i} of page {n} has some words.")
        page.insert_text((30, 480), "rotated margin note", rotate=90)
        for row in range(4):
            page.draw_line((72, 300 + 20 * row), (372, 300 + 20 * row))
        for col in range(4):
            page.draw_line((72 + 100 * col, 300), (72 + 100 * col, 360))
        for row in range(3):
            for col in range(3):
                page.insert_text((76 + 100 * col, 314 + 20 * row), f"r{row}c{col}")
        page.insert_text((72, 400), "Table 1: a small grid")
        page.draw_rect(fitz.Rect(100, 500, 300, 700))
        page.draw_polyline([(320, 500), (400, 500), (400, 560), (320, 560), (320, 500)])
        page.draw_bezier((120, 520), (180, 700), (220, 500), (280, 680))
    if password:
        doc.save(str(path), encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw=password)
    else:
        doc.save(str(path))
    doc.close()
    return str(path)


def test_each_page_is_parsed_once_and_released(tmp_path, monkeypatch):
    from pdfplumber.page import Page

    parsed, held = [], []
    real = Page.parse_objects

    def counting(self):
        parsed.append(self.page_number)
        held.append(sum(hasattr(p, "_objects") for p in self.pdf.pages))
        return real(self)

    monkeypatch.setattr(Page, "parse_objects", counting)
    doc = docstruct.parse(_write_pdf(tmp_path / "a.pdf"))
    assert parsed == [1, 2, 3]
    assert held == [0, 0, 0]
    assert {b.label for b in doc.blocks} >= {"header", "text", "table", "caption", "figure"}


def test_captions_link_to_blocks_on_their_own_page(tmp_path):
    doc = docstruct.parse(_write_pdf(tmp_path / "a.pdf"))
    pages = {b.block_id: b.page_num for b in doc.blocks}
    captions = [b for b in doc.blocks if b.label == "caption"]
    assert len(captions) == 3
    assert all(pages[c.caption_target_id] == c.page_num for c in captions)


def test_cached_proposals_give_the_same_document(tmp_path):
    import os

    from docstruct.cache.block_cache import BlockCache

    pdf = _write_pdf(tmp_path / "a.pdf")
    cache = str(tmp_path / "cache")
    first = docstruct.parse(pdf, cache_dir=cache)
    # Drop the block entry so the second parse runs from cached proposals.
    os.unlink(BlockCache(cache)._path(pdf))
    second = docstruct.parse(pdf, cache_dir=cache)
    assert first.markdown == second.markdown
    assert first.to_json() == second.to_json()


def test_password_gives_the_same_document(tmp_path):
    plain = docstruct.parse(_write_pdf(tmp_path / "a.pdf"))
    locked = docstruct.parse(_write_pdf(tmp_path / "b.pdf", password="user"), password="user")
    assert locked.markdown == plain.markdown


def test_on_page_counts_every_page(tmp_path):
    seen = []
    docstruct.parse(_write_pdf(tmp_path / "a.pdf"), on_page=lambda i, n: seen.append((i, n)))
    assert seen == [(0, 3), (1, 3), (2, 3)]


def _boxes(page):
    from docstruct.schema import BoundingBox

    w, h = page.width, page.height
    yield BoundingBox(0, 0, w, h, w, h)
    for i in range(0, 12):
        yield BoundingBox(20 + 11.3 * i, 40 + 47.7 * i, 180 + 31 * i, 130 + 53.1 * i, w, h)


def test_cropped_region_equals_pdfplumber_crop(tmp_path):
    from docstruct.errors import open_pdf
    from docstruct.extraction.table_extractor import _TABLE_KINDS
    from docstruct.extraction.text_extractor import crop_objects

    with open_pdf(_write_pdf(tmp_path / "a.pdf", pages=1)) as pdf:
        page = pdf.pages[0]
        for box in _boxes(page):
            region = crop_objects(page, box, _TABLE_KINDS)
            plain = page.crop(region.bbox)
            assert region.objects == {k: v for k, v in plain.objects.items() if k in _TABLE_KINDS}
            assert region.extract_text() == plain.extract_text()
            assert region.extract_tables() == plain.extract_tables()


def test_slim_objects_equal_pdfplumber_objects(tmp_path):
    from docstruct.errors import open_pdf
    from docstruct.utils.page_objects import use_slim_objects

    path = _write_pdf(tmp_path / "a.pdf", pages=2)
    # Shifted media box and rotation: the cases where pdfplumber adjusts coordinates.
    doc = fitz.open(path)
    doc[1].set_mediabox(fitz.Rect(20, 30, 600, 820))
    doc[1].set_rotation(90)
    doc.saveIncr()
    doc.close()
    with open_pdf(path) as full, open_pdf(path) as slim:
        for a, b in zip(full.pages, slim.pages):
            use_slim_objects(b)
            assert set(a.objects) == set(b.objects) >= {"char", "line", "rect", "curve"}
            for kind, objs in b.objects.items():
                assert objs == [
                    {k: full_obj[k] for k in obj} for obj, full_obj in zip(objs, a.objects[kind], strict=True)
                ]
            assert a.extract_words(extra_attrs=["fontname", "size"]) == b.extract_words(
                extra_attrs=["fontname", "size"])
            assert a.extract_tables() == b.extract_tables()


def _type3_page(text_matrix, font_matrix, box):
    font = (b"<</Type/Font/Subtype/Type3/FirstChar 65/LastChar 66/Widths[40 40]/CharProcs<<>>"
            b"/Encoding<</Differences[65/A/B]>>/FontMatrix[%s]/FontBBox[%s]>>" % (font_matrix, box))
    return (b"/MediaBox[0 0 612 792]/Resources<</Font<</F1 %s>>>>" % font,
            b"BT /F1 1 Tf %s 72 700 Tm (ABBA) Tj ET\n" % text_matrix)


@pytest.mark.parametrize("text_matrix, font_matrix, box, upright, size", [
    (b".12 0 0 -.12", b"1 0 0 -1 0 0", b"0 -20 80 60", True, 9.6),   # dvips bitmap font
    (b"10 0 0 -10", b".012 0 0 -.012 0 0", b"0 -20 80 60", True, 10),
    (b"10 0 0 10", b".012 0 0 .012 0 0", b"0 -20 80 60", True, 10),  # an ordinary em
    (b"10 0 0 -10", b".012 0 0 .012 0 0", b"0 -20 80 60", False, 10),  # mirrored
    (b"0 .12 -.12 0", b"1 0 0 1 0 0", b"0 -20 80 60", False, None),  # sideways
])
def test_type3_direction_and_size(tmp_path, text_matrix, font_matrix, box, upright, size):
    from docstruct.errors import load_page, open_pdf
    from tests.raw_pdf import write_pdf

    path = write_pdf(tmp_path / "t3.pdf", [_type3_page(text_matrix, font_matrix, box)])
    with open_pdf(str(path)) as pdf:
        load_page(pdf.pages[0])
        chars = pdf.pages[0].chars
    assert [c["upright"] for c in chars] == [upright] * 4
    if size:
        assert [c["size"] for c in chars] == pytest.approx([size] * 4)
    if upright:
        assert chars[0]["bottom"] == pytest.approx(792 - 700 + size * (0.24 if size == 10 else 0.25))
    assert docstruct.parse(str(path)).text.strip() == ("ABBA" if upright else "")
