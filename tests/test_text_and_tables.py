"""Every word of a page is in the text flow or in a table, and in only one of them."""

import docstruct
import pdfplumber
import pytest
from docstruct.extraction.table_extractor import _is_sound
from docstruct.extraction.text_extractor import region_text
from tests.raw_pdf import text, write_pdf

PAGE = b"/MediaBox[0 0 612 792]"


def _rules(xs, ys):
    """A full grid of lines at the given PDF coordinates."""
    return b"".join(b"%d %d m %d %d l S\n" % (x, min(ys), x, max(ys)) for x in xs) + b"".join(
        b"%d %d m %d %d l S\n" % (min(xs), y, max(xs), y) for y in ys
    )


def _parse(tmp_path, *parts):
    return docstruct.parse(write_pdf(tmp_path / "page.pdf", [(PAGE, b"".join(parts))]))


def _count(doc, word):
    return " ".join(b.text or "" for b in doc.blocks).split().count(word)


@pytest.mark.parametrize("pages,stream,phrase", [
    (2, text(55, 770, "Customer name address and contact information")
     + text(55, 740, "Shipping instructions and destination") + text(55, 400, "Approved"), "Customer name"),
    (16, text(55, 770, "Standard shipping address") + text(55, 400, "Approved"), "Standard shipping"),
    (2, text(55, 770, "Shipping Address 12"), "Shipping Address"),
], ids=["form", "labels", "only-line"])
def test_main_text_in_margin(tmp_path, pages, stream, phrase):
    path = write_pdf(tmp_path / "labels.pdf", [(PAGE, stream)] * pages)
    assert sum(c.content.count(phrase) for c in docstruct.parse(path).chunks) == pages


def test_repeated_body_after_references(tmp_path):
    stream = text(55, 690, "References", 22) + text(55, 400, "Standard shipping address")
    path = write_pdf(tmp_path / "refs.pdf", [(PAGE, stream)] * 3)
    doc = docstruct.parse(path, config={"KEEP_REFERENCES": False})
    assert sum(c.content.count("Standard shipping address") for c in doc.chunks) == 3


@pytest.mark.parametrize("ruled", [False, True])
def test_tracked_small_type(tmp_path, ruled):
    stream = _rules([40, 190, 340, 490], range(607, 475, -12)) if ruled else b""
    stream += b"0.8 Tc\n" + b"".join(
        text(x, y, "printed sample words", 4)
        for y in range(600, 480, -12) for x in ([50, 200, 350] if ruled else [50])
    )
    path = write_pdf(tmp_path / "tracked.pdf", [(PAGE, stream)])
    with pdfplumber.open(path) as pdf:
        words = pdf.pages[0].extract_text().split()
    doc = docstruct.parse(path)
    assert any(b.label == "table" for b in doc.blocks) == ruled
    assert " ".join(c.content for c in doc.chunks).split() == words


@pytest.mark.parametrize("plain", ["ABCDEF", "ABC\nDE", "ABC\nDEF!", "ABC\nFED", "ABC DEF", "ABC\tDEF"])
def test_spacing_preserves_characters(plain):
    class Region:
        def extract_text(self, **kwargs):
            return "A B C\nD E F" if kwargs else plain

    assert region_text(Region()) == "A B C\nD E F"


def test_spaced_letters_do_not_join_caption_words(tmp_path):
    doc = _parse(tmp_path, b"BT /F1 6 Tf 55 600 Td [(Chart) -300 (labels A B C D E F) -300 (G)] TJ ET")
    assert doc.chunks[0].content == "Chart labels A B C D E F G"


def test_ruled_spans_preserve_real_blanks_and_escape_html(tmp_path):
    doc = _parse(
        tmp_path,
        _rules([72, 200, 500], [700, 670, 610]),
        b"350 610 m 350 670 l S 200 640 m 500 640 l S\n",
        text(80, 680, "Name"), text(210, 680, "A & B"),
        text(80, 650, "Long"), text(210, 650, "4"), text(360, 650, "7"),
        text(360, 620, "2"),
    )
    block, = [b for b in doc.blocks if b.label == "table"]
    assert block.table_data == [["Name", "A & B", ""], ["Long", "4", "7"], ["", "", "2"]]
    assert block.table_spans == [
        dict(row=0, column=1, rows=1, columns=2), dict(row=1, column=0, rows=2, columns=1)
    ]
    assert doc.tables_html == [
        '<table><tr><th>Name</th><th colspan="2">A &amp; B</th></tr>'
        '<tr><td rowspan="2">Long</td><td>4</td><td>7</td></tr><tr><td></td><td>2</td></tr></table>'
    ]


def test_footnotes_tight_under_a_table_are_kept(tmp_path):
    rows = [600 - 14 * i for i in range(7)]
    doc = _parse(
        tmp_path,
        _rules([72, 300, 540], [614 - 14 * i for i in range(8)]),
        *(text(76, y, f"label{i}") + text(304, y, f"value{i}") for i, y in enumerate(rows)),
        text(72, 502, "footnote1 explains the first value in the table above"),
        text(72, 489, "footnote2 explains the second value in the table above"),
    )
    assert [b.label for b in doc.blocks].count("table") == 1
    words = [f"{w}{i}" for i in range(7) for w in ("label", "value")] + ["footnote1", "footnote2"]
    assert {w: _count(doc, w) for w in words} == dict.fromkeys(words, 1)
    chunks = " ".join(c.content for c in doc.chunks)
    assert all(w in chunks for w in words)


def test_text_inside_a_ruled_table_is_not_repeated_as_a_block(tmp_path):
    prose = "capital question with an answer long enough to look like a paragraph"
    doc = _parse(
        tmp_path,
        text(72, 700, "Opening paragraph before the table."),
        _rules([72, 160, 540], [660, 560, 460]),
        *(text(76, y, f"task{y}") for y in (640, 540)),
        *(text(164, y - 13 * i, f"{prose} {y}x{i}") for y in (640, 540) for i in range(5)),
    )
    assert sorted(b.label for b in doc.blocks) == ["table", "text"]
    assert _count(doc, "640x0") == _count(doc, "540x4") == 1


def test_boxed_bands_do_not_define_columns():
    assert not _is_sound([["Tree Habitat"], ["Alder Wetland\nLarch Forest"]], "Tree Habitat Alder Wetland Larch Forest")


def test_unboxed_header_over_a_single_filled_row(tmp_path):
    parts = [_rules([70, 220, 370, 520], [675, 650]),
             text(80, 657, "Larch"), text(230, 657, "Forest"), text(380, 657, "12 m")]
    heading = text(80, 680, "Tree") + text(230, 680, "Habitat") + text(380, 680, "Height")
    doc = _parse(tmp_path, *parts, heading)
    table, = [b for b in doc.blocks if b.label == "table"]
    assert table.table_data == [["Tree", "Habitat", "Height"], ["Larch", "Forest", "12 m"]]
    doc = _parse(tmp_path, *parts, text(80, 680, "Fill out the fields below"))
    assert all(b.label != "table" for b in doc.blocks)


def test_shaded_paragraph_is_not_a_table(tmp_path):
    doc = _parse(
        tmp_path,
        _rules([72, 540], [710, 680, 650]),
        text(76, 690, "A shaded box around a paragraph has one cell per row"),
        text(76, 660, "so it says nothing about columns and stays in the text."),
    )
    assert "table" not in [b.label for b in doc.blocks]


def test_labels_outside_the_rules_stay_with_their_row(tmp_path):
    rows = [600 - 14 * i for i in range(6)]
    doc = _parse(
        tmp_path,
        _rules([200, 300, 400], [614 - 14 * i for i in range(7)]),
        *(
            text(76, y, f"Item {i} cost") + text(210, y, f"{37 * i % 11}.5") + text(310, y, f"{17 * i % 7}.2")
            for i, y in enumerate(rows)
        ),
    )
    (grid, _, _), = doc.tables
    assert grid[1] == ["Item 1 cost", "4.5", "3.2"]
    assert "Item 1 cost 4.5 3.2" in doc.chunks[0].content


def test_lines_with_overlapping_boxes_are_read_once(tmp_path):
    from docstruct.extraction.text_extractor import populate_text
    from docstruct.schema import Block, BoundingBox, ConfidenceBreakdown
    import pdfplumber

    path = write_pdf(tmp_path / "a.pdf", [(PAGE, text(72, 700, "upper line") + text(72, 691, "lower line"))])
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        boxes = [(82, 94), (91, 103)]
        blocks = [Block(BoundingBox(70, y0, 300, y1, 612, 792), "text", ConfidenceBreakdown(0, 0), 0, str(n), n)
                  for n, (y0, y1) in enumerate(boxes)]
        populate_text(page, blocks)
    assert [b.text for b in blocks] == ["upper line", "lower line"]
