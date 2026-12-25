"""Every word of a page is in the text flow or in a table, and in only one of them."""

import docstruct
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
