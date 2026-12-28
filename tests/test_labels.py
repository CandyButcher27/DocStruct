import pdfplumber
import pytest

import docstruct
from docstruct.blocks import blocks_from_proposals
from docstruct.cache.pdf_cache import proposals_from_json, proposals_to_json
from docstruct.extraction.table_extractor import populate_tables
from docstruct.geometry import labels as labels_module
from docstruct.geometry.detector import detect_page
from tests.raw_pdf import text, write_pdf

PAGE = b"/MediaBox[0 0 595 842]"


def pairs(labels, values, y=760, step=22, offset=0):
    return b"".join(
        text(72, y - i * step, left) + text(300, y - i * step - offset, right)
        for i, (left, right) in enumerate(zip(labels, values))
    )


labels = ["Issuer:", "Currency:", "Payment method:", "Final amount:"]
values = ["Example Bank", "Euro", "By transfer", "EUR 100 per Note"]
negative = {
    "paper": pairs(["These results show a strong association"] * 24,
                   ["with previous studies on this subject."] * 24, step=14),
    "references": pairs([f"{i}. Smith et al. (2020)." for i in range(8)], ["Journal of Science."] * 8),
    "contents": pairs([f"{i}. Section ........" for i in range(8)], list("12345678")),
    "hanging": pairs([f"{i}." for i in range(8)], ["Follow the instructions."] * 8),
    "numeric": pairs(labels, ["11.2", "2.5", "44.0", "7.4"]),
    "questions": pairs([f"{i}. Do you agree?" for i in range(6)], ["Yes", "No"] * 3),
    "code": pairs(["if active:", "else:", "for x in items:", "while ready:"], ["run(x)"] * 4),
    "figures": pairs([f"Figure {i}:" for i in range(8)], ["Model output"] * 8),
    "three": pairs(labels, values) + b"".join(text(460, 760 - i * 22, "Other") for i in range(4)),
    "minutes": pairs(labels[:3], values) + b"".join(text(300, 700 - i * 14, "Further discussion") for i in range(20)),
}


def parse(tmp_path, *pages):
    return docstruct.parse(write_pdf(tmp_path / "terms.pdf", [(PAGE, page) for page in pages]))


def test_intro_touching_labels(tmp_path):
    intro = "These are the terms of this agreement and the following details are binding."
    doc = parse(tmp_path, text(72, 770, intro) + pairs(labels, values))
    table, = [b for b in doc.blocks if b.is_label_table]
    assert table.text.split() == " ".join(f"{a} {b}" for a, b in zip(labels, values)).split()
    assert sum((b.text or "").count(intro) for b in doc.blocks) == 1


@pytest.mark.parametrize("across", [False, True])
def test_numbered_columns(tmp_path, across):
    entries = [f"{i}. John Smith and Jane Jones (2020)" for i in range(1, 13)]
    content = pairs(entries[:6], entries[6:]) if across else b"".join(
        text(72 + 228 * (i // 6), 760 - 22 * (i % 6), entry) for i, entry in enumerate(entries)
    )
    doc = parse(tmp_path, content)
    assert not any(b.is_label_table for b in doc.blocks)
    assert doc.text.split() == " ".join(entries).split()



@pytest.mark.parametrize("case", negative)
def test_no_label_table(tmp_path, case):
    doc = parse(tmp_path, negative[case])
    assert not any(b.is_label_table for b in doc.blocks)


def test_wrapping_and_delayed_values(tmp_path):
    doc = parse(tmp_path,
        text(72, 760, "Total Amount of") + text(300, 758, r"EUR 5,000 \(five")
        + text(72, 746, "this Issue:") + text(300, 744, r"thousand euro\)")
        + text(72, 720, "(v) Way in which the") + text(90, 706, "rate is found:")
        + text(300, 706, "Screen rate")
        + text(72, 680, "Payment") + text(72, 666, "date:") + text(300, 652, "Tomorrow")
        + text(72, 630, "Issuer:") + text(300, 623, "Example Bank"))
    grid = [["Total Amount of this Issue:", "EUR 5,000 (five\nthousand euro)"],
            ["(v) Way in which the rate is found:", "Screen rate"],
            ["Payment date:", "Tomorrow"], ["Issuer:", "Example Bank"]]
    assert doc.tables[0][0] == grid
    assert any(" ".join(" ".join(row) for row in grid).replace("\n", " ") in " ".join(c.content.split())
               for c in doc.chunks)


def test_marks_and_empty_parent(tmp_path):
    doc = parse(tmp_path, text(72, 790, "4. Amount:")
                + text(90, 762, "(a) Series:") + text(300, 762, "EUR 5")
                + text(110, 740, "(i) Type") + text(300, 740, "Fixed")
                + text(120, 720, "iii. Rate") + text(300, 720, "Floating")
                + text(72, 690, "18. Zero Coupon Provisions") + text(300, 690, "Not Applicable")
                + text(72, 670, "23. Final Amount of") + text(300, 670, "EUR 100 per Note")
                + text(90, 656, "each Note"))
    assert doc.tables[0][0] == [["4. Amount:", ""], ["(a) Series:", "EUR 5"], ["(i) Type", "Fixed"],
                                ["iii. Rate", "Floating"], ["18. Zero Coupon Provisions", "Not Applicable"],
                                ["23. Final Amount of each Note", "EUR 100 per Note"]]


def test_single_space_and_half_line(tmp_path):
    label = "Start of the Interest Period:"
    doc = parse(tmp_path, b"".join(
        text(165, y, label) + text(300, y - offset, value)
        for y, offset, value in zip(range(760, 670, -22), [0, 2, 6, 7], values)
    ))
    assert doc.tables[0][0] == [[label, value] for value in values]


def test_no_repeated_header(tmp_path):
    doc = parse(tmp_path, pairs(labels, values), pairs(labels, values))
    assert doc.tables[0][0] == [list(row) for row in zip(labels, values)] * 2


def test_ruled_table_takes_priority(tmp_path):
    rules = b"".join(f"{x} 680 m {x} 775 l S\n".encode() for x in (60, 280, 520))
    rules += b"".join(f"60 {y} m 520 {y} l S\n".encode() for y in (680, 705, 727, 749, 775))
    doc = parse(tmp_path, rules + pairs(labels, values) + pairs(labels, values, 660))
    table, terms = sorted((b for b in doc.blocks if b.label == "table"), key=lambda b: b.bbox.y0)
    assert table.table_spans == []
    assert table.table_data == [list(row) for row in zip(labels, values)]
    assert terms.header_rows == 0
    assert terms.table_data == table.table_data


def test_cached_grid_missing_a_character_uses_raw_text(tmp_path):
    path = write_pdf(tmp_path / "terms.pdf", [(PAGE, pairs(labels, values))])
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[0]
        proposals = proposals_from_json(proposals_to_json(detect_page(page, 0)))
        block, = blocks_from_proposals(proposals)
        block.table_data[0][1] = "Example Ban"
        populate_tables(page, [block])
        assert block.text == page.extract_text()


def test_clear_gap_and_bullets(tmp_path):
    names = ["- Payment", "- Amount", "Issuer", "- Rate"]
    doc = parse(tmp_path, pairs(names, values))
    assert doc.tables[0][0] == [list(row) for row in zip(names, values)]


def test_sections_share_evidence_only_across_titles(tmp_path):
    top = pairs(labels[:2], values)
    bottom = pairs(labels[2:], values[2:], 675)
    doc = parse(tmp_path, top + text(72, 700, "OTHER PROVISIONS") + bottom)
    assert len(doc.tables) == 2
    prose = "The following terms apply to every payment described in this document."
    doc = parse(tmp_path, top + text(72, 700, prose) + bottom)
    assert not any(b.header_rows == 0 for b in doc.blocks)


@pytest.mark.parametrize("x", [72, 210])
def test_sections(tmp_path, x):
    prose = "The following terms apply to every payment described in this document."
    doc = parse(tmp_path, text(72, 810, prose) + pairs(labels, values)
                + text(x, 650, "PROVISIONS ABOUT INTEREST") + pairs(labels, values, 610)
                + text(72, 490, prose))
    assert len(doc.tables) == 2
    assert [b.text for b in doc.blocks if b.label == "header"] == ["PROVISIONS ABOUT INTEREST"]
    assert [b.text for b in doc.blocks if b.label == "text"] == [prose, prose]


def test_page_continuation(tmp_path):
    lines = ["Conditions", "(a) First item", "(b) Second item"] + [f"Further detail {i}" for i in range(15)]
    doc = parse(tmp_path, pairs(labels, values)
                + b"".join(text(300, 675 - i * 15, line) for i, line in enumerate(lines)),
                text(300, 785, "Last condition") + pairs(labels, values))
    grid, = [b.table_data for b in doc.blocks if b.label == "table"]
    assert grid[3] == [labels[-1], "\n".join([values[-1], *lines, "Last condition"])]
    assert grid[4:] == [list(row) for row in zip(labels, values)]
    assert any("Last condition\nIssuer:" in c.content for c in doc.chunks)


def test_a_label_of_unmapped_glyphs_keeps_its_value():
    def word(string, x, y):
        return {"text": string, "x0": x, "x1": x + 40, "top": y, "bottom": y + 10}

    rows = [(i, 100 + 20 * i, [word(left, 72, 100 + 20 * i)], [word(f"Value{i}", 300, 100 + 20 * i)])
            for i, left in enumerate(["(cid:1)", "Issuer:", "Currency:", "Date:", "Agent:", "Amount:"])]
    assert "Value0" in str(labels_module._table(rows, 300, 10))


def test_a_word_split_at_a_font_change_is_joined():
    def word(string, x0, x1, drawn):
        return {"text": string, "x0": x0, "x1": x1, "top": 0, "bottom": 10,
                "drawn": drawn, "drawn_to": drawn + len(string) - 1}

    line = [word("w", 10, 16, 0), word("ill", 15.96, 30, 1), word("be", 30, 45, 5), word("paid", 50, 70, 7)]
    assert labels_module._text(line) == "will be paid"
