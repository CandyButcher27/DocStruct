import docstruct
from tests.raw_pdf import text, write_pdf

PAGE = b"/MediaBox[0 0 612 792]"


def _parse(tmp_path, *parts):
    return docstruct.parse(write_pdf(tmp_path / "a.pdf", [(PAGE, b"".join(parts))]))


def _rule(y, x0=72, x1=500):
    return f"{x0} {y} m {x1} {y} l S\n".encode()


def test_table_with_three_rules_and_only_words(tmp_path):
    rows = [("Change an element", "Press the key"), ("Copy an element", "Enter a letter"),
            ("Move an element", "Enter a position")]
    doc = _parse(
        tmp_path, _rule(700), text(76, 685, "Task") + text(300, 685, "How to do it"), _rule(680),
        *(text(76, 660 - 16 * i, a) + text(300, 660 - 16 * i, b) for i, (a, b) in enumerate(rows)),
        _rule(610), text(72, 580, "The text goes on under the table with a full line of words."),
    )
    (grid, _, _), = doc.tables
    assert grid == [["Task", "How to do it"], *map(list, rows)]


def test_prose_between_rules_is_not_a_table(tmp_path):
    line = "A line of ordinary prose with a good number of words in it, as in any text."
    doc = _parse(tmp_path, _rule(700), text(76, 685, line), _rule(680),
                 *(text(76, 660 - 14 * i, line) for i in range(4)), _rule(600))
    assert not doc.tables


def test_centred_capitals_are_a_heading_at_body_size(tmp_path):
    line = "A line of ordinary prose with a good number of words in it, as in any text."
    doc = _parse(tmp_path, *(text(72, 700 - 14 * i, line) for i in range(3)), text(172, 650, "DETAILED DESCRIPTION"),
                 *(text(72, 630 - 14 * i, line) for i in range(3)))
    assert [b.text for b in doc.blocks if b.label == "header"] == ["DETAILED DESCRIPTION"]


def test_plot_takes_its_axis_numbers(tmp_path):
    bars = b"".join(f"{150 + 60 * i} 400 30 {60 + 40 * i} re f\n".encode() for i in range(5))
    ticks = b"".join(text(155 + 60 * i, 386, str(2019 + i)) for i in range(5))
    doc = _parse(tmp_path, text(72, 700, "Sales grew in every one of the five years that are shown here."), _rule(400, 140, 430), bars, ticks,
                 text(150, 350, "Figure 1: Sales by year"))
    figure, = (b for b in doc.blocks if b.label == "figure")
    assert figure.text.split() == ["2019", "2020", "2021", "2022", "2023"]
    chunk, = (c for c in doc.chunks if c.chunk_type == "figure_caption")
    assert chunk.content.startswith("Figure 1: Sales by year\n")


def test_formulas_numbers_and_sentence_ends_are_not_headings(tmp_path):
    line = "A line of ordinary prose with a good number of words in it, as in any text."
    body = b"".join(text(72, 700 - 14 * i, line) for i in range(5))
    large = [text(72, 600 - 40 * i, t, 16) for i, t in enumerate(["f(x) = x + 1", "0.9", "of the prose", "Real heading"])]
    doc = _parse(tmp_path, body, *large)
    assert [b.text for b in doc.blocks if b.label == "header"] == ["Real heading"]


def test_pull_quote_is_not_a_section(tmp_path):
    line = "A line of ordinary prose with a good number of words in it, as in any text."
    body = [text(72, y, line) for y in (700, 686, 672, 560, 546, 532)]
    doc = _parse(tmp_path, *body, text(72, 630, '"We never thought that it would', 18), text(72, 608, 'grow so fast in one year"', 18))
    assert not doc.sections()
