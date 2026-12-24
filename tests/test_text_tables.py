"""Tables without ruled lines, found from word boxes alone."""

import random
import time

from docstruct.geometry.columns import group_rows
from docstruct.geometry.tables import find_text_tables, text_grid

EM = 10.0


def _write(x, top, text, width=5.0):
    """Words of ``text`` from ``x`` on, 5 pt per character and 3 pt between words."""
    words = []
    for token in text.split():
        x1 = x + width * len(token)
        words.append({"text": token, "x0": x, "x1": x1, "top": top, "bottom": top + EM})
        x = x1 + 3
    return words


def _right(x1, top, text):
    words = _write(0, top, text)
    shift = x1 - words[-1]["x1"]
    return [{**w, "x0": w["x0"] + shift, "x1": w["x1"] + shift} for w in words]


def _page(lines, columns=(300, 400, 500), pitch=13.0):
    """Each line is a label and right-aligned values; None leaves a cell empty."""
    words = []
    for i, (label, *values) in enumerate(lines):
        if label:
            words += _write(50, i * pitch, label)
        for x1, value in zip(columns, values):
            if value:
                words += _right(x1, i * pitch, value)
    return words


def _tables(words):
    return find_text_tables(group_rows(words), EM)


INCOME = [
    ("The following table shows our results for each of the last three years.",),
    ("", "2018", "2017", "2016"),
    ("Net sales", "$ 1,234.5", "$ 987.0", "$ 55.1"),
    ("Cost of sales", "(1,000.1)", "(700.2)", "(40.0)"),
    ("Operating expenses:",),
    ("Selling and general", "12.0 %", "13.5 %", "\u2014"),
    ("Amortization of intangible assets",),
    ("and other charges", "1.0", "2.0", "3.0"),
]


def test_borderless_table_with_header_and_wrapped_label():
    words = _page(INCOME)
    assert _tables(words) == [(1, 7)]
    assert text_grid([w for w in words if w["top"] >= 13]) == [
        ["", "2018", "2017", "2016"],
        ["Net sales", "$1,234.5", "$987.0", "$55.1"],
        ["Cost of sales", "(1,000.1)", "(700.2)", "(40.0)"],
        ["Operating expenses:", "", "", ""],
        ["Selling and general", "12.0%", "13.5%", "\u2014"],
        ["Amortization of intangible assets and other charges", "1.0", "2.0", "3.0"],
    ]


def test_spanning_header_keeps_its_own_row():
    words = _write(290, 0, "Year ended December") + _page(
        [
            ("",),
            ("", "2018", "2017", "2016"),
            ("Alpha", "10", "25", "31"),
            ("Beta", "12", "21", "36"),
            ("Gamma", "11", "29", "30"),
        ],
        columns=(300, 370, 440),
    )
    assert _tables(words) == [(0, 4)]
    grid = text_grid(words)
    assert "Year ended December" in grid[0]
    assert grid[1:3] == [["", "2018", "2017", "2016"], ["Alpha", "10", "25", "31"]]


def test_centred_section_heading_does_not_cut_the_table():
    rows = [("Alpha", "10.5", "25.1", "31.0"), ("Beta", "12.1", "21.4", "36.9"), ("Gamma", "9.9", "7.0", "3.2")]
    words = _page([*rows, ("",), *rows]) + _write(250, 3 * 13.0, "Open models")
    assert _tables(words) == [(0, 6)]
    header = ("Model", "ar", "bn", "en")
    words = _page([header, ("",), *rows, ("",), *rows]) + _write(50, 13.0, "Baselines from prior work and more x")
    words += _write(50, 5 * 13.0, "Our own models and their variants xx")
    assert _tables(words) == [(0, 8)]


def test_any_token_soup_is_read_without_error():
    rng = random.Random(0)
    tokens = ["1.2.3", "0.0010.5", ".", "-", "(", ")", "$", "%", "(1)", "2018", "7", "...", "a", "\u2014", "1,2,3", "-.5."]
    for _ in range(300):
        lines = [("x", *(rng.choice(tokens) for _ in range(3))) for _ in range(rng.randint(2, 6))]
        words = _page(lines)
        _tables(words)
        text_grid(words)


def test_two_row_table_needs_two_number_columns():
    assert _tables(_page([("High", "10.5", "11.5"), ("Low", "9.5", "8.5")])) == [(0, 1)]
    assert _tables(_page([("High", "10.5"), ("Low", "9.5")])) == []


def test_layouts_that_are_not_tables():
    prose = [("In 2018 net sales grew 4.5 % to $ 1,234 and costs fell 3.2 % to $ 12",)] * 8
    references = [(f"[{i}] A. Author and B. Writer, Some title, 20{i}, pp. 11-19.",) for i in range(10, 18)]
    contents = [(f"Chapter {i} of the report .......", str(3 * i + 1)) for i in range(1, 9)]
    equations = [(f"y = a x + b {'c' * i}", f"({i})") for i in range(1, 6)]
    axis = [("Share", str(80 - 10 * i)) for i in range(7)]
    form = [("Name of the applicant", "Date of birth"), ("Street and house number", "Town or city")] * 4
    for lines in (prose, references, contents, equations, axis, form):
        assert _tables(_page(lines)) == [], lines[0]


def test_result_does_not_depend_on_word_order():
    words = _page(INCOME)
    grid = text_grid(words)
    random.Random(0).shuffle(words)
    assert text_grid(words) == grid


def test_work_stays_near_linear_on_a_dense_page():
    lines = [("row", *["7.5"] * 60) for _ in range(150)]
    words = _page(lines, columns=[100 + 25 * i for i in range(60)])
    start = time.process_time()
    assert _tables(words) == [(0, 149)]
    assert len(text_grid(words)) == 150
    assert time.process_time() - start < 10
