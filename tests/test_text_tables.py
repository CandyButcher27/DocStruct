"""Tables without ruled lines, found from word boxes alone."""

import random
import time

from docstruct.geometry.columns import group_rows
from docstruct.geometry.tables import find_banded_tables, find_text_tables, text_grid, text_table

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


def test_centred_title_and_units_stop_above_value_headers():
    words = _page([
        ("",), ("",), ("",), ("Item", "East", "West", "North"),
        ("Alpha", "10", "25", "31"), ("Beta", "12", "21", "36"), ("Gamma", "11", "29", "30"),
    ], columns=(160, 280, 400))
    words += _write(200, 0, "Production") + _write(205, 13, "(tonnes)")
    words += _write(255, 26, "Forecast")
    assert _tables(words) == [(2, 6)]


def test_margin_text_does_not_turn_left_title_into_header():
    words = _page([
        ("Regional totals",), ("Item", "East", "West"),
        ("Alpha", "10", "25"), ("Beta", "12", "21"), ("Gamma", "11", "29"),
    ])
    words += _write(0, 39, "x")
    assert _tables(words) == [(1, 4)]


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


def test_centred_parent_and_units_span_only_values():
    words = _page([
        ("",), ("", "2023", "2022", "2021"), ("",),
        ("Alpha", "10", "25", "31"), ("Beta", "12", "21", "36"), ("Gamma", "11", "29", "30"),
    ])
    words += _write(380, 0, "Year") + _write(360, 26, "(in thousands)")
    table = text_table(words)
    assert table.header_rows == 3
    assert table.data[0] == ["", "Year", "", ""]
    assert table.spans == [dict(row=i, column=1, rows=1, columns=3) for i in (0, 2)]


def test_statistics_are_values_and_keep_their_units():
    words = _page([
        ("Group", "Body weight gain", "Total food intake"),
        ("C", "64.06 ± 4.18", "1108 ± 55.04"),
        ("H", "94.86 ± 3.64*", "1405 ± 33.64*"),
        ("HPF", "77.44 ± 2.26*", "1250 ± 34.50*"),
    ])
    assert _tables(words) == [(0, 3)]
    assert text_grid(words)[1] == ["C", "64.06 ± 4.18", "1108 ± 55.04"]


def test_narrow_gap_between_estimates():
    words = _page([
        ("Gene", "C/C (n = 7)", "HF/C (n = 7)"),
        ("A", "118.10 ± 9.71", "60.31 ± 6.80**"),
        ("B", "107.10 ± 5.45", "45.82 ± 4.28**"),
        ("C", "164.68 ± 15.50", "80.29 ± 8.10**"),
    ], columns=(200, 271))
    assert text_grid(words)[1] == ["A", "118.10 ± 9.71", "60.31 ± 6.80**"]


def test_stacked_header_lines_are_one_row_unless_they_span():
    body = [("Alpha", "10,500", "25.10", "31.20"), ("Beta", "12,100", "21.40", "36.90"), ("Gamma", "9,900", "7.05", "3.20")]
    words = _page([("",), ("", "Number", "Average", "Closing"), ("", "sold", "price", "price"), *body])
    table = text_table(words + _right(400, 0, "Weighted"))
    assert table.data[0] == ["", "Number sold", "Weighted Average price", "Closing price"]
    assert (table.spans, table.header_rows) == ([], 1)

    words = _page([("",), ("",), ("", "Number", "Price", "Number", "Price"), *[(*r, "1.5") for r in body]],
                  columns=(200, 270, 340, 410))
    table = text_table(words + _write(215, 0, "2003") + _write(355, 0, "2002"))
    assert table.data[:2] == [["", "2003", "", "2002", ""], ["", "Number", "Price", "Number", "Price"]]
    assert table.spans == [dict(row=0, column=c, rows=1, columns=2) for c in (1, 3)]


def test_wrapped_label_that_goes_on_in_brackets():
    words = _page([
        ("Group", "ND", "DM"), ("Fat weight/tibia length", "0.4", "1.9"), ("(g per cm)",), ("Heart weight", "1.49", "1.52"),
    ])
    assert text_grid(words)[1] == ["Fat weight/tibia length (g per cm)", "0.4", "1.9"]


def test_estimate_keeps_its_interval_across_a_narrow_gap():
    words = _page([("Alpha", "", "", "0.04"), ("Beta", "", "", "0.22"), ("Gamma", "", "", "0.03")])
    for i, interval in enumerate(("(1.08-1.53)", "(0.65-1.20)", "(0.91-1.15)")):
        words += _write(300, 13 * i, "1.29") + _write(325, 13 * i, interval)
    assert text_grid(words)[0] == ["Alpha", "1.29 (1.08-1.53)", "0.04"]


def test_dollar_sign_read_as_a_letter_and_short_leaders_are_no_column():
    words = _page([("Basic", "0.07", "0.16"), ("Diluted", "0.07", "0.16"), ("Total", "11.25", "12.40")])
    words += _write(360, 0, "S") + _write(200, 13, "..")
    assert text_grid(words) == [["Basic", "0.07", "S 0.16"], ["Diluted", "0.07", "0.16"], ["Total", "11.25", "12.40"]]


def _left(lines, columns):
    return [w for i, line in enumerate(lines) for x, t in zip(columns, line) if t for w in _write(x, 13 * i, t)]


def test_borders_drawn_one_cell_at_a_time():
    rows = group_rows(_left([("Name", "Region"), ("Pine", "West"), ("Oak", "East")], (50, 180)))
    rules = [(x, x + 100, y) for y in (-1, 11, 37) for x in (50, 150)]
    assert find_banded_tables(rows, rules, EM) == [(0, 2)]
    apart = [(a, b - 20, y) for a, b, y in rules]
    assert find_banded_tables(rows, apart, EM) == []
    marks = group_rows(_left([("X",), ("X", "X")], (50, 180)))
    assert find_banded_tables(marks, rules, EM) == []
    axes = group_rows(_left([("", "1", "2", "3"), ("2",), ("1",)], (50, 90, 150, 210)))
    assert find_banded_tables(axes, rules, EM) == []


def test_separate_bands_with_a_caption_between_them():
    lines = [("Name", "Region"), ("Pine", "West"), ("Oak", "East")]
    rows = group_rows(_left(lines + [("Second sample",)] + lines, (50, 180)))
    rules = [(x, x + 100, y) for y in (-1, 11, 37, 51, 63, 89) for x in (50, 150)]
    assert find_banded_tables(rows, rules, EM) == [(0, 2), (4, 6)]


def test_tables_of_words():
    places = [("Location", "Use", "Description"), ("Operations:",), ("Austin, Texas", "Owned", "Manufacturing facility"),
              ("Johor, Malaysia", "Leased", "Manufacturing facility and offices"), ("Lyon", "Leased", "Laboratory"),
              ("Singapore", "Owned", "Offices")]
    assert _tables(_left(places, (50, 180, 260))) == [(0, 5)]
    assert text_grid(_left(places, (50, 180, 260)))[1:3] == [["Operations:", "", ""], list(places[2])]

    exhibits = [("10.9", "Registration rights agreement, dated as of"), ("", "February 5, among the initial purchasers"),
                ("21", "List of subsidiaries of the registrant"), ("23.1", "Consent of the independent auditors"),
                ("31.1", "Certification of the chief executive"), ("32.1", "Certification of the chief officer")]
    assert _tables(_left(exhibits, (50, 100))) == [(0, 5)]
    assert len(text_grid(_left(exhibits, (50, 100)))) == 5


def test_centred_word_columns_with_wrapped_descriptions():
    words = _left([("Kind", "", "Notes"), ("Oak", "", "A slow growing tree"), ("", "", "with acorns"),
                   ("Pine", "", "Sharp pointed needles"), ("Elm", "", "Broad green leaves")], (50, 150, 220))
    for i, value in enumerate(["Origin", "UK", "", "Scandinavia", "USA"]):
        words += _write(150 - 2.5 * len(value), i * 13, value)
    assert _tables(words) == [(0, 4)]
    assert text_grid(words)[1] == ["Oak", "UK", "A slow growing tree\nwith acorns"]


def test_labels_centred_on_groups_span_the_value_rows():
    words = _write(50, 0, "Zone") + _write(150, 0, "Species")
    for top, label in [(14, "Hill"), (62, "Valley")]:
        words += _write(50, top + 13, label)
        for i, name in enumerate(["Fir", "Ash", "Maple"]):
            words += _write(150, top + 13 * i, name)
    grid = text_table(words)
    assert grid.data[:3] == [["Zone", "Species"], ["Hill", "Fir"], ["", "Ash"]]
    assert grid.spans == [dict(row=i, column=0, rows=3, columns=1) for i in (1, 4)]


def test_lists_sections_and_prose_are_no_tables_of_words():
    text = "licensee shall not be held to any of these terms"
    marked = [(f"{i}.", text) for i in range(4, 11)]
    numbered = [(str(i), text) for i in range(4, 11)]
    sections = [(f"4.{i}", text) for i in range(1, 8)]
    bullets = [("\u2022", "Short"), ("\u2022", "Also short")] * 4
    prose = [(text, text)] * 8
    for lines in (marked, numbered, sections, bullets, prose):
        assert _tables(_left(lines, (50, 330 if lines is prose else 90))) == [], lines[0]


def test_compact_codes_beside_descriptions():
    descriptions = ["Red enamel coating", "Blue ceramic veneer", "Clear glass panel", "White oak boards"]
    codes = ["AX 301", "AX 200", "PJ 101", "BY 201"]
    assert _tables(_left(list(zip(codes, descriptions)), (50, 130))) == [(0, 3)]
    numbered = [(f"{i}.", description) for i, description in enumerate(descriptions)]
    assert _tables(_left(numbered, (50, 130))) == []


def test_aligned_quantities_share_a_unit():
    labels = ["Spruce", "Birch", "Larch", "Alder"]
    values = ["max 30 m", "max 25 m", "max 40 m", "max 20 m"]
    assert _tables(_left(list(zip(labels, values)), (50, 180))) == [(0, 3)]
    assert _tables(_left(list(zip(labels, ["max 30 m"] * 4)), (50, 180))) == []


def test_lines_of_a_table_without_labels_keep_apart():
    words = _left([("Test", "Verdict"), ("", ""), ("", "NS"), ("", ""), ("", "Better")], (50, 200))
    assert text_grid(words) == [["Test", "Verdict"], ["", "NS"], ["", "Better"]]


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


def test_centred_title_left_of_the_values_stays_outside():
    title = [dict(w, x0=w["x0"] + 95, x1=w["x1"] + 95) for w in _page([("Store Update",)])]
    table = _page([("", "Opened", "Closed", "Total"), ("First quarter", "10", "0", "1,318"),
                   ("Second quarter", "7", "1", "1,325"), ("Third quarter", "18", "0", "1,343")])
    for w in table:
        w["top"] += 12
        w["bottom"] += 12
    assert [first for first, _ in _tables(title + table)] == [1]
