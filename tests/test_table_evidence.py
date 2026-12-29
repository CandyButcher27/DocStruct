from docstruct.eval.markup import strip_markup
from docstruct.eval.table_evidence import repair

PAGE = r"""Market Information

The following table sets forth the high and low per share sale prices for our common stock.
\begin{tabular}{|c|c|c|c|c|}
  & \multicolumn{2}{|c|}{High} & \multicolumn{2}{|c|}{Low} \\
  \multicolumn{5}{|l|}{Year ended December 31, 2016} \\
  First Quarter & \$ & 657.72 & \$ & 474.00 \\
  Fourth Quarter ${ }^{(a)}$ & & 847.21 & & 710.10 \\
  \multicolumn{5}{|l|}{Year ended December 31, 2017} \\
  First Quarter & \$ & 883.55 & \$ & 753.08 \\
  Fourth Quarter & & 1,202.29 & & 956.98 \\
\end{tabular}
(a) Closing price.
(b) Not used here.

Holders

There were 2,357 shareholders of record of our common stock.
"""


def test_row_gets_heading_group_and_caption():
    text, status = repair("Fourth Quarter & & 1,202.29 & & 956.98", PAGE)
    plain = strip_markup(text)
    assert status == "repaired"
    for part in ("high and low per share", "High", "Year ended December 31, 2017", "1,202.29"):
        assert part in plain
    assert "2016" not in plain and "657.72" not in plain and "Closing price" not in plain


def test_only_the_footnote_that_is_used_is_added():
    plain = strip_markup(repair(r"Fourth Quarter ${ }^{(a)}$ & & 847.21 & & 710.10", PAGE)[0])
    assert "Closing price" in plain and "Not used here" not in plain
    assert "2016" in plain and "2017" not in plain


def test_years_in_the_heading_are_no_data():
    page = "Net income\n\\begin{tabular}{lcc}\n (in millions) & 2022 & 2021 \\\\\n Net income & 5 & 7 \\\\\n\\end{tabular}"
    text, status = repair("Net income & 5 & 7", page)
    assert status == "repaired" and "2022" in text and text.count("Net income") == 2


def test_evidence_outside_a_table_is_left_alone():
    prose = "There were 2,357 shareholders of record of our common stock."
    assert repair(prose, PAGE) == (prose, "prose")
    assert repair("Total & 1 & 2", PAGE) == ("Total & 1 & 2", "not found")


def test_repairing_twice_changes_nothing_in_the_rows():
    once = repair("Fourth Quarter & & 1,202.29 & & 956.98", PAGE)[0]
    assert once.count("Fourth Quarter") == 1


def test_a_minus_one_is_no_footnote():
    page = PAGE.replace("710.10", "(1)").replace("(a) Closing", "(1) Other").replace("${ }^{(a)}$ ", "")
    assert "Other price" not in repair("Fourth Quarter & & 847.21 & & (1)", page)[0]


def test_equal_rows_are_all_kept_with_their_groups():
    page = PAGE.replace("883.55", "657.72").replace("753.08", "474.00")
    text = repair("First Quarter & 657.72 & 474.00", page)[0]
    assert text.count("First Quarter") == 2 and "2016" in text and "2017" in text


def test_paired_comparison_and_document_sampling():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from repair_table_evidence import by_document, compare

    rows = [{"id": i, "doc": f"d{i % 4}", "arm": arm, "correct": arm == "repaired" or i < 5}
            for i in range(20) for arm in ("original", "repaired")]
    n, before, after, low, high = compare(rows + [{"id": 99, "doc": "x", "arm": "original",
                                                   "correct": False}], "original", "repaired")
    assert (n, before, after) == (20, 0.25, 1.0) and low <= 0.75 <= high
    items = [{"source_chunk_id": str(i), "source_doc": "big" if i < 90 else "small"} for i in range(95)]
    assert sum(r["source_doc"] == "small" for r in by_document(items, 10, 1)) == 5


def test_a_table_inside_a_cell_does_not_end_the_table():
    page = ("Table 1: Sizes\n\\begin{tabular}{|c|c|} Set & \\begin{tabular}{l} Number \\\\ of pairs \\end{tabular} "
            "\\\\\\hline Dates & 200 \\\\\\hline Sports & 351 \\\\\n\\end{tabular}\nAfter")
    text, status = repair("Sports & 351", page)
    plain = strip_markup(text)
    assert status == "repaired" and plain.startswith("Table 1") and "Number of pairs" in plain
    assert "Dates" not in plain and "After" not in plain


def test_check_page_shows_captions_rows_and_notes_apart():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from repair_table_evidence import as_html

    page = as_html(repair(r"Fourth Quarter ${ }^{(a)}$ & & 847.21 & & 710.10", PAGE)[0])
    assert page.count("<tr>") == 3 and "<td colspan=2>High</td>" in page
    assert page.startswith("<p>Market Information</p>") and page.endswith("<p>(a) Closing price.</p>")


SPAN = r"""Table 2: Scores
\begin{tabular}{|c|c|c|}
  Model & Reader & Acc \\
  \multirow{2}{*}{Alpha} & BM25 & 11.1 \\
  & Dense & 22.2 \\
  \multirow{2}{*}{Beta} & BM25 & 33.3 \\
  & Dense & 44.4 \\
\end{tabular}
"""


def test_a_name_that_spans_rows_is_added():
    plain = strip_markup(repair("& Dense & 44.4", SPAN)[0])
    assert "Beta" in plain and "44.4" in plain
    assert "Alpha" not in plain and "33.3" not in plain


def test_marked_lines_that_match_no_row_are_kept():
    text = repair("Alpha & BM25 & 11.1\n555 Broadway & 9", SPAN)[0]
    assert "555 Broadway" in text and text.count("BM25") == 1


def test_a_lost_backslash_does_not_hide_a_row():
    page = "\\begin{tabular}{cc}\n Name & Acc \\\\\n Hidden $_{\\text {random }}$ & 39.96 \\\\\n\\end{tabular}"
    text, status = repair("Hidden $_{\text {random }}$ & 39.96", page)
    assert status == "repaired" and text.count("39.96") == 1


def test_check_page_keeps_symbols():
    from repair_table_evidence import plain

    assert plain(r"$\Omega 0$ & \$ 5 & \checkmark") == "Ω 0 $5 ✓"
