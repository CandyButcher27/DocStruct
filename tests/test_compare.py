import sys
from pathlib import Path

import pytest

pytest.importorskip("rapidfuzz")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import compare  # noqa: E402
import compare_metrics as m  # noqa: E402


def _out(*elements, chunks=None):
    return {"elements": [dict(zip(("kind", "text", "html"), e)) for e in elements], "chunks": chunks}


def test_grid_repeats_merged_cells():
    table, = m.tables('<table><tr><td rowspan="2">a</td><td colspan="2">b</td></tr><tr><td>c</td><td>d</td></tr></table>')
    assert m.grid(table) == [["a", "b", "b"], ["a", "c", "d"]]


def test_teds_counts_lost_cells_and_spans():
    pytest.importorskip("apted")
    gold, = m.tables("<table><tr><td>a</td><td>b</td></tr></table>")
    assert m.teds(gold, gold) == 1
    lost, = m.tables("<table><tr><td>a</td></tr></table>")
    assert m.teds(gold, lost) == pytest.approx(1 - 1 / 4)
    span, = m.tables('<table><tr><td colspan="2">a</td><td>b</td></tr></table>')
    assert m.teds(gold, span) == pytest.approx(1 - 1 / 4)


def test_ordered_pairs_punishes_rows_read_across_columns_and_missing_text():
    a, b, c = "alpha beta gamma delta", "epsilon zeta eta theta", "iota kappa lambda mu nu"
    blocks = [{"text": t, "order": i} for i, t in enumerate((a, b, c))]
    assert m.ordered_pairs(blocks, m.squash(a + b + c)) == 1
    assert m.ordered_pairs(blocks, m.squash(a + c + b)) == pytest.approx(2 / 3)
    assert m.ordered_pairs(blocks, m.squash(a + b)) == pytest.approx(1 / 3)


def test_furniture_is_measured_as_a_leak_only():
    item = {"blocks": [{"kind": "text", "text": "body words here", "order": 1, "html": ""},
                       {"kind": "furniture", "text": "running header", "order": None, "html": ""}]}
    kept = m.blocks(item, _out(("text", "running header body words here")))
    dropped = m.blocks(item, _out(("furniture", "running header"), ("text", "body words here")))
    assert kept["word_f1"] == dropped["word_f1"] == 1
    assert (kept["no_leak"], dropped["no_leak"]) == (0, 1)


def test_answer_must_follow_its_question():
    item = {"form": [{"id": 0, "label": "question", "text": "Date:", "linking": [[0, 1]]},
                     {"id": 1, "label": "answer", "text": "12 May 1994", "linking": [[0, 1]]}]}
    assert m.forms(item, _out(("text", "Date: 12 May 1994")))["answer_after_question"] == 1
    assert m.forms(item, _out(("text", "12 May 1994 and much other text here Date:")))["answer_after_question"] == 0


def test_table_cell_tests():
    html = "<table><tr><td></td><td>2023</td></tr><tr><td>Sales</td><td>14</td></tr></table>"
    test = {"cell": "14", "max_diffs": 0, "top_heading": "2023", "left_heading": "Sales", "left": "Sales"}
    wrong = {**test, "top_heading": "2024"}
    item = {"tests": [test, wrong]}
    assert m.tables_real(item, _out(("table", "", html)))["cell_tests"] == 0.5


def test_ticks_are_told_apart_by_any_mark():
    item = {"made": {"fields": [], "ticks": [("Red box", True), ("Blue box", False)]}}
    assert m.made_forms(item, _out(("text", "[x] Red box\n[ ] Blue box")))["ticks_told_apart"] == 1
    assert m.made_forms(item, _out(("text", "Red box\nBlue box")))["ticks_told_apart"] == 0


def test_verdict_needs_the_whole_interval():
    assert [compare.verdict(*i) for i in ((0.03, 0.1), (-0.1, -0.03), (-0.01, 0.015), (0.0, 0.1))] == [
        "ahead", "behind", "level", "unclear"]


def test_report_compares_pages_both_finished():
    def row(system, n, value):
        r = {"system": system, "suite": "slides", "id": str(n), "group": "g", "doc": str(n), "seconds": 1.0}
        return {**r, "error": "x"} if value is None else {**r, "scores": {"headings": value, "ordered_pairs": value}}

    rows = [row("docstruct_paddle", n, 0.9) for n in range(5)] + [row("docling", n, 0.5 if n else None) for n in range(5)]
    line = next(r for r in compare.table(rows + compare.recommended(rows), "slides", "headings") if r["system"] == "docling")
    assert (line["both"], line["failed"], line["verdict"]) == (4, 1, "ahead")
    assert "| 7 Presentations | ahead |" in compare.report(rows)


def test_table_head_takes_no_cell_text():
    import compare_data

    tags = ["<thead>", "<tr>", "<td>", "</td>", "<td", ' colspan="2"', ">", "</td>", "</tr>", "</thead>"]
    markup = compare_data._table_html(tags, [{"tokens": ["a"]}, {"tokens": ["<b>", "b", "</b>"]}])
    assert m.tables(markup) == [[[("a", 1, 1), ("b", 1, 2)]]]


def test_receipts_want_the_price_next_to_its_item():
    item = {"suite": "receipts_cord", "pairs": [("Iced Tea", "12.000"), ("Rice", "8.000")], "fields": {"total": "20.000"},
            "text": "Iced Tea 12.000 Rice 8.000 Total 20.000"}
    def out(text):
        return {"elements": [{"kind": "text", "text": text}], "chunks": [text]}
    rows = m.score(item, out("Iced Tea 1 12.000\nRice 8.000\nTotal 20.000"))
    assert rows == {k: 1.0 for k in ("item_with_price", "item_in_chunk", "fields_read", "total_after_label")} | {"word_f1": 20 / 21}
    columns = m.score(item, out("Iced Tea\nRice and more words that stand between\nTotal\n12.000\n8.000\n20.000"))
    assert columns["item_with_price"] == 0.0 and columns["item_in_chunk"] == 1.0


def test_charts_score_only_values_that_are_printed():
    item = {"suite": "charts_chartqa", "title": "Sales", "labels": ["Haiti", "Libya"], "rows": [["c", "v"], ["Haiti", "6.12"], ["Libya", "5.32"]],
            "words": [[{"text": w} for w in ("Sales", "Haiti", "6.12", "Libya")]]}
    rows = m.score(item, {"elements": [{"kind": "text", "text": "Sales Haiti 6.12"}], "chunks": ["Sales Haiti 6.12"]})
    assert rows == {"labels_read": 0.5, "title_read": 1.0, "labels_with_title": 0.5, "value_after_label": 1.0}


def test_chinese_forms_are_compared_by_character():
    item = {"suite": "forms_xfund", "language": "zh", "form": [{"id": 0, "text": "姓名", "label": "question", "linking": []}]}
    assert m.score(item, {"elements": [{"kind": "text", "text": "姓 名"}], "chunks": None})["word_f1"] == 1.0


def test_plotqa_labels_are_the_categories_not_the_values():
    from more_data import plotqa_labels

    flat = "<s_y>1996<sep/>1997</s_y><s_x>1.5<sep/>2.5</s_x><s_labels>Oman</s_labels>"
    assert plotqa_labels(flat) == ["1996", "1997"]
    assert plotqa_labels(flat + flat.replace("Oman", "Peru")) == ["1996", "1997", "Oman", "Peru"]
