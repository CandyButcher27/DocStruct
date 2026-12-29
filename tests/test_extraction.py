import pytest

from docstruct import config
from docstruct.extraction.table_extractor import (
    _grid_covers_region,
    serialize_table,
    table_to_keyvalue,
    table_to_plaintext,
)
from docstruct.extraction.text_extractor import _clean_text


def test_table_to_keyvalue_pairs_headers_with_cells():
    grid = [["Quarter", "Revenue"], ["Q3", "4.5"], ["Q4", "5.1"]]
    kv = table_to_keyvalue(grid).splitlines()
    assert kv == ["Quarter: Q3; Revenue: 4.5", "Quarter: Q4; Revenue: 5.1"]


def test_table_to_keyvalue_falls_back_when_no_header():
    grid = [["1", "2"], ["3", "4"]]  # numeric row 0 -> not a header
    assert table_to_keyvalue(grid) == table_to_plaintext(grid)


def test_serialize_table_honors_config(monkeypatch):
    from docstruct import config
    grid = [["Quarter", "Revenue"], ["Q3", "4.5"]]
    assert serialize_table(grid) == table_to_plaintext(grid)
    monkeypatch.setattr(config, "TABLE_SERIALIZATION", "keyvalue")
    assert serialize_table(grid) == table_to_keyvalue(grid)


@pytest.fixture
def _restore_config():
    saved = (config.DEHYPHENATE, config.NORMALIZE_TEXT)
    yield
    config.DEHYPHENATE, config.NORMALIZE_TEXT = saved


def test_clean_text_is_noop_by_default():
    assert _clean_text("trans-\nfer ﬁle") == "trans-\nfer ﬁle"


def test_clean_text_dehyphenates_when_enabled(_restore_config):
    config.DEHYPHENATE = True
    assert _clean_text("trans-\nfer") == "transfer"


def test_clean_text_normalizes_ligatures_and_soft_hyphens(_restore_config):
    config.NORMALIZE_TEXT = True
    assert _clean_text("ﬁle") == "file"          # fi ligature -> "fi"
    assert _clean_text("soft" + chr(0x00AD) + "hyphen") == "softhyphen"


def test_table_to_plaintext_joins_cells_per_row():
    grid = [["a", "b"], ["1", "2"], ["3", "4"]]
    assert table_to_plaintext(grid).splitlines() == ["a  b", "1  2", "3  4"]


def test_table_to_plaintext_skips_empty_cells():
    assert table_to_plaintext([["a", "", "c"]]) == "a  c"


def test_table_to_plaintext_empty():
    assert table_to_plaintext([]) == ""


def test_grid_covering_most_of_the_region_is_accepted():
    raw = "a b c d e f g h i j"
    assert _grid_covers_region("a b c d e f g h i j", raw)


def test_partial_grid_is_rejected_so_raw_text_wins():
    """A half-ruled table must not silently drop its unruled rows."""
    raw = "header row\n" + "\n".join(f"row {i} value" for i in range(10))
    assert not _grid_covers_region("header row", raw)


def test_grid_of_shaded_bands_is_rejected():
    from docstruct.extraction.table_extractor import _is_sound

    def sound(grid):
        return _is_sound(grid, serialize_table(grid))

    assert sound([["Sales", "$ 10.5 (1)", "(2.0)"], ["Costs in 2018 and 2019", "4", "5"]] * 3)
    assert not sound([["Net income $ 22,618 $ 18,348 $ 19,788"]] * 3)
    assert not sound([["Net income", "$", "22,618"]] * 3)
    assert not sound([["Sales\nCosts\nTax", "1.5\n2.5\n3.5"]] * 3)


def test_empty_region_never_rejects_the_grid():
    assert _grid_covers_region("", "")


def _tbl_block(bid, page, ro, grid, x0=50, x1=550):
    from docstruct.schema import Block, ConfidenceBreakdown
    from tests.conftest import make_bbox
    return Block(
        bbox=make_bbox(x0, 0, x1, 200),
        label="table",
        confidence=ConfidenceBreakdown(0.0, 0.8),
        page_num=page, block_id=bid, reading_order=ro,
        text=serialize_table(grid), table_data=grid,
    )


def test_continuation_span_keeps_values():
    from docstruct.document import table_to_html
    from docstruct.extraction.table_extractor import merge_multipage_tables

    top = _tbl_block("top", 0, 0, [["Cash", "100", "20"]])
    bottom = _tbl_block("bottom", 1, 1, [["", "adjusted", ""]])
    bottom.table_spans = [dict(row=0, column=1, rows=1, columns=2)]
    table, = merge_multipage_tables([top, bottom])
    html = table_to_html(table.table_data, table.table_spans)
    assert all(
        value in html and value in table.text and any(value in cell for row in table.table_data for cell in row)
        for value in ("Cash", "100", "20", "adjusted")
    )


def test_multipage_table_merge_joins_and_drops_header(monkeypatch):
    from docstruct import config
    from docstruct.extraction.table_extractor import merge_multipage_tables
    monkeypatch.setattr(config, "MERGE_MULTIPAGE_TABLES", True)
    header = ["Quarter", "Revenue"]
    top = _tbl_block("t0", 0, 0, [header, ["Q1", "1.0"], ["Q2", "2.0"]])
    bot = _tbl_block("t1", 1, 1, [header, ["Q3", "3.0"]])  # header repeats
    out = merge_multipage_tables([top, bot])
    assert [b.block_id for b in out] == ["t0"]
    assert out[0].table_data == [header, ["Q1", "1.0"], ["Q2", "2.0"], ["Q3", "3.0"]]


def test_spans_and_two_header_rows_follow_a_table_over_the_page():
    from docstruct.extraction.table_extractor import merge_multipage_tables

    header = [["", "Year", ""], ["", "2018", "2017"]]
    year, note = dict(row=0, column=1, rows=1, columns=2), dict(row=2, column=0, rows=1, columns=3)
    top = _tbl_block("t0", 0, 0, [*header, ["Q1", "1.0", "2.0"]])
    bottom = _tbl_block("t1", 1, 1, [*header, ["Restated", "", ""], ["Q2", "3.0", "4.0"]])
    top.header_rows = bottom.header_rows = 2
    top.table_spans, bottom.table_spans = [year], [year, note]
    out, = merge_multipage_tables([top, bottom])
    assert out.table_data == [*header, ["Q1", "1.0", "2.0"], ["Restated", "", ""], ["Q2", "3.0", "4.0"]]
    assert out.table_spans == [year, {**note, "row": 3}]
    assert out.header_rows == 2


def test_multipage_table_not_merged_when_columns_differ(monkeypatch):
    from docstruct import config
    from docstruct.extraction.table_extractor import merge_multipage_tables
    monkeypatch.setattr(config, "MERGE_MULTIPAGE_TABLES", True)
    top = _tbl_block("t0", 0, 0, [["A", "B"], ["1", "2"]])
    bot = _tbl_block("t1", 1, 1, [["A", "B", "C"], ["1", "2", "3"]])
    assert len(merge_multipage_tables([top, bot])) == 2


def test_multipage_table_not_merged_when_x_misaligned(monkeypatch):
    from docstruct import config
    from docstruct.extraction.table_extractor import merge_multipage_tables
    monkeypatch.setattr(config, "MERGE_MULTIPAGE_TABLES", True)
    top = _tbl_block("t0", 0, 0, [["A", "B"], ["1", "2"]], x0=50, x1=250)
    bot = _tbl_block("t1", 1, 1, [["A", "B"], ["3", "4"]], x0=350, x1=550)
    assert len(merge_multipage_tables([top, bot])) == 2


def test_table_over_three_pages_is_one_block_that_knows_its_pages():
    from docstruct.extraction.table_extractor import merge_multipage_tables

    header = ["Quarter", "Revenue"]
    parts = [_tbl_block(f"t{n}", n, 3 * n, [header, [f"Q{n}", f"{n}.0"]]) for n in range(3)]
    for part in parts:
        part.text = "\n".join("  ".join(row) for row in part.table_data)
    footer = _tbl_block("f", 0, 1, None)
    footer.label, footer.text = "furniture", "Page 1"
    note = _tbl_block("c", 1, 2, None)
    note.label, note.text = "caption", "Table 1 (continued)"
    out = merge_multipage_tables([*parts, footer, note])
    assert [b.block_id for b in out] == ["t0", "f"]
    assert out[0].table_data == [header, ["Q0", "0.0"], ["Q1", "1.0"], ["Q2", "2.0"]]
    assert out[0].text == "Quarter  Revenue\nQ0  0.0\nQ1  1.0\nQ2  2.0"
    assert [(p["page"], p["lines"]) for p in out[0].parts] == [(0, 2), (1, 1), (2, 1)]


def test_tables_with_prose_between_them_stay_apart():
    from docstruct.extraction.table_extractor import merge_multipage_tables

    top = _tbl_block("t0", 0, 0, [["A", "B"], ["1", "2"]])
    prose = _tbl_block("p", 0, 1, None)
    prose.label, prose.text = "text", "The next table is another one."
    bottom = _tbl_block("t1", 1, 2, [["A", "B"], ["3", "4"]])
    assert len(merge_multipage_tables([top, prose, bottom])) == 3


def test_markdown_table_keeps_its_shape_for_any_cell_text():
    from docstruct.extraction.table_extractor import table_to_markdown

    grid = [["a|b", "c"], ["x\ny\r\nz", "back\\|slash"]]
    assert table_to_markdown(grid).split("\n") == [
        r"| a\|b | c |",
        "| --- | --- |",
        r"| x<br>y<br>z | back\\\|slash |",
    ]


def test_partial_grid_loses_no_text_in_tables_or_markdown(monkeypatch):
    from docstruct.document import Document
    from docstruct.extraction import table_extractor as te

    raw = "Model Score\nalpha 1\nbeta 2\ngamma 3"

    class Region:
        def extract_text(self, **_):
            return raw

    monkeypatch.setattr(te, "crop_objects", lambda page, bbox, kinds: Region())
    monkeypatch.setattr(te, "_ruled_grid", lambda region: te.TableGrid([["Model", "Score"]], []))
    monkeypatch.setattr(te, "_word_grid", lambda region: None)
    block = _tbl_block("t", 0, 0, None)
    te.populate_tables(None, [block])
    assert block.text == raw
    assert [" ".join(row) for row in block.table_data] == raw.splitlines()
    markdown = Document("unused.pdf", [block], [], {}).markdown
    assert all(line in markdown for line in raw.splitlines())


def _lines(tmp_path, content, **overrides):
    import docstruct
    from tests.raw_pdf import write_pdf

    path = write_pdf(tmp_path / "t.pdf", [(b"/MediaBox[0 0 612 792]", b"BT 72 700 Td " + content + b"ET")])
    return docstruct.parse(str(path), config=overrides or None).text.split("\n")


BIG, SMALL = b"/F1 10 Tf 0 Ts ", b"/F1 6 Tf "


def test_scripts_stay_with_the_character_they_follow(tmp_path):
    content = (BIG + b"(limited by the H) Tj " + SMALL + b"-3 Ts (2) Tj " + BIG + b"( supply of 10) Tj "
               + SMALL + b"5 Ts (3) Tj " + BIG + b"( cells) Tj ")
    assert _lines(tmp_path, content) == ["limited by the H2 supply of 103 cells"]


@pytest.mark.parametrize("content", [
    # A fraction: one script-sized run over another.
    BIG + b"(take y=) Tj " + SMALL + b"5 Ts [(35) 1112] TJ -4 Ts (47) Tj " + BIG + b"( of it) Tj ",
    # A smaller line set tight under a larger one, or lower down beside it.
    BIG + b"(Main line of the text) Tj 0 -8 Td " + SMALL + b"(a small note below it) Tj ",
    BIG + b"(Main) Tj 60 -6 Td " + SMALL + b"(a small note beside it) Tj ",
    # Text of one size with very tight leading.
    BIG + b"(first line) Tj 0 -7 Td (second line) Tj ",
    # A drop cap.
    b"/F1 30 Tf (T) Tj 18.5 12 Td " + BIG + b"(his is the first) Tj 0 -12 Td (and the second line) Tj ",
])
def test_text_that_is_no_script_is_not_moved(tmp_path, content):
    assert _lines(tmp_path, content) == _lines(tmp_path, content, SCRIPT_MAX_SIZE=0.0)
