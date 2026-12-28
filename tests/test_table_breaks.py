import pytest

from docstruct.pipeline import run_pipeline

fitz = pytest.importorskip("fitz")

negatives = ["frame", "paragraph", "chart", "form", "masthead", "prose", "after", "empty", "shifted"]


def grid(page, top, rows, left=50, height=30):
    width = 480 / len(rows[0])
    for i in range(len(rows) + 1):
        page.draw_line((left, top + height * i), (left + 480, top + height * i))
    for j in range(len(rows[0]) + 1):
        x = left + width * j
        page.draw_line((x, top), (x, top + height * len(rows)))
    for i, row in enumerate(rows):
        for j, text in enumerate(row):
            if text:
                page.insert_text((left + width * j + 5, top + height * i + 18), text)


def make_pdf(path, case):
    with fitz.open() as pdf:
        page = pdf.new_page()
        if case == "header":
            page.insert_text((50, 72), "Annual report 1")
        grid(page, 640, [["Item", "Description"], ["Cash", "first"]])
        if case == "after":
            page.insert_text((50, 730), "Ordinary prose below the original table.")
        if case == "note":
            page.insert_text((50, 715), "* Estimated values", fontsize=8)
            page.insert_text((280, 818), "1")
        page = pdf.new_page()
        if case == "header":
            page.insert_text((50, 72), "Annual report 2")
            page.draw_line((50, 95), (530, 95))
        if case == "prose":
            page.insert_text((50, 81), "This paragraph introduces a different subject.")
        if case == "frame":
            grid(page, 10, [["Page title", "1"]], height=820)
        elif case == "paragraph":
            grid(page, 105, [["This is a paragraph inside a box with the very same edges."]])
        elif case == "chart":
            grid(page, 105, [["Sales", "Revenue"]], height=150)
            page.draw_line((60, 220), (220, 145))
        elif case == "form":
            grid(page, 105, [["Name:", "Date:"]])
        elif case == "masthead":
            grid(page, 45, [["Annual report", "Page 2"]])
        elif case == "sparse":
            grid(page, 105, [["", "second"], ["", "third"]])
        elif case == "different":
            grid(page, 105, [["Costs", "second", "third"]])
        elif case == "empty":
            grid(page, 105, [["", ""]])
        else:
            grid(page, 105, [["", "second"]], left=55 if case == "shifted" else 52)
        if case == "chain":
            page = pdf.new_page()
            grid(page, 65, [["", "third"]])
        if case != "frame":
            page.insert_text((50, 325), "Following paragraph.")
        pdf.save(str(path))
    return str(path)


@pytest.mark.parametrize("case", ["single", "header", "note", "sparse", "chain"])
def test_recover_table(tmp_path, case):
    result = run_pipeline(make_pdf(tmp_path / "report.pdf", case))
    table, = [b for b in result.blocks if b.label == "table"]
    expected = [["Item", "Description"], ["Cash", "first second"]]
    if case == "sparse":
        expected.append(["", "third"])
    if case == "chain":
        expected[-1][-1] += " third"
    assert table.table_data == expected
    assert table.last_page == (2 if case == "chain" else 1)
    assert sum(p["lines"] for p in table.parts) == len(table.text.splitlines())
    assert table.text.split() == [word for row in expected for cell in row for word in cell.split()]
    assert sum((b.text or "").count("second") for b in result.blocks) == 1
    assert any(b.text == "Following paragraph." for b in result.blocks)
    if case == "note":
        assert any(b.text == "* Estimated values" for b in result.blocks)


def test_different_column_count(tmp_path):
    result = run_pipeline(make_pdf(tmp_path / "report.pdf", "different"))
    first, second = [b for b in result.blocks if b.label == "table"]
    assert first.last_page == 0
    assert second.table_data == [["Costs", "second", "third"]]


@pytest.mark.parametrize("case", negatives)
def test_unrelated_boxes(tmp_path, case):
    result = run_pipeline(make_pdf(tmp_path / "report.pdf", case))
    table, = [b for b in result.blocks if b.label == "table"]
    assert table.last_page == 0
    assert table.table_data == [["Item", "Description"], ["Cash", "first"]]


def test_cache_replays_break(tmp_path, monkeypatch):
    from docstruct.cache.block_cache import BlockCache

    path = make_pdf(tmp_path / "report.pdf", "chain")
    cache = str(tmp_path / "cache")
    fresh = run_pipeline(path)
    cold = run_pipeline(path, cache_dir=cache)
    warm = run_pipeline(path, cache_dir=cache)
    assert warm.diagnostics["cached_blocks"]
    monkeypatch.setattr(BlockCache, "get", lambda self, path: None)
    geometry = run_pipeline(path, cache_dir=cache)
    assert fresh.blocks == cold.blocks == warm.blocks == geometry.blocks
    assert fresh.chunks == cold.chunks == warm.chunks == geometry.chunks


def test_isolated_page_needs_prior_grid(tmp_path):
    import pdfplumber

    from docstruct.geometry.detector import detect_page
    from docstruct.geometry.table_breaks import last_table

    with pdfplumber.open(make_pdf(tmp_path / "report.pdf", "single")) as pdf:
        first, second = pdf.pages
        previous = last_table(first, detect_page(first, 0))
        assert not any(p.label == "table" for p in detect_page(second, 1))
        table, = [p for p in detect_page(second, 1, previous) if p.label == "table"]
        assert table.continues_table


def test_filled_first_cell_starts_new_row(tmp_path):
    path = tmp_path / "report.pdf"
    with fitz.open() as pdf:
        grid(pdf.new_page(), 665, [["Item", "Value"], ["Cash", "100"]])
        grid(pdf.new_page(), 60, [["Loans", "200"]])
        pdf.save(str(path))
    table, = [b for b in run_pipeline(str(path)).blocks if b.label == "table"]
    assert table.table_data == [["Item", "Value"], ["Cash", "100"], ["Loans", "200"]]
