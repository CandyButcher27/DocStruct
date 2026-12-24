import logging

import pytest

import docstruct
from docstruct import config
from docstruct.errors import open_pdf
from docstruct.extraction.table_extractor import find_tables
from tests.raw_pdf import text, write_pdf


def _grid(tmp_path, n):
    """An n x n ruled grid (n + 1 lines each way) above one line of text."""
    step = 500 / n
    lines = b"".join(
        b"%.2f 100 m %.2f 600 l S 50 %.2f m 550 %.2f l S\n"
        % (50 + i * step, 50 + i * step, 100 + i * step, 100 + i * step)
        for i in range(n + 1)
    )
    content = lines + text(72, 700, "text outside the grid")
    return write_pdf(tmp_path / f"grid{n}.pdf", [(b"/MediaBox[0 0 612 792]", content)])


def test_pathological_grid_skips_tables_and_keeps_text(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="docstruct"):
        doc = docstruct.parse(_grid(tmp_path, 120))  # 14,641 intersections; took 32 s
    assert "table" not in {b.label for b in doc.blocks}
    assert "text outside the grid" in doc.text
    assert "14641 ruled-line intersections exceeds cap" in caplog.text


@pytest.mark.parametrize("cap, found", [(121, 1), (120, 0)])
def test_cap_counts_intersections_inclusively(tmp_path, cap, found):
    with config.override(TABLE_MAX_INTERSECTIONS=cap):
        with open_pdf(str(_grid(tmp_path, 10))) as pdf:
            assert len(find_tables(pdf.pages[0])) == found


def test_find_tables_matches_pdfplumber(tmp_path):
    with open_pdf(str(_grid(tmp_path, 12))) as pdf:
        page = pdf.pages[0]
        ours, theirs = find_tables(page), page.find_tables()
        assert [t.cells for t in ours] == [t.cells for t in theirs]
