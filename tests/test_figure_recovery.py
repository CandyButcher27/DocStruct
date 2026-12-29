"""Figures and captions found through the numbered caption under the drawing."""

import pdfplumber
import pytest

from docstruct import config
from docstruct.geometry import detector
from docstruct.geometry.detector import detect_page
from tests.raw_pdf import text, write_pdf

PROSE = b"".join(text(50, 330 - 14 * i, "The body of the paper goes on here with many plain words in every line of it.") for i in range(12))


def _labels(tmp_path, content):
    path = write_pdf(tmp_path / "page.pdf", [(b"/MediaBox[0 0 600 800]", content)])
    with pdfplumber.open(path) as pdf:
        proposals = detect_page(pdf.pages[0], 0)
    return proposals, [p for p in proposals if p.label == "figure"], [p for p in proposals if p.label == "caption"]


def test_a_frame_above_a_numbered_caption_is_one_figure(tmp_path):
    boxes = b"0.8 g 80 700 150 40 re f 300 600 150 40 re f 80 500 150 40 re f 0 g "
    inside = text(90, 715, "First step") + text(310, 615, "Second step") + text(90, 515, "Third step")
    content = b"40 450 500 320 re S " + boxes + inside + text(50, 425, "Figure 1. The steps of the study.", 9) + PROSE
    _, figures, captions = _labels(tmp_path, content)
    assert [(round(f.bbox.x0), round(f.bbox.y0), round(f.bbox.x1), round(f.bbox.y1)) for f in figures] == [(40, 30, 540, 350)]
    assert len(captions) == 1


def test_a_frame_around_prose_is_not_a_figure(tmp_path):
    notes = b"".join(text(60, 740 - 14 * i, "Advice for the reader in a box with plain words and nothing drawn.") for i in range(15))
    _, figures, _ = _labels(tmp_path, b"40 450 500 320 re S " + notes + text(50, 425, "Figure 1. A box.", 9) + PROSE)
    assert not figures


@pytest.mark.parametrize("title", ["Fig. 3 Growth over time in both groups.", "Fig.3Growthovertimeinbothgroups."])
def test_a_caption_right_under_the_labels_of_a_plot(tmp_path, title):
    labels = text(200, 371, "Voltage", 7)
    _, _, captions = _labels(tmp_path, labels + text(50, 360, title, 8) + PROSE)
    assert len(captions) == 1


def test_small_print_in_one_size_that_names_a_figure_is_not_a_caption(tmp_path):
    notes = text(50, 371, "All values are means of three runs as described and", 8)
    _, _, captions = _labels(tmp_path, notes + text(50, 360, "Fig. 3 Growth is drawn from the same numbers.", 8) + PROSE)
    assert not captions


@pytest.mark.parametrize("line", ["Fig. 3. It shows how the error changes.", "Figure 2-figure supplement 1 gives the rest."])
def test_a_reference_at_the_start_of_a_line_is_not_a_caption(tmp_path, line):
    _, _, captions = _labels(tmp_path, text(50, 344, line) + PROSE)
    assert not captions


def test_a_title_that_begins_with_it_is_a_caption(tmp_path):
    _, _, captions = _labels(tmp_path, text(50, 344, "Figure 2. Italian questionnaire.") + PROSE)
    assert len(captions) == 1


FRAME = b"40 450 500 320 re S "
RULES = b"60 710 m 190 710 l S 60 640 m 190 640 l S 60 580 m 190 580 l S "
CAPTION = text(50, 535, "Figure 1. The steps of the study and sample preparation in both groups.", 9)


def _table(marks_to):
    rows = [["Sample", "Mean", "Count", "Total"]] + [[f"Batch {i}", str(10 + i), str(20 + i), str(30 + i)] for i in range(1, 7)]
    cells = b"".join(text(x, 700 - 22 * i, cell) for i, row in enumerate(rows) for x, cell in zip([90, 180, 260, 340], row))
    marks = b"".join(
        b"%d %d m %d %d l %d %d l h f " % (x, y, x + 3, y + 3, x + 6, y)
        for x in range(70, marks_to, 60) for y in range(560, 721, 40)
    )
    return marks + cells


def test_rules_in_a_frame_around_prose_do_not_make_it_a_figure(tmp_path):
    notes = b"".join(text(60, 740 - 14 * i, "Advice for the reader in a box with plain words and nothing drawn.") for i in range(15))
    _, figures, _ = _labels(tmp_path, FRAME + RULES + notes + text(50, 425, "Figure 1. A box.", 9) + PROSE)
    assert not figures


def test_a_framed_form_is_not_a_figure(tmp_path):
    fields = text(60, 716, "Name") + text(60, 646, "Date") + text(60, 586, "Signature")
    line = text(50, 425, "Figure 1 A and B illustrate how to complete this form.")
    _, figures, _ = _labels(tmp_path, FRAME + RULES + fields + line + PROSE)
    assert not figures


def test_no_column_is_lost_when_marks_cover_a_part_of_it(tmp_path):
    proposals, _, _ = _labels(tmp_path, _table(311) + CAPTION + PROSE)
    assert any(p.label in ("figure", "table") and p.bbox.x0 < 90 and p.bbox.x1 > 350 for p in proposals)


@pytest.mark.parametrize("y", [730, 552])
def test_a_table_with_a_title_above_or_below_is_not_a_figure(tmp_path, y):
    proposals, figures, _ = _labels(tmp_path, _table(371) + text(90, y, "Table 1. Data") + CAPTION + PROSE)
    assert not figures
    assert any(p.label == "table" for p in proposals)


def test_frames_are_searched_a_limited_number_of_times(tmp_path, monkeypatch):
    calls = []
    real = detector._centred
    monkeypatch.setattr(detector, "_centred", lambda words, box: calls.append(box) or real(words, box))
    frames = b"".join(b"%d 450 480 320 re S " % (40 + i % 9) + b"40 450 500 %d re S " % (300 + i) for i in range(40))
    _labels(tmp_path, frames + text(50, 425, "Figure 1. A box.", 9) + PROSE)
    assert len(calls) <= 2 * config.FIGURE_SEARCH_LIMIT


def test_smaller_notes_above_a_line_that_names_a_figure_do_not_make_a_caption(tmp_path):
    notes = text(50, 371, "All values are means of three runs as described and", 7)
    _, _, captions = _labels(tmp_path, notes + text(50, 360, "Fig. 3 Growth is drawn from the same numbers.", 8) + PROSE)
    assert not captions


def test_a_numbered_supplement_with_a_title_is_a_caption(tmp_path):
    _, _, captions = _labels(tmp_path, text(50, 344, "Figure 2-figure supplement 1. Experimental apparatus.", 9) + PROSE)
    assert len(captions) == 1
