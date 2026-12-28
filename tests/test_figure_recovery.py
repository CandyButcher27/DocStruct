"""Figures and captions found through the numbered caption under the drawing."""

import pdfplumber
import pytest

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
