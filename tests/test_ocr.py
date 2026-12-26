import pytest

pytest.importorskip("cv2")
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import docstruct  # noqa: E402
from docstruct.ocr import ExtractionBackendError, Word, find_skew  # noqa: E402
from tests.raw_pdf import text, write_pdf  # noqa: E402

SCALE = 200 / 72


def _scan(tmp_path, lines, angle=0.0, rules=()):
    """An image-only page and a backend that knows where its words are."""
    image = Image.new("L", (int(612 * SCALE), int(792 * SCALE)), 255)
    draw = ImageDraw.Draw(image)
    words = []
    for number, (x, y, size, line) in enumerate(lines):
        font = ImageFont.load_default(size * SCALE)
        x *= SCALE
        for word in line.split():
            x0, y0, x1, y1 = draw.textbbox((x, y * SCALE), word, font=font)
            draw.text((x, y * SCALE), word, font=font, fill=0)
            words.append(Word(word, x0 - 3, y0 - 3, x1 + 3, y1 + 3, 0.9, number))
            x = x1 + size * SCALE * 0.3
    for rule in rules:
        draw.line([v * SCALE for v in rule], fill=0, width=3)
    path = tmp_path / "scan.pdf"
    image.rotate(angle, Image.BICUBIC, fillcolor=255).save(path, "PDF", resolution=200)
    return str(path), lambda image, languages: words


PROSE = [(72, 140 + 14 * i, 11, "the quick brown fox jumps over the lazy dog again") for i in range(12)]


def test_scanned_page_gets_text_and_headings(tmp_path):
    path, backend = _scan(tmp_path, [(72, 90, 20, "Annual summary"), *PROSE])
    doc = docstruct.parse(path, extraction_backend=backend)
    assert [b.text for b in doc.blocks if b.label == "header"] == ["Annual summary"]
    assert doc.chunks[0].section_path.h1 == "Annual summary"
    assert doc.text.count("quick brown fox") == 12
    assert doc.diagnostics["ocr"]["0"]["reason"] == "scanned"
    assert not doc.diagnostics["likely_scanned"]


@pytest.mark.parametrize("threshold", [None, 0.4])
def test_low_confidence_words_by_script(tmp_path, monkeypatch, threshold):
    path, backend = _scan(tmp_path, PROSE)
    words = backend(None, ())
    for word, value in zip(words, ("भारत", "اردو", "noise")):
        word.text = value
        word.confidence = 0.2
    if threshold is not None:
        monkeypatch.setattr(docstruct.config, "OCR_MIN_CONFIDENCE_INDIC", threshold)
    result = docstruct.parse(path, extraction_backend=backend).text
    assert ("भारत" in result) == (threshold is None)
    assert ("اردو" in result) == (threshold is None)
    assert "noise" not in result


def test_without_a_backend_a_scan_stays_empty(tmp_path):
    path, _ = _scan(tmp_path, PROSE)
    doc = docstruct.parse(path)
    assert doc.text == "" and doc.diagnostics["likely_scanned"]


def test_skew_is_found(tmp_path):
    import numpy as np

    image = Image.new("L", (1700, 2200), 255)
    draw = ImageDraw.Draw(image)
    for i in range(30):
        draw.text((200, 200 + 40 * i), "the quick brown fox jumps over the dog", font=ImageFont.load_default(30), fill=0)
    for angle in (-3.0, 0.0, 1.5):
        turned = np.asarray(image.rotate(angle, Image.BICUBIC, fillcolor=255))
        assert find_skew(turned, SCALE) == pytest.approx(-angle, abs=0.2)


def test_ruled_table_on_a_scan_becomes_a_grid(tmp_path):
    xs, ys = (80, 230, 330, 430), (300, 330, 360, 390)
    rows = [("Item", "Price", "Stock"), ("Bolt", "12", "340"), ("Nut", "7", "95")]
    cells = [(xs[c] + 8, ys[r] + 8, 11, cell) for r, row in enumerate(rows) for c, cell in enumerate(row)]
    rules = [(xs[0], y, xs[-1], y) for y in ys] + [(x, ys[0], x, ys[-1]) for x in xs]
    path, backend = _scan(tmp_path, [*PROSE[:9], *cells], rules=rules)
    doc = docstruct.parse(path, extraction_backend=backend)
    assert [t.table_data for t in doc.blocks if t.label == "table"] == [[list(r) for r in rows]]


def test_digital_pages_never_reach_the_backend(tmp_path):
    def backend(image, languages):
        raise AssertionError("called")

    path = write_pdf(tmp_path / "a.pdf", [(b"/MediaBox[0 0 612 792]", text(72, 700, "Plain digital text on a page"))])
    assert "digital" in docstruct.parse(path, extraction_backend=backend).text


@pytest.mark.parametrize("layout", [None, lambda image, n: [("form", .95, 0, 0, 1, 1)]])
def test_scanned_fields_stay_with_values(tmp_path, layout):
    lines = [(72, 200, 11, "CODE"), (220, 200, 11, "NOM"), (390, 200, 11, "VILLE"),
             (74, 218, 11, "128"), (222, 218, 11, "Martin"), (392, 218, 11, "Lyon")]
    path, backend = _scan(tmp_path, lines)
    doc = docstruct.parse(path, extraction_backend=backend, layout=layout)
    assert doc.text.split() == "CODE 128 NOM Martin VILLE Lyon".split()
    assert any("NOM Martin" in " ".join(c["text"].split()) for c in doc.records())


def test_scanned_fields_only_pair_in_the_next_row_and_same_column():
    from docstruct.extraction.forms import order_fields
    from docstruct.schema import Block, BoundingBox, ConfidenceBreakdown

    lines = [(10, 10, "NAME"), (110, 10, "CITY"), (12, 22, "Martin"), (80, 22, "Other"), (110, 34, "Lyon")]
    words = [Word(t, x, y, x + 20, y + 10, line=i) for i, (x, y, t) in enumerate(lines)]
    block = Block(bbox=BoundingBox(0, 0, 150, 50, 150, 50), label="text", page_num=0,
                  confidence=ConfidenceBreakdown(1.0, 1.0), block_id="form", text="NAME CITY Martin Other Lyon")
    order_fields([block], words)
    assert block.text.split() == ["NAME", "Martin", "CITY", "Other", "Lyon"]


def test_scanned_label_column_stays_separate_from_matching_values(tmp_path, monkeypatch):
    from docstruct.geometry import detector
    from docstruct.schema import BoundingBox, Proposal

    pairs = [("Nom:", "Martin"), ("Ville:", "Lyon"), ("Code:", "128")]
    path, backend = _scan(tmp_path, [(x, 200 + i * 20, 11, word) for i, pair in enumerate(pairs)
                                    for x, word in zip((72, 220), pair)])
    boxes = [BoundingBox(x, 180, x + 120, 260, 612, 792) for x in (50, 200)]
    monkeypatch.setattr(detector, "detect_page", lambda page, n: [
        Proposal("text", .9, box, n, str(i), i) for i, box in enumerate(boxes)
    ])
    doc = docstruct.parse(path, extraction_backend=backend)
    assert [b.text.split() for b in doc.blocks] == [list(column) for column in zip(*pairs)]


def test_scan_table_stops_before_prose(tmp_path, monkeypatch):
    from docstruct.geometry import detector
    from docstruct.schema import BoundingBox, Proposal

    path, backend = _scan(tmp_path, [(72, 200, 11, "A 42"), (72, 220, 11, "B 13"),
                                    (72, 280, 11, "Return this copy")])
    box = BoundingBox(50, 180, 500, 310, 612, 792)
    monkeypatch.setattr(detector, "detect_page", lambda page, n: [Proposal("table", .8, box, n, "table")])
    doc = docstruct.parse(path, extraction_backend=backend,
                          layout=lambda image, n: [("table", .9, 0, .22, 1, .31)])
    assert [b.text.split() for b in doc.blocks if b.label == "table"] == [["A", "42", "B", "13"]]
    assert sorted(w for b in doc.blocks for w in b.text.split()) == sorted("A 42 B 13 Return this copy".split())


def test_unknown_backend_and_language():
    with pytest.raises(ExtractionBackendError, match="paddleocr"):
        docstruct.ocr.get_backend("nope")
    with pytest.raises(ExtractionBackendError, match="'bn'"):
        docstruct.ocr.paddleocr(None, ("bn",))


def test_printed_squares_are_checkboxes_and_letters_are_not():
    import cv2
    import numpy as np

    from docstruct.ocr import find_checkboxes

    ink = np.zeros((200, 700), np.uint8)
    for x in (20, 80):
        cv2.rectangle(ink, (x, 20), (x + 28, 48), 255, 2)
    cv2.line(ink, (84, 24), (104, 44), 255, 3)
    cv2.line(ink, (104, 24), (84, 44), 255, 3)
    cv2.rectangle(ink, (140, 20), (168, 48), 255, -1)  # a bullet
    cv2.putText(ink, "BODHQ80E", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 255, 3)
    assert [(round(b[0], -1), b[4]) for b in sorted(find_checkboxes(ink, 3.0))] == [(20, False), (80, True)]


def test_loose_box_is_measured_by_its_own_row():
    import numpy as np

    from docstruct.ocr import _measure

    ink = np.zeros((60, 200), dtype=np.uint8)
    for top, bottom in ((0, 6), (12, 24), (30, 33)):  # sliver of the row above, the row, a rule
        ink[top:bottom, 10:190] = 255
    loose = _measure([Word("June", 10, 0, 90, 40, line=0), Word("thirty", 100, 0, 190, 40, line=0)], ink)
    tight = _measure([Word("June", 10, 11, 90, 25, line=0), Word("thirty", 100, 11, 190, 25, line=0)], ink)
    assert loose.span == tight.span and loose.size == tight.size


def test_white_type_on_a_dark_band_is_measured_by_its_letters():
    import cv2
    import numpy as np

    from docstruct.ocr import _measure

    ink = np.zeros((80, 300), dtype=np.uint8)
    cv2.putText(ink, "nominee", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
    word = Word("nominee", 15, 15, 200, 62, line=0)
    dark, light = _measure([word], ink), _measure([word], 255 - ink)
    assert light.size == dark.size and light.stroke > dark.stroke
