"""Column gutters on small synthetic word layouts."""

import random

from docstruct import config
from docstruct.geometry.columns import split_regions
from docstruct.geometry.detector import detect_page

LINE = 12.0
_WORDS = "retrieval systems index passages which readers later search with short natural questions".split()


class Page:
    """The parts of a pdfplumber page the detector reads."""

    width, height = 600.0, 800.0
    bbox = (0.0, 0.0, 600.0, 800.0)
    images = rects = lines = curves = edges = ()

    def __init__(self):
        self.words = []

    def write(self, x, y, text, size=10.0):
        for token in text.split():
            width = 0.5 * size * len(token)
            self.words.append(
                {"text": token, "x0": x, "x1": x + width, "top": y, "bottom": y + size,
                 "size": size, "fontname": "Times", "drawn": len(self.words)}
            )
            x += width + 0.3 * size

    def prose(self, x0, x1, y, n, tag="", offset=0):
        """``n`` ragged lines of prose; the first line is prefixed with ``tag``."""
        for i in range(n):
            line = f"{tag}{i}" if tag else ""
            k = i + offset
            while len(f"{line} {_WORDS[k % len(_WORDS)]}") * 5.0 < x1 - x0:
                line += f" {_WORDS[k % len(_WORDS)]}"
                k += 1
            self.write(x0, y + i * LINE, line.strip())
        return y + n * LINE

    def filter(self, _):
        return self

    def find_tables(self, _):
        return []

    @property
    def chars(self):
        return [w["_char"] for w in sorted(self.words, key=lambda w: w["drawn"])]

    def extract_words(self, **_):
        for w in self.words:
            w["_char"] = {}
        return [{**w, "chars": [w["_char"]]} for w in self.words]


def texts(page, **kwargs):
    regions = split_regions(page.words, **kwargs)
    return [
        " ".join(w["text"] for w in sorted(r, key=lambda w: (w["top"], w["x0"])))
        for r in regions
    ]


def test_two_columns_are_read_left_then_right():
    page = Page()
    page.prose(50, 290, 100, 20, "L")
    page.prose(310, 550, 100, 20, "R")
    left, right = texts(page)
    assert "L0" in left and "L19" in left and "R" not in left
    assert "R0" in right and "R19" in right


def test_columns_with_offset_baselines_do_not_interleave():
    page = Page()
    page.prose(50, 290, 100, 20, "L")
    page.prose(310, 550, 101.5, 20, "R")
    assert len(texts(page)) == 2


def test_full_width_title_and_footnote_keep_their_place():
    page = Page()
    page.prose(50, 550, 60, 2, "T")
    page.prose(50, 290, 100, 20, "L")
    page.prose(310, 550, 100, 20, "R")
    page.prose(50, 550, 400, 2, "F")
    assert [t[0] for t in texts(page)] == ["T", "L", "R", "F"]


def test_column_count_may_change_down_the_page():
    page = Page()
    for n, x in enumerate((50, 220, 390)):
        page.prose(x, x + 155, 100, 12, "ABC"[n], offset=n)
    page.prose(50, 550, 260, 2, "M")
    page.prose(50, 290, 300, 12, "L")
    page.prose(310, 550, 300, 12, "R")
    assert [t[0] for t in texts(page)] == ["A", "B", "C", "M", "L", "R"]


def test_single_column_is_one_region():
    page = Page()
    page.prose(50, 550, 100, 40)
    assert len(texts(page)) == 1


def test_label_and_value_columns_are_not_split():
    page = Page()
    for i in range(20):
        page.write(50, 100 + i * LINE, "Net earnings attributable to shareholders")
        page.write(420, 100 + i * LINE, f"{22058 + i} {90807 - i} {43253 + i}")
    assert len(texts(page)) == 1


def test_text_table_drawn_row_by_row_is_not_split():
    page = Page()
    for i in range(10):
        y = 100 + i * LINE
        page.write(50, y, "Certificate of incorporation as amended")
        page.write(310, y, "Incorporated by reference to the annual report")
    assert len(texts(page)) == 1


def test_no_gutter_inside_a_ruled_table():
    page = Page()
    page.prose(50, 290, 100, 6, "L")
    page.prose(310, 550, 100, 6, "R")
    assert len(texts(page)) == 2
    assert len(texts(page, tables=[(45, 95, 555, 180)])) == 1


def test_rule_across_the_page_ends_the_columns():
    page = Page()
    page.prose(50, 290, 100, 10, "A")
    page.prose(310, 550, 100, 10, "B")
    page.prose(50, 290, 230, 10, "C")
    page.prose(310, 550, 230, 10, "D")
    assert [t[0] for t in texts(page)] == ["A", "B"]
    assert [t[0] for t in texts(page, rules=[(50, 550, 224)])] == ["A", "B", "C", "D"]


def test_regions_do_not_depend_on_word_order():
    page = Page()
    page.prose(50, 290, 100, 20, "L")
    page.prose(310, 550, 100, 20, "R")
    expected = texts(page)
    random.Random(0).shuffle(page.words)
    assert texts(page) == expected


def test_detector_blocks_never_cross_the_gutter():
    page = Page()
    page.prose(50, 550, 60, 2, "T")
    page.prose(50, 290, 100, 20, "L")
    page.prose(310, 550, 100, 20, "R")
    blocks = sorted(detect_page(page, 0), key=lambda p: p.reading_order)
    assert [(b.bbox.x0, b.bbox.x1 < 300) for b in blocks] == [(50, False), (50, True), (310, False)]


def test_short_headings_stay_with_their_paragraphs():
    """A narrow heading's centre is far from a paragraph's; that is not a column."""
    page = Page()
    y = 80.0
    for heading in ("7 Conclusion", "Limitations", "References"):
        page.write(50, y, heading, size=14.0)
        y = page.prose(50, 550, y + 24, 5) + 20
    blocks = sorted(detect_page(page, 0), key=lambda p: p.reading_order)
    assert [b.label for b in blocks] == ["header", "text"] * 3
    assert [b.bbox.y0 for b in blocks] == sorted(b.bbox.y0 for b in blocks)


def test_subscript_rows_do_not_hide_a_gutter():
    page = Page()
    for x in (50, 320):
        for i in range(8):
            page.write(x, 100 + i * LINE, "where the matrix maps every value")
            page.write(x + 60, 104 + i * LINE, "k", size=5.0)
            page.write(x + 70, 108 + i * LINE, "n", size=5.0)
    assert len(texts(page)) == 2


def test_hidden_zero_size_text_does_not_make_gutters():
    page = Page()
    for n in range(300):
        page.write((n * 37) % 500, (n * 53) % 700, "hidden", size=0.0)
    page.prose(50, 550, 100, 2)
    assert split_regions(page.words) == [page.words]


def test_many_stacked_sections_stay_bounded_and_lose_nothing(monkeypatch):
    monkeypatch.setattr(config, "GUTTER_MAX_SPLITS", 5)
    page = Page()
    for n in range(12):
        page.prose(50, 550, n * 100, 1, "M")
        page.prose(50, 290, n * 100 + 20, 5, "L")
        page.prose(310, 550, n * 100 + 20, 5, "R")
    regions = split_regions(page.words)
    assert 6 < len(regions) < 24
    assert sorted(map(id, page.words)) == sorted(id(w) for r in regions for w in r)
