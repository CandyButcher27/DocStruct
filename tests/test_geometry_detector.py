import random

from docstruct import config
from docstruct.geometry.detector import (
    _Line,
    _cluster_graphics,
    _group_words_into_lines,
    _is_caption,
    _line_kind,
    _split_columns,
)


def _word(text, x0, top, x1, bottom, size=10.0, font="Times-Roman"):
    return {
        "text": text,
        "x0": x0,
        "x1": x1,
        "top": top,
        "bottom": bottom,
        "size": size,
        "fontname": font,
    }


def _line(x0, x1, top=0.0, bottom=12.0, size=10.0, bold=False, text="x"):
    return _Line([], x0, x1, top, bottom, size, bold, text)


def test_group_words_into_lines_clusters_by_top():
    words = [
        _word("Hello", 0, 100, 40, 110),
        _word("world", 45, 100, 90, 110),   # same line
        _word("next", 0, 130, 40, 140),     # new line
    ]
    lines = _group_words_into_lines(words)
    assert len(lines) == 2
    assert lines[0].text == "Hello world"
    assert lines[1].text == "next"


def test_group_words_detects_bold_majority():
    words = [
        _word("A", 0, 0, 10, 10, font="Arial-BoldMT"),
        _word("B", 12, 0, 22, 10, font="Arial-BoldMT"),
        _word("c", 24, 0, 34, 10, font="Arial"),
    ]
    line = _group_words_into_lines(words)[0]
    assert line.bold is True


def test_line_kind_header_by_size():
    assert _line_kind(_line(0, 100, size=18.0), body_median=10.0) == "header"
    assert _line_kind(_line(0, 100, size=10.5), body_median=10.0) == "body"


def test_split_columns_single_when_no_gap():
    lines = [_line(0, 100), _line(10, 110), _line(20, 120)]
    cols = _split_columns(lines, page_width=600)
    assert len(cols) == 1


def test_split_columns_two_when_wide_gap():
    left = [_line(20, 120), _line(30, 130)]
    right = [_line(400, 500), _line(410, 510)]
    cols = _split_columns(left + right, page_width=600)
    assert len(cols) == 2
    # leftmost column first
    assert all(l.x0 < 200 for l in cols[0])
    assert all(l.x0 >= 200 for l in cols[1])


def test_cluster_graphics_merges_overlap_and_keeps_separate():
    boxes = [
        (0, 0, 50, 50),
        (40, 40, 90, 90),     # overlaps first
        (300, 300, 350, 350), # separate
    ]
    clusters = _cluster_graphics(boxes, gap=5.0)
    assert len(clusters) == 2


def test_cluster_graphics_merges_transitively_regardless_of_order():
    # A and C do not touch each other; both touch B. B is ordered last, so a single
    # greedy pass leaves A and C in separate clusters. The fixed-point merge must
    # collapse all three into one.
    a = (0, 0, 40, 40)
    c = (60, 0, 100, 40)
    b = (35, 0, 65, 40)  # bridges A and C, placed last
    assert len(_cluster_graphics([a, c, b], gap=1.0)) == 1
    # order independence: any permutation yields the same single cluster
    assert len(_cluster_graphics([b, a, c], gap=1.0)) == 1


def _cluster_pairwise(boxes, gap):
    """Reference: merge any two boxes within ``gap`` until no pair is left."""
    clusters = [list(b) for b in boxes]
    i = 0
    while i < len(clusters):
        a = clusters[i]
        for j in range(i + 1, len(clusters)):
            b = clusters[j]
            if not (a[2] < b[0] - gap or a[0] > b[2] + gap or a[3] < b[1] - gap or a[1] > b[3] + gap):
                clusters[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                del clusters[j]
                i = -1  # restart: the grown box may now reach an earlier one
                break
        i += 1
    return [tuple(c) for c in clusters]


def test_cluster_graphics_matches_pairwise_reference():
    rng = random.Random(0)
    for n in (0, 1, 2, 10, 40, 80):
        for _ in range(15):
            boxes = []
            for _ in range(n):
                x, y = rng.uniform(0, 600), rng.uniform(0, 800)
                boxes.append((x, y, x + rng.uniform(0, 40), y + rng.uniform(0, 40)))
            assert _cluster_graphics(boxes, 10.0) == _cluster_pairwise(boxes, 10.0)


def test_caption_regex():
    assert _is_caption("Figure 1: results")
    assert _is_caption("Table 2 Summary")
    assert _is_caption("Fig. 3a")
    assert not _is_caption("The figure shows the trend")
    assert not _is_caption("In Table form we see")


def test_caption_pattern_can_be_overridden():
    with config.override(CAPTION_PREFIX_PATTERN=r"^exhibit\s*\d+"):
        assert _is_caption("Exhibit 4 shows revenue")
        assert not _is_caption("Figure 1: results")
