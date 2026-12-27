import random
from types import SimpleNamespace

from docstruct import config
from docstruct.blocks import blocks_from_proposals
from docstruct.geometry.columns import group_rows
from docstruct.geometry.detector import (
    _Line,
    _cluster_graphics,
    _find_figures,
    _group_lines_into_blocks,
    _is_caption,
    _line_kind,
    _lines,
    detect_page,
)
from docstruct.reading_order import attach_captions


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


def _line(x0, x1, top=0.0, bottom=12.0, size=10.0, bold=False, text="Results"):
    return _Line([], x0, x1, top, bottom, size, bold, text)


def test_group_words_into_lines_clusters_by_top():
    words = [
        _word("Hello", 0, 100, 40, 110),
        _word("world", 45, 100, 90, 110),   # same line
        _word("next", 0, 130, 40, 140),     # new line
    ]
    lines = _lines(group_rows(words))
    assert len(lines) == 2
    assert lines[0].text == "Hello world"
    assert lines[1].text == "next"


def test_group_words_detects_bold_majority():
    words = [
        _word("A", 0, 0, 10, 10, font="Arial-BoldMT"),
        _word("B", 12, 0, 22, 10, font="Arial-BoldMT"),
        _word("c", 24, 0, 34, 10, font="Arial"),
    ]
    line = _lines(group_rows(words))[0]
    assert line.bold is True


def _detect(monkeypatch, words, images=(), rects=()):
    page = SimpleNamespace(
        width=600, height=800, images=list(images), curves=[], rects=list(rects), lines=[], chars=[],
        filter=lambda predicate: page,
        extract_words=lambda **kw: [dict(w, chars=[{"confidence": 90}]) for w in words],
    )
    monkeypatch.setattr("docstruct.geometry.detector.find_tables", lambda *args: [])
    return detect_page(page, 0)


def test_ocr_portraits_split_shared_rows_and_keep_the_body(monkeypatch):
    images = [
        dict(object_type="image", x0=x, top=100, x1=x + 80, bottom=200)
        for x in (50, 150)
    ]
    words = [
        _word(text, x, y, x + width, y + 10, font=None)
        for y, text, width in [(205, "Name", 40), (217, "Director", 65)]
        for x in (50, 150)
    ]
    words += [_word("Running prose", 240, y, 490, y + 10, font=None) for y in range(110, 190, 12)]
    proposals = _detect(monkeypatch, words, images)
    captions = [p for p in proposals if p.label == "caption"]
    assert [(p.bbox.x0, p.bbox.x1, p.bbox.y1) for p in captions] == [(50, 115, 227), (150, 215, 227)]
    assert [p.bbox.x0 for p in proposals if p.label == "figure"] == [50, 150]
    assert any(p.label == "text" and p.bbox.x0 == 240 for p in proposals)


def test_chart_title_and_units_stop_before_ticks_and_legend(monkeypatch):
    rects = [
        dict(object_type="rect", x0=50, top=100, x1=300, bottom=300),
        dict(object_type="rect", x0=90, top=160, x1=110, bottom=280),
    ]
    words = [
        _word("Volume", 50, 102, 120, 112, font="Arial-Bold"),
        _word("in thousands", 50, 114, 120, 122, size=8),
        _word("North", 230, 136, 270, 144, size=8),
        _word("100", 60, 140, 80, 148, size=8),
        _word("50", 60, 220, 80, 228, size=8),
    ]
    proposals = _detect(monkeypatch, words, rects=rects)
    assert [(p.label, p.bbox.y0, p.bbox.y1) for p in proposals] == [
        ("caption", 102, 122), ("figure", 100, 300)
    ]


def test_line_kind_header_by_size():
    assert _line_kind(_line(0, 100, size=18.0), body_median=10.0) == "header"
    assert _line_kind(_line(0, 100, size=10.5), body_median=10.0) == "body"


def test_two_line_address_before_full_width_prose():
    lines = _lines([
        [_word("To the members", 50, 80, 130, 90)],
        [_word("of the society:", 50, 92, 120, 102)],
        [_word("This year we opened a new branch.", 50, 112, 340, 122)],
    ])
    blocks = _group_lines_into_blocks(lines, 10, 10)
    assert [(b["kind"], len(b["lines"])) for b in blocks] == [("title", 2), ("body", 1)]
    lines[0].text = "Subject: Biology"
    assert _group_lines_into_blocks(lines, 10, 10)[0]["kind"] == "body"


def test_small_bold_subhead_directly_under_heading():
    lines = _lines([
        [_word("Methods", 50, 80, 110, 91, font="Arial-Bold")],
        [_word("Sample selection", 50, 96, 140, 105, size=9, font="Arial-Semibold")],
        [_word(w, 50 + i * 40, 112, 85 + i * 40, 122) for i, w in enumerate("We drew samples from two sites.".split())],
        [_word("Both were dry.", 50, 126, 130, 136)],
    ])
    blocks = _group_lines_into_blocks(lines, 10, 10)
    assert [b["kind"] for b in blocks] == ["header", "title", "body"]
    assert [l for b in blocks for l in b["lines"]] == lines
    lines[0].bold = False
    assert all(b["kind"] == "body" for b in _group_lines_into_blocks(lines, 10, 10))


def test_indented_title_over_full_line_in_same_face():
    words = "Our team works across several cities.".split()
    rows = [
        [_word("Local Markets", 100, 80, 165, 90)],
        [_word(word, 50 + i * 40, 94, 85 + i * 40, 104) for i, word in enumerate(words)],
    ]
    blocks = _group_lines_into_blocks(_lines(rows), 10, 10)
    assert [b["kind"] for b in blocks] == ["title", "body"]
    for row in rows:
        for word in row:
            word["drawn"] = None
    assert _group_lines_into_blocks(_lines(rows), 10, 10)[0]["kind"] == "body"


def test_full_width_emphasis_runs_into_lowercase_prose():
    words = "Engineering and Design – Our".split()
    lines = _lines([
        [_word(word, 50 + i * 40, 80, 85 + i * 40, 90, font="Arial-Bold") for i, word in enumerate(words)],
        [_word("team is growing quickly.", 50, 92, 240, 102)],
    ])
    block, = _group_lines_into_blocks(lines, 10, 10)
    assert block["kind"] == "body"
    for line in lines:
        line.size = 18
    assert _group_lines_into_blocks(lines, 10, 10)[0]["kind"] == "header"


def test_signature_over_job_title_stays_text():
    lines = _lines([
        [_word("A.B. Smith", 50, 80, 110, 90)],
        [_word("Executive Director and Treasurer", 50, 94, 220, 104)],
    ])
    block, = _group_lines_into_blocks(lines, 10, 10)
    assert block["kind"] == "body"


def test_indented_directory_entries_are_not_sections():
    rows = []
    for i, name in enumerate(["Amy J. Lane", "Robin P. Hill", "Sam D. O'Neil"]):
        y = 80 + i * 32
        rows.extend([
            [_word(name, 50, y, 145, y + 10, font="Arial-Bold")],
            [_word("Managing director", 58, y + 12, 180, y + 22)],
        ])
    assert all(b["kind"] == "body" for b in _group_lines_into_blocks(_lines(rows), 10, 10))


def test_numbered_heading_wraps_in_smaller_bold_type():
    lines = _lines([
        [_word("IV.", 0, 0, 15, 10, font="Arial-Bold"), _word("FLOW THROUGH", 20, 0, 190, 10, font="Arial-Bold")],
        [_word("POROUS MEDIA.", 0, 14, 90, 24, font="Arial-Bold")],
        [_word("We compare the two models.", 0, 40, 200, 52, size=12)],
    ])
    blocks = _group_lines_into_blocks(lines, 12, 12)
    assert [(b["kind"], len(b["lines"])) for b in blocks] == [("title", 2), ("body", 1)]


def test_styled_number_does_not_promote_ocr_or_addresses():
    for marker, drawn in [("3.2.", 0), ("3.2.", None), ("35", 0)]:
        lines = _lines([[
            dict(_word(marker, 0, 0, 20, 10, font="Times-Italic"), drawn=drawn),
            dict(_word("South Avenue", 25, 0, 100, 10, font="Times-Italic"), drawn=drawn),
        ]])
        block, = _group_lines_into_blocks(lines, 12, 12)
        assert block["kind"] == ("title" if marker.endswith(".") and drawn is not None else "body")


def test_prompt_and_contents_entry_are_body_even_in_bold():
    for text in (">>> print(value)", "2. First steps . . . . . 15"):
        lines = _lines([[_word(text, 0, 0, 160, 10, font="Arial-Bold")]])
        block, = _group_lines_into_blocks(lines, 10, 10)
        assert block["kind"] == "body"


def test_printed_band_at_the_edge_is_no_figure_but_a_photo_with_a_title_is():
    def image(top, bottom):
        return {"object_type": "image", "x0": 30, "x1": 580, "top": top, "bottom": bottom}

    def figures(*images):
        page = SimpleNamespace(width=612, height=792, images=list(images), curves=[], rects=[], lines=[])
        words = [_word("Business", 50, 25, 100, 35), _word("Abroad", 50, 200, 100, 210)]
        return [(f.y0, f.y1) for f in _find_figures(page, 0, words, [])]

    assert figures(image(20, 60), image(65, 400)) == [(65, 400)]
    assert figures(image(20, 400)) == [(20, 400)]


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


def _check_caption_link(proposals, text, target):
    blocks = blocks_from_proposals(proposals)
    caption = next(b for b in blocks if b.label == "caption")
    caption.text = text
    for block in blocks:
        block.block_id = block.label
    attach_captions(blocks)
    assert caption.caption_target_id == target


def test_framed_picture_keeps_axis_labels_and_releases_caption(monkeypatch):
    frame = dict(object_type="image", x0=50, top=100, x1=450, bottom=380)
    words = [
        _word("Time (days)", 180, 290, 240, 300),
        _word("Figure", 60, 330, 90, 340),
        _word("3", 93, 330, 98, 340),
        _word("Growth over time.", 102, 330, 200, 340),
    ]
    proposals = _detect(monkeypatch, words, images=[frame])
    assert [(p.label, p.bbox.y0, p.bbox.y1) for p in proposals] == [
        ("caption", 330, 340), ("figure", 100, 330)
    ]
    _check_caption_link(proposals, "Figure 3 Growth over time.", "figure")


def test_small_number_and_larger_description_share_a_caption(monkeypatch):
    frame = dict(object_type="image", x0=50, top=100, x1=450, bottom=380)
    words = [
        _word("FIGURE 3", 60, 330, 90, 336, size=6),
        _word("Growth over time.", 60, 339, 200, 348, size=9),
    ]
    proposals = _detect(monkeypatch, words, images=[frame])
    assert [(p.label, p.bbox.y0, p.bbox.y1) for p in proposals] == [
        ("caption", 330, 348), ("figure", 100, 330)
    ]
    _check_caption_link(proposals, "FIGURE 3\nGrowth over time.", "figure")


def test_table_title_is_separate_but_a_row_with_cells_stays(monkeypatch):
    monkeypatch.setattr("docstruct.geometry.detector.find_text_tables", lambda rows, em: [(0, len(rows) - 1)])
    words = [
        _word("Table 2", 50, 100, 85, 110),
        _word("Overall results.", 89, 100, 165, 110),
        _word("Group", 50, 120, 90, 130),
        _word("Score", 180, 120, 210, 130),
        _word("Control", 50, 140, 90, 150),
        _word("15", 180, 140, 190, 150),
    ]
    proposals = _detect(monkeypatch, words)
    assert [(p.label, p.bbox.y0) for p in proposals] == [("caption", 100), ("table", 120)]
    _check_caption_link(proposals, "Table 2 Overall results.", "table")
    words[1] = _word("Overall results.", 180, 100, 260, 110)
    assert [p.label for p in _detect(monkeypatch, words)] == ["table"]


def test_numbered_prose_at_paragraph_start_is_not_a_caption(monkeypatch):
    for sentence in ("Figure 3 shows growth.", "Table 2 lists results.", "Table2displaysthedata."):
        proposals = _detect(monkeypatch, [_word(sentence, 50, 100, 200, 110)])
        assert all(p.label != "caption" for p in proposals)


def test_caption_pattern_can_be_overridden():
    with config.override(CAPTION_PREFIX_PATTERN=r"^exhibit\s*\d+"):
        assert _is_caption("Exhibit 4 shows revenue")
        assert not _is_caption("Figure 1: results")


def test_lines_read_at_uneven_heights_stay_one_run():
    from docstruct.geometry.detector import _caption_runs

    def page(drawn):
        return [
            dict(_word(text, 0, top, 80, top + height), drawn=drawn, size=height)
            for text, top, height in (("tion for many", 0, 8), ("months, but it", 12, 11), ("fell to the last", 26, 8))
        ]
    assert len(_caption_runs(page(None), 10)) == 1
    assert len(_caption_runs(page(0), 10)) == 2
