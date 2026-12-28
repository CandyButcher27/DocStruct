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


def _mark(kind, x, y, right, bottom):
    return dict(object_type=kind, x0=x, top=y, x1=right, bottom=bottom)


def test_header_box_and_rule_leave_the_picture_bounds():
    page = SimpleNamespace(
        width=610, height=800, images=[_mark("image", 50, 60, 290, 230)],
        curves=[_mark("curve", 50, 48, 555, 51)],
        rects=[_mark("rect", 50, 38, 110, 52)], lines=[],
    )
    figure, = _find_figures(page, 0, [_word("Article", 60, 40, 95, 50)], [])
    assert (figure.x0, figure.y0, figure.x1, figure.y1) == (50, 60, 290, 230)


def test_dotted_rule_and_printed_page_number_do_not_extend_picture():
    dots = [_mark("curve", 475, y, 476, y + 1) for y in range(65, 307, 2) if y != 101]
    page = SimpleNamespace(
        width=522, height=756, images=[_mark("image", 60, 45, 466, 145)],
        curves=dots, rects=[_mark("rect", 473, 42, 490, 54)], lines=[],
    )
    figure, = _find_figures(page, 0, [_word("6", 479, 43, 485, 53)], [])
    assert (figure.x1, figure.y0, figure.y1) == (466, 45, 145)


def test_unprinted_shapes_and_sparse_marks_at_the_margin_stay_in_plot():
    page = SimpleNamespace(
        width=610, height=800, images=[_mark("image", 60, 60, 295, 300)],
        curves=[_mark("curve", 52, y, 53, y + 1) for y in (70, 305)],
        rects=[_mark("rect", 90, 47, 130, 53)], lines=[],
    )
    figure, = _find_figures(page, 0, [], [])
    assert (figure.x0, figure.y0, figure.y1) == (52, 47, 306)


def test_small_panels_need_one_shared_caption():
    page = SimpleNamespace(
        width=610, height=800, images=[_mark("image", x, 100, x + 100, 180) for x in (60, 190)],
        curves=[], rects=[], lines=[],
    )
    words = [_word("Figure2.", 60, 200, 100, 210)]
    figure, = _find_figures(page, 0, words, [])
    assert (figure.x0, figure.x1) == (60, 290)
    assert not _find_figures(page, 0, words + [_word("Figure3.", 190, 200, 230, 210)], [])
    prose = [_word("text", x, 125, x + 15, 135) for x in range(70, 260, 20)]
    assert not _find_figures(page, 0, words + prose, [])
    for prefix in ("Fig.", "Figure"):
        caption = [_word(prefix, 60, 200, 90, 210), _word("3", 94, 200, 100, 210)]
        assert len(_find_figures(page, 0, caption, [])) == 1


def test_header_strip_work():
    from docstruct.geometry.detector import _picture_marks

    class Strip(dict):
        reads = 0

        def __getitem__(self, key):
            Strip.reads += 1
            return super().__getitem__(key)

    page = SimpleNamespace(width=600, height=800)
    strips = [Strip(_mark("rect", x / 1000, 10, 50 + x / 1000, 20)) for x in range(256)]
    assert not list(_picture_marks(strips, [_word("Title", 10, 11, 40, 19)], page))
    assert Strip.reads < 50 * len(strips)
    marks = [_mark("rect", 70, y, 90, y + 10) for y in range(200, 456)]
    assert list(_picture_marks(strips + marks, [_word("Title", 10, 11, 40, 19)], page)) == marks
    assert Strip.reads < 100 * len(strips)


def test_form_boxes_need_caption_at_line_start(tmp_path):
    import docstruct
    from tests.raw_pdf import text, write_pdf

    boxes = b"60 520 100 80 re S 190 525 100 75 re S\n" + text(70, 560, "Signature") + text(200, 560, "Date")
    for sentence in ("Enter the figure below.", "See Figure 3 below."):
        page = b"/MediaBox[0 0 600 800]", boxes + text(60, 500, sentence)
        doc = docstruct.parse(write_pdf(tmp_path / "form.pdf", [page]))
        assert not any(b.label == "figure" for b in doc.blocks)
        assert "Signature" in doc.markdown and "Date" in doc.markdown



def test_numeric_prose_below_picture_is_not_an_axis():
    page = SimpleNamespace(
        width=610, height=800, images=[_mark("image", 60, 60, 295, 300)],
        curves=[], rects=[], lines=[],
    )
    sentence = "In 2021 and 2022 counts reached 23 25 27 30".split()
    words = [_word(text, x, 305, x + 20, 315) for x, text in zip(range(60, 295, 23), sentence)]
    figure, = _find_figures(page, 0, words, [])
    assert figure.y1 == 300


def test_rules_do_not_join_a_picture_to_the_other_column():
    page = SimpleNamespace(
        width=610, height=800, images=[_mark("image", 70, 530, 295, 700)],
        curves=[], rects=[], lines=[_mark("line", 50, 525, 555, 525), _mark("line", 300, 80, 300, 710)],
    )
    words = [_word("word", x, 560, x + 20, 570) for x in range(320, 530, 25)]
    figure, = _find_figures(page, 0, words, [])
    assert (figure.x0, figure.y0, figure.x1, figure.y1) == (70, 530, 295, 700)


def test_dense_plot_includes_axis_labels():
    curves = [_mark("curve", x, y, x + 2, y + 2) for x in range(100, 300, 2) for y in range(100, 340, 2)]
    page = SimpleNamespace(width=610, height=800, images=[], curves=curves, rects=[], lines=[])
    words = [_word(str(x), x, 345, x + 15, 355) for x in (110, 190, 270)]
    words.append(_word("A", 110, 110, 120, 120))
    figure, = _find_figures(page, 0, words, [])
    assert (figure.x0, figure.y0, figure.x1, figure.y1) == (100, 100, 300, 355)


def test_dense_shaded_rows_are_not_a_figure():
    rects = [_mark("rect", x, y, x + 2, y + 10) for x in range(50, 450, 2) for y in range(100, 460, 12)]
    page = SimpleNamespace(width=610, height=800, images=[], curves=[], rects=rects, lines=[])
    words = [_word("12", x, y, x + 12, y + 10) for x in (60, 260) for y in range(100, 460, 12)]
    assert not _find_figures(page, 0, words, [])


def test_cluster_graphics_merges_overlap_and_keeps_separate():
    boxes = [
        (0, 0, 50, 50),
        (40, 40, 90, 90),     # overlaps first
        (300, 300, 350, 350), # separate
    ]
    clusters = _cluster_graphics(boxes, gap=5.0)
    assert len(clusters) == 2


def test_cluster_graphics_preserves_extents_and_bounds_work():
    boxes = [(1, 2, 3, 4), (5, 4, 25, 6), (34, 0, 36, 10)]
    assert _cluster_graphics(boxes * 33_333 + boxes[:1], 10) == [(1, 0, 36, 10)]
    with config.override(FIGURE_CLUSTER_MAX_PRIMITIVES=2):
        assert not _cluster_graphics(boxes, 10)
    with config.override(FIGURE_CLUSTER_MAX_CELLS=1):
        assert not _cluster_graphics(boxes, 10)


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
