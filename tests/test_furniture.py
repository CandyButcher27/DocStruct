import pytest

from docstruct import config
from docstruct.extraction.furniture import _normalize, mark_page_furniture
from docstruct.schema import Block, ConfidenceBreakdown
from tests.conftest import make_bbox


@pytest.fixture
def strip_on(monkeypatch):
    monkeypatch.setattr(config, "STRIP_PAGE_FURNITURE", True)
    monkeypatch.setattr(config, "FURNITURE_MIN_PAGES", 3)


def _blk(bid, text, y0, page):
    return Block(
        bbox=make_bbox(50, y0, 550, y0 + 15),
        label="text",
        confidence=ConfidenceBreakdown(0.0, 0.5),
        page_num=page,
        block_id=bid,
        text=text,
    )


def test_normalize_maps_digits_to_hash():
    assert _normalize("Page 14 of 20") == "page # of #"


@pytest.mark.parametrize("text", ["8 | 2 0 2 2 A N N U A L R E P O R T", "8\nS e a , I n c .", "8 Sea, Ltd."])
def test_report_imprint_in_small_type(strip_on, text):
    line = _blk("a", text, 760, 0)
    mark_page_furniture([line])
    assert line.label == "furniture"


def test_small_running_line_over_photo_without_body_size(strip_on):
    top = _blk("a", "travel / city guide", 20, 0)
    top.bbox.y1 = 27
    photo = _blk("b", "", 55, 0)
    photo.label = "figure"
    photo.bbox.y1 = 500
    mark_page_furniture([top, photo])
    assert top.label == "furniture"


def test_navigation_links_in_margin(strip_on):
    nav = _blk("a", "Contents   Previous page   Next page", 760, 0)
    nav.label = "header"
    mark_page_furniture([nav])
    assert nav.label == "furniture"


def test_margin_strip_preserves_captioned_graphic(strip_on):
    strip = _blk("strip", "News   Markets   People", 20, 0)
    chart = _blk("plot", "Sales   Costs   Profit", 20, 1)
    strip.label = chart.label = "figure"
    caption = _blk("caption", "Figure 1. Results", 85, 1)
    caption.label, caption.caption_target_id = "caption", "plot"
    mark_page_furniture([strip, chart, caption])
    assert (strip.label, chart.label) == ("furniture", "figure")


def test_repeated_footer_across_pages_is_dropped(strip_on):
    blocks = []
    for page in range(3):
        blocks.append(_blk(f"body{page}", f"real content about topic {chr(88 + page)}", 100, page))
        blocks.append(_blk(f"foot{page}", f"J. Smith et al.  {page + 1}", 780, page))
    kept = {b.block_id for b in mark_page_furniture(blocks) if b.label != "furniture"}
    assert all(f"body{p}" in kept for p in range(3))
    assert not any(f"foot{p}" in kept for p in range(3))


def test_content_appearing_on_few_pages_is_kept(strip_on):
    blocks = [
        _blk("a", "unique footer", 780, 0),
        _blk("b", "another footer", 780, 1),
        _blk("body", "content", 100, 0),
        _blk("c", "a third page", 100, 2),
    ]
    kept = {b.block_id for b in mark_page_furniture(blocks) if b.label != "furniture"}
    assert kept == {"a", "b", "body", "c"}


def test_page_number_and_small_print_of_a_lone_page(strip_on):
    blocks = [_blk("number", "Page 3 of 9", 20, 0), _blk("foot", "Confidential draft", 780, 0),
              _blk("near", "last line of the text", 730, 0), _blk("body", "content", 715, 0)]
    kept = {b.block_id for b in mark_page_furniture(blocks) if b.label != "furniture"}
    assert kept == {"near", "body"}


def test_off_changes_nothing(monkeypatch):
    monkeypatch.setattr(config, "STRIP_PAGE_FURNITURE", False)
    blocks = [_blk(f"f{p}", "same footer 1", 780, p) for p in range(5)]
    assert all(b.label == "text" for b in mark_page_furniture(blocks))


def test_journal_line_with_the_page_number(strip_on):
    blocks = [_blk("top", "J. Smith et al. / Sensors 105 (2005) 341", 60, 0), _blk("body", "content", 78, 0),
              _blk("end", "sales rose in 2024", 700, 0)]
    kept = {b.block_id for b in mark_page_furniture(blocks) if b.label != "furniture"}
    assert kept == {"body", "end"}


def test_running_header_stands_once_in_a_chunk_and_page_numbers_do_not():
    from docstruct.chunking.assembler import build_chunks

    blocks = []
    for page in range(3):
        for text, y0, label in (("Annual Report Chapter One", 20, "furniture"), (f"Body of page {page}.", 100, "text"),
                                (f"Page {page + 1}", 780, "furniture")):
            block = _blk(f"b{len(blocks)}", text, y0, page)
            block.label, block.reading_order = label, len(blocks)
            blocks.append(block)
    chunk, = build_chunks(blocks)
    assert chunk.content.splitlines() == [
        "Annual Report Chapter One", "Body of page 0.", "Body of page 1.", "Body of page 2."]


@pytest.mark.parametrize("line", [
    "12458 Bulletin of the Society for Economic Research / Vol. 4, No. 2 / May 2021",
    "Bulletin of the Society for Economic Research / Vol. 4, No. 2 / May 2021 12458",
    "Markets 38",
])
def test_numbered_margin_without_body_text(strip_on, line):
    top = _blk("top", line, 25, 0)
    assert mark_page_furniture([top])[0].label == "furniture"


@pytest.mark.parametrize("top,size,read,label", [
    (50, 11, (), "header"), (20, 15, (), "header"), (20, 11, (), "furniture"), (50, 11, (0,), "furniture"),
])
def test_unnumbered_page_title_above_body(strip_on, top, size, read, label):
    title = _blk("a", "Regional Review", top, 0)
    title.label, title.font_size = "header", size
    title.bbox.y1 = top + size
    mark_page_furniture([title, _blk("body", "Content", 120, 0)], read_pages=read)
    assert title.label == label


def test_tall_dated_running_header_but_not_a_title(strip_on):
    running = _blk("run", "74 Regional affairs News and Analysis May 10th 2021", 20, 0)
    title = _blk("title", "A New Approach to Economics", 20, 1)
    for block in (running, title):
        block.label = "header"
        block.bbox.y1 = 40
    body = [_blk(f"body{p}", "Main content", 110, p) for p in range(2)]
    mark_page_furniture([running, title, *body])
    assert running.label == "furniture"
    assert title.label == "header"


def test_small_long_running_line_with_a_gap(strip_on):
    top = _blk("run", "Reports from the annual meeting of the society for coastal research", 20, 0)
    mark_page_furniture([top, _blk("body", "Main content", 110, 0)])
    assert top.label == "furniture"


def test_joined_running_lines_preserve_blocks_and_order(strip_on):
    from docstruct.chunking.assembler import build_chunks
    from docstruct.chunking.hierarchy_builder import assign_header_levels

    top = _blk("a", "Research in Coastal Ecology 5401\nThe first line of the paper\ncontinues here.", 45, 0)
    top.bbox.y1 = 90
    title = _blk("title", "Results", 120, 0)
    title.label = "header"
    caption = _blk("cap", "Table 1. Counts", 170, 0)
    caption.label, caption.caption_target_id = "caption", "tab"
    table = _blk("tab", "Total\n23", 200, 0)
    table.label = "table"
    end = _blk("b", "Final words of the article.\n42", 740, 1)
    end.bbox.y1 = 770
    for i, block in enumerate([top, title, caption, table, end]):
        block.reading_order, block.font_size = i, 11
    result = mark_page_furniture([table, end, top, title, caption])
    ordered = sorted(result, key=lambda b: b.reading_order)
    assert [b.reading_order for b in ordered] == list(range(7))
    head, body, heading, cap, tab, tail, foot = ordered
    assert len({b.block_id for b in result}) == 7
    assert [b.block_id for b in ordered[1:-1]] == ["a", "title", "cap", "tab", "b"]
    assert cap.caption_target_id == tab.block_id
    assert all(b.font_size == 11 for b in result)
    assert [b.page_num for b in ordered] == [0] * 5 + [1, 1]
    assert [b.label for b in ordered] == ["furniture", "text", "header", "caption", "table", "text", "furniture"]
    assert head.bbox == make_bbox(50, 45, 550, 60)
    assert body.bbox == make_bbox(50, 60, 550, 90)
    assert tail.bbox == make_bbox(50, 740, 550, 755)
    assert foot.bbox == make_bbox(50, 755, 550, 770)
    assert (head.text, body.text) == ("Research in Coastal Ecology 5401", "The first line of the paper\ncontinues here.")
    assert (tail.text, foot.text) == ("Final words of the article.", "42")
    levels = assign_header_levels(result)
    assert levels == {heading.block_id: 1}
    chunks = build_chunks(result, levels)
    assert any("Table 1. Counts" in c.content and "Total" in c.content for c in chunks)
    assert all("42" not in c.content for c in chunks)


def test_edge_paragraph_ending_in_a_year_is_intact(strip_on):
    text = "The survey started in 2021\nand ran through the next year.\nAnother study followed."
    body = _blk("body", text, 55, 0)
    body.bbox.y1 = 100
    assert mark_page_furniture([body]) == [body]
    assert (body.label, body.text) == ("text", text)


def test_three_pages_leave_joined_and_long_lines_alone(strip_on):
    joined = _blk("a", "Regional Studies 75\nThe first line\nand the rest.", 50, 0)
    joined.bbox.y1 = 95
    long = _blk("b", "Reports from the annual meeting of the society for coastal research", 20, 1)
    blocks = [joined, long, _blk("c", "Main content", 110, 2)]
    before = [(b.block_id, b.text, b.reading_order, b.label) for b in blocks]
    assert [(b.block_id, b.text, b.reading_order, b.label) for b in mark_page_furniture(blocks)] == before


@pytest.mark.parametrize("line", [
    "Physical Review (2018) 56:221",
    "DOI 10.1234/abc",
    "Technical Conference on Coastal Science (TCCS-24)\nSelected papers",
    "AB 00-HK-30\nMAINTENANCE MANUAL",
    "AB 2022/1234 Feb. 14, 2022\n34",
])
def test_publication_details_in_margin(strip_on, line):
    top = _blk("a", line, 42, 0)
    top.bbox.y1 = 42 + 15 * len(line.splitlines())
    assert mark_page_furniture([top])[0].label == "furniture"


def test_outer_numbered_line_just_beyond_the_margin(strip_on):
    top = _blk("a", "THE ART OF NAVIGATION 7", 91, 0)
    top.label = "header"
    assert mark_page_furniture([top, _blk("body", "Content", 130, 0)])[0].label == "furniture"


def test_keep_equation_references_and_dated_title(strip_on):
    title = _blk("title", "Annual competition for young scientists\nMonday, May 6, 2024", 25, 0)
    title.bbox.y1 = 55
    text = _blk("text", "Plug the expressions (4) and (6) into equation (7) to obtain the result.", 60, 0)
    blocks = [title, text, _blk("body", "Main content", 120, 0)]
    assert all(b.label == "text" for b in mark_page_furniture(blocks))


def test_split_both_edges_keeps_note_position_and_unique_ids(strip_on):
    joined = _blk("a", "Reports on Technology 18\nBody\nPage 18", 40, 0)
    joined.bbox.y1 = 760
    note = _blk("note", "Comments", 800, 0)
    following = _blk("a_top", "Next page", 140, 1)
    joined.reading_order, note.reading_order, following.reading_order = 0, 1, 2
    blocks = mark_page_furniture([joined, following], notes=[note])
    assert [b.reading_order for b in blocks] == [0, 1, 2, 4]
    assert note.reading_order == 3
    assert len({b.block_id for b in blocks}) == 4
    assert [b.text for b in blocks] == ["Reports on Technology 18", "Body", "Page 18", "Next page"]


def test_blank_pages_count_toward_repetition_threshold(strip_on):
    joined = _blk("a", "Reports on Technology 18\nBody\ncontinued", 55, 0)
    joined.bbox.y1 = 100
    assert mark_page_furniture([joined], page_count=3) == [joined]


def test_margin_rules_apply_to_remainder_after_split(strip_on):
    blocks = mark_page_furniture([_blk("a", "Journal 12\n42", 20, 0)])
    assert [(b.text, b.label) for b in blocks] == [("Journal 12", "furniture"), ("42", "furniture")]


def test_wrapped_footer_joined_to_page_number(strip_on):
    footer = _blk("a", "Year\nIn\nReview\n42", 740, 0)
    footer.bbox.y1 = 786
    parts = mark_page_furniture([footer])
    assert [(b.text, b.label) for b in parts] == [("Year\nIn\nReview", "furniture"), ("42", "furniture")]


def test_split_omits_blank_body(strip_on):
    joined = _blk("a", "Page 1\n\nPage 2", 20, 0)
    joined.bbox.y1 = 780
    blocks = mark_page_furniture([joined])
    assert [(b.text, b.label) for b in blocks] == [("Page 1", "furniture"), ("Page 2", "furniture")]


def test_split_keeps_metadata_only_on_body(strip_on):
    joined = _blk("a", "Journal 12\nBody text.\nPage 12", 20, 0)
    joined.bbox.y1 = 780
    joined.caption_target_id, joined.parts, joined.table_data = "tab", [{"page": 0}], [["Total"]]
    top, body, bottom = mark_page_furniture([joined])
    assert (body.caption_target_id, body.parts, body.table_data) == ("tab", joined.parts, joined.table_data)
    for edge in (top, bottom):
        assert (edge.caption_target_id, edge.parts, edge.table_data) == (None, None, None)


@pytest.mark.parametrize("text", [
    "25 Countries signed the treaty.",
    "In 2021, GDP grew by 3%.",
    "(COVID-19) reshaped work.",
    "25 Countries signed the treaty?",
    "25 Countries signed the treaty!",
    "25 Countries signed the treaty.\nAnother line",
    "12 Members shall be elected\nby the assembly for a term of four years.",
])
def test_margin_sentence_stays_intact(strip_on, text):
    block = _blk("a", text, 20, 0)
    blocks = mark_page_furniture([block, _blk("body", "Main content", 120, 0)])
    assert [(b.text, b.label) for b in blocks] == [(text, "text"), ("Main content", "text")]


@pytest.mark.parametrize("line", [
    "44 Smith et al.", "44 Verlag Co.", "44 Vol. 3, No.", "50 Years of Innovation",
    "Research Symposium ABC '23, June 3-5, 2023, Rome, Italy.",
])
def test_numbered_running_lines_and_abbreviations(strip_on, line):
    assert mark_page_furniture([_blk("a", line, 20, 0)])[0].label == "furniture"


@pytest.mark.parametrize("text, y0", [
    ("Impact of (COVID-19) on trade", 100),
    ("10-12 percent growth in exports", 100),
    ("25 Employees joined Acme Inc.", 40),
])
def test_text_that_only_resembles_a_running_line_stays(text, y0):
    line = _blk("a", text, y0, 0)
    blocks = mark_page_furniture([line, _blk("b", "Body text of the page.", 300, 0)], page_count=1)
    assert next(b for b in blocks if b.block_id == "a").label == "text"


@pytest.mark.parametrize("text, label", [
    ("Section 7 p21 Advanced Mathematics\nCopyright 2011 by J. Doe & Sons. All rights reserved.", "furniture"),
    ("The 12 cases on copyright of 2011 were\nall settled out of court.", "text"),
])
def test_copyright_line_at_the_foot(strip_on, text, label):
    blocks = mark_page_furniture([_blk("a", "The text of the page.", 300, 0), _blk("b", text, 770, 0)])
    assert blocks[-1].label == label


def test_line_on_most_pages_is_a_running_header_at_any_size(strip_on):
    # The body text left outside the tables is small print, so the header is not small beside it.
    blocks = []
    for page in range(6):
        header, body = _blk(f"h{page}", "Green Bond Framework", 20, page), _blk(f"b{page}", "small print", 400, page)
        header.bbox.y1, body.bbox.y1 = 32, 406
        blocks += [header, body]
    title = _blk("t", "Use of Proceeds", 45, 2)
    mark_page_furniture([*blocks, title])
    assert {b.label for b in blocks if b.block_id.startswith("h")} == {"furniture"}
    assert title.label == "text"
