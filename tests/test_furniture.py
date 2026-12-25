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


def test_long_publication_line_is_furniture_on_two_pages(strip_on):
    blocks = []
    for page, (margin_y, body_y) in enumerate(((25, 100), (765, 660))):
        publication = f"{12501 + page} Research Bulletin | Volume 12 | Monday, March 18, 2024 | Reports and Notices"
        blocks.extend([
            _blk(f"margin{page}", publication, margin_y, page),
            _blk(f"body{page}", "The project is described in detail below.", body_y, page),
        ])
    assert [b.label for b in mark_page_furniture(blocks)] == ["furniture", "text"] * 2


@pytest.mark.parametrize("text, y0, y1", [
    ("Field Notes | Volume 12 | Monday, March 18, 2024", 30, 45),
    ("Field Notes March 18, 2024\n41", 60, 84),
    ("Technical Bulletin\nField Notes", 20, 40),
])
def test_publication_line_above_a_table_without_body_text(strip_on, text, y0, y1):
    top = _blk("top", text, y0, 0)
    top.bbox.y1 = y1
    table = _blk("table", "Year Total\n2023 10\n2024 11", 100, 0)
    table.label = "table"
    table.bbox.y1 = 200

    assert [b.label for b in mark_page_furniture([top, table])] == ["furniture", "table"]


def test_slightly_taller_running_header_is_furniture(strip_on):
    top = _blk("top", "Notes from the Field", 30, 0)
    top.bbox.y1 = 48
    body = _blk("body", "The project is described in detail below.", 100, 0)

    assert [b.label for b in mark_page_furniture([top, body])] == ["furniture", "text"]


def test_page_number_sharing_a_row_with_running_text(strip_on):
    left = _blk("left", "Research Bulletin | March 18, 2024", 28, 0)
    left.bbox.x1 = 260
    right = _blk("right", "Research 33", 30, 0)
    right.bbox.x0 = 460
    body = _blk("body", "The project is described in detail below.", 90, 0)

    assert [b.label for b in mark_page_furniture([left, right, body])] == ["furniture", "furniture", "text"]


def test_long_running_line_with_a_date_can_have_a_small_gap(strip_on):
    running = _blk("top", "Technical Bulletin | Volume 2 | Monday, March 18, 2024 | Field Observations", 40, 0)
    body = _blk("body", "The project is described in detail below.", 64, 0)
    body.bbox.y1 = 200
    body.text += "\nSeveral lines of content."

    assert [b.label for b in mark_page_furniture([running, body])] == ["furniture", "text"]


def test_large_title_and_long_paragraph_at_page_edges_are_kept(strip_on):
    title = _blk("title", "Investigating Patterns in Coastal Erosion", 22, 0)
    title.label = "header"
    title.bbox.y1 = 57
    paragraph = _blk("paragraph", "Our results indicate that coastal erosion follows a gradual pattern across the whole region.", 760, 0)
    body = _blk("body", "The project is described in detail below.", 100, 0)

    assert [b.label for b in mark_page_furniture([title, body, paragraph])] == ["header", "text", "text"]


def test_long_title_ending_in_a_date_is_kept(strip_on):
    title = _blk("title", "Summary of the Quarterly Review of Coastal Erosion in North County on March 18, 2024", 30, 0)
    body = _blk("body", "The project is described in detail below.", 100, 0)

    assert [b.label for b in mark_page_furniture([title, body])] == ["text", "text"]


def test_page_number_alone_does_not_make_a_title_furniture(strip_on):
    title = _blk("title", "Field Notes March 18, 2024", 30, 0)
    number = _blk("number", "3", 780, 0)

    assert [b.label for b in mark_page_furniture([title, number])] == ["text", "furniture"]


def test_three_pages_keep_short_document_candidates_and_mark_repeats(strip_on):
    blocks = []
    for page, season in enumerate(("Spring", "Summer", "Fall")):
        publication = f"Research Bulletin | Volume 12 | Monday, March 18, 2024 | Reports and Notices | {season}"
        blocks.extend([
            _blk(f"top{page}", publication, 25, page),
            _blk(f"body{page}", "The project is described in detail below.", 100, page),
            _blk(f"foot{page}", f"Research Bulletin {page + 1}", 780, page),
        ])
    assert [b.label for b in mark_page_furniture(blocks)] == ["text", "text", "furniture"] * 3


def test_blank_pages_count_toward_the_short_document_cutoff(strip_on):
    top = _blk("top", "Research Bulletin | Volume 12 | Monday, March 18, 2024 | Reports and Notices", 25, 0)
    body = _blk("body", "The project is described in detail below.", 100, 0)

    assert [b.label for b in mark_page_furniture([top, body], page_count=3)] == ["text", "text"]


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
