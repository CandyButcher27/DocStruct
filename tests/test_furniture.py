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


def test_numbered_first_line_is_split_from_body(strip_on):
    block = _blk("joined", "Second World Congress of Nonlinear Analysts 5401\nFirst body line\nSecond body line", 30, 0)
    block.bbox = make_bbox(50, 30, 550, 90)
    block.font_size, block.reading_order = 9.0, 4
    blocks = [block]

    result = mark_page_furniture(blocks)

    assert [(b.text, b.label) for b in result] == [
        ("Second World Congress of Nonlinear Analysts 5401", "furniture"),
        ("First body line\nSecond body line", "text"),
    ]
    assert result[0].bbox.y1 == result[1].bbox.y0
    assert len({b.block_id for b in result}) == 2
    assert sum(len(b.text.split()) for b in result) == len(block.text.split())
    assert [b.reading_order for b in result] == [0, 1]
    assert all(b.page_num == block.page_num and b.font_size == block.font_size for b in result)


def test_numbered_last_line_is_split_from_body(strip_on):
    block = _blk("joined", "First body line\nSecond body line\nJ. Smith et al. 5401", 710, 0)
    block.bbox = make_bbox(50, 710, 550, 770)

    result = mark_page_furniture([block])

    assert [(b.text, b.label) for b in result] == [
        ("First body line\nSecond body line", "text"),
        ("J. Smith et al. 5401", "furniture"),
    ]
    assert result[0].bbox.y1 == result[1].bbox.y0
    assert sum(len(b.text.split()) for b in result) == len(block.text.split())


def test_long_numbered_margin_line_is_furniture(strip_on):
    header = _blk("header", "69434 Federal Register Vol 81 No 194 Thursday October 6 2016 Rules and Regulations", 20, 0)
    body = _blk("body", "Ordinary body content", 150, 0)

    result = mark_page_furniture([header, body])

    assert result[0].label == "furniture"
    assert result[1].label == "text"


def test_real_title_at_page_edge_stays(strip_on):
    title = _blk("title", "Putting It All Together", 20, 0)
    title.bbox = make_bbox(50, 20, 550, 42)
    body = _blk("body", "Ordinary body content", 150, 0)

    assert all(b.label == "text" for b in mark_page_furniture([title, body]))


def test_three_page_document_does_not_split_joined_line(strip_on):
    blocks = []
    for page in range(3):
        block = _blk(f"joined{page}", f"Running header {page + 1}\nBody on page {page}", 20, page)
        block.bbox = make_bbox(50, 20, 550, 60)
        blocks.append(block)

    result = mark_page_furniture(blocks)

    assert len(result) == 3
    assert [(b.text, b.label, b.block_id, b.reading_order) for b in result] == [
        (b.text, b.label, b.block_id, b.reading_order) for b in blocks
    ]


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
