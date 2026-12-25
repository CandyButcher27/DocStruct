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
