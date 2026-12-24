import pytest

from docstruct import config
from docstruct.blocks import blocks_from_proposals, suppress_text_in_tables
from docstruct.schema import Block, ConfidenceBreakdown
from tests.conftest import make_bbox, make_proposal


@pytest.fixture
def label_aware(monkeypatch):
    monkeypatch.setattr(config, "LABEL_AWARE_CONTAINMENT", True)


def _blk(bid, label, box, text, page=0):
    return Block(
        bbox=box,
        label=label,
        confidence=ConfidenceBreakdown(0.0, 0.5),
        page_num=page,
        block_id=bid,
        text=text,
    )


def test_text_inside_covering_table_is_dropped(label_aware):
    table = _blk("t", "table", make_bbox(0, 0, 200, 200), "alpha beta gamma delta")
    inside = _blk("x", "text", make_bbox(10, 10, 90, 90), "alpha beta gamma")
    kept = {b.block_id for b in suppress_text_in_tables([table, inside])}
    assert kept == {"t"}


def test_text_not_covered_by_table_is_kept(label_aware):
    table = _blk("t", "table", make_bbox(0, 0, 200, 200), "unrelated cells here")
    inside = _blk("x", "text", make_bbox(10, 10, 90, 90), "completely different words entirely")
    kept = {b.block_id for b in suppress_text_in_tables([table, inside])}
    assert kept == {"t", "x"}


def test_text_outside_table_is_kept(label_aware):
    table = _blk("t", "table", make_bbox(0, 0, 100, 100), "alpha beta gamma")
    outside = _blk("x", "text", make_bbox(300, 300, 400, 400), "alpha beta gamma")
    kept = {b.block_id for b in suppress_text_in_tables([table, outside])}
    assert kept == {"t", "x"}


def test_default_off_is_noop():
    table = _blk("t", "table", make_bbox(0, 0, 200, 200), "alpha beta gamma")
    inside = _blk("x", "text", make_bbox(10, 10, 90, 90), "alpha beta gamma")
    assert len(suppress_text_in_tables([table, inside])) == 2


def test_overlapping_proposals_keep_the_most_confident():
    blocks = blocks_from_proposals([
        make_proposal("figure", 0.60, make_bbox(0, 0, 100, 100), "g0"),
        make_proposal("table", 0.80, make_bbox(2, 2, 98, 98), "g1"),
        make_proposal("text", 0.70, make_bbox(300, 300, 400, 400), "g2"),
        make_proposal("caption", 0.70, make_bbox(300, 500, 400, 530), "g3"),
    ])
    # confidence order, ties in detection order
    assert [b.label for b in blocks] == ["table", "text", "caption"]
    assert [b.confidence.final for b in blocks] == [0.48, 0.42, 0.42]


def test_nested_proposal_below_iou_threshold_is_kept():
    blocks = blocks_from_proposals([
        make_proposal("table", 0.80, make_bbox(0, 0, 200, 200), "g0"),
        make_proposal("text", 0.70, make_bbox(10, 10, 60, 30), "g1"),
    ])
    assert len(blocks) == 2


def test_text_is_never_dropped_for_overlapping_a_table():
    """Losing the block would lose the footnotes that share it with table lines."""
    blocks = blocks_from_proposals([
        make_proposal("table", 0.80, make_bbox(0, 0, 200, 200), "g0"),
        make_proposal("text", 0.70, make_bbox(0, 20, 200, 260), "g1"),
    ])
    assert [b.label for b in blocks] == ["table", "text"]


def test_text_is_not_dropped_for_a_table_on_another_page(label_aware):
    table = _blk("t", "table", make_bbox(0, 0, 200, 200), "alpha beta gamma delta")
    later = _blk("x", "text", make_bbox(10, 10, 90, 90), "alpha beta gamma", page=1)
    assert suppress_text_in_tables([table, later]) == [table, later]
