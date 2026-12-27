from docstruct.schema import Block, ConfidenceBreakdown
from docstruct.reading_order import assign_reading_order, attach_captions, sort_reading_order
from tests.conftest import make_bbox


def _block(bid, label, box, order=-1):
    return Block(
        bbox=box,
        label=label,
        confidence=ConfidenceBreakdown(0.0, 0.5),
        page_num=0,
        block_id=bid,
        reading_order=order,
    )


def _ids(blocks):
    return [blocks[i].block_id for i in sort_reading_order(blocks)]


def test_text_keeps_the_order_the_detector_gave_it():
    blocks = [
        _block("R", "text", make_bbox(310, 100, 550, 400), 2),
        _block("title", "header", make_bbox(50, 40, 550, 80), 0),
        _block("L", "text", make_bbox(50, 100, 290, 400), 1),
    ]
    assert _ids(blocks) == ["title", "L", "R"]


def test_figure_follows_the_text_above_it_in_its_column():
    blocks = [
        _block("L1", "text", make_bbox(50, 100, 290, 200), 0),
        _block("L2", "text", make_bbox(50, 400, 290, 500), 1),
        _block("R1", "text", make_bbox(310, 100, 550, 200), 2),
        _block("R2", "text", make_bbox(310, 400, 550, 500), 3),
        _block("figR", "figure", make_bbox(310, 210, 550, 390)),
        _block("figL", "figure", make_bbox(50, 210, 290, 390)),
    ]
    assert _ids(blocks) == ["L1", "figL", "L2", "R1", "figR", "R2"]


def test_figure_opening_the_right_column_is_not_read_after_the_title():
    blocks = [
        _block("title", "header", make_bbox(50, 40, 550, 80), 0),
        _block("L1", "text", make_bbox(50, 100, 290, 500), 1),
        _block("R1", "text", make_bbox(310, 300, 550, 500), 2),
        _block("fig", "figure", make_bbox(310, 100, 550, 290)),
    ]
    assert _ids(blocks) == ["title", "L1", "fig", "R1"]


def test_page_without_text_orders_figures_top_to_bottom():
    blocks = [
        _block("low", "figure", make_bbox(50, 400, 250, 450)),
        _block("top", "table", make_bbox(50, 20, 250, 45)),
    ]
    assert _ids(blocks) == ["top", "low"]


def test_caption_attaches_one_directionally_to_figure_below():
    figure = _block("fig0", "figure", make_bbox(300, 100, 500, 300))
    caption = _block("cap0", "caption", make_bbox(300, 305, 500, 330), 0)
    assign_reading_order([figure, caption], page_width=600)
    attach_captions([figure, caption])
    assert caption.caption_target_id == "fig0"
    # one-directional: figure carries no back-reference field set
    assert figure.caption_target_id is None


def test_caption_too_far_not_attached():
    figure = _block("fig0", "figure", make_bbox(0, 0, 30, 30))
    caption = _block("cap0", "caption", make_bbox(560, 770, 590, 790), 0)
    assign_reading_order([figure, caption], page_width=600)
    attach_captions([figure, caption])
    assert caption.caption_target_id is None


def test_captions_above_and_beside_choose_the_aligned_picture():
    left = _block("left", "figure", make_bbox(50, 100, 145, 250))
    right = _block("right", "figure", make_bbox(155, 100, 250, 250))
    above = _block("above", "caption", make_bbox(140, 80, 245, 95))
    beside = _block("beside", "caption", make_bbox(255, 150, 315, 180))
    attach_captions([left, right, above, beside])
    assert above.caption_target_id == "right"
    assert beside.caption_target_id == "right"


def test_reading_order_assigned_sequentially():
    blocks = [
        _block("a", "text", make_bbox(50, 300, 250, 350), 7),
        _block("b", "text", make_bbox(50, 50, 250, 100), 3),
    ]
    assign_reading_order(blocks, page_width=600)
    assert [b.reading_order for b in blocks] == [1, 0]


def test_numbered_captions_do_not_compete_for_the_same_figure():
    top = _block("top", "figure", make_bbox(50, 100, 300, 200))
    bottom = _block("bottom", "figure", make_bbox(50, 224, 300, 350))
    first = _block("a", "caption", make_bbox(50, 210, 300, 220))
    last = _block("b", "caption", make_bbox(50, 360, 300, 370))
    first.text = "Figure 1. Before"
    last.text = "Figure 2. After"
    attach_captions([first, last, top, bottom])
    assert (first.caption_target_id, last.caption_target_id) == ("top", "bottom")
    attach_captions([last, first, bottom])
    assert (first.caption_target_id, last.caption_target_id) == ("bottom", None)
