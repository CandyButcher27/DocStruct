from docstruct.chunking.assembler import build_chunks
from docstruct.schema import Block, ConfidenceBreakdown
from tests.conftest import make_bbox


def _blk(bid, label, text, order, target=None):
    return Block(make_bbox(50, 50 + 20 * order, 550, 65 + 20 * order), label, ConfidenceBreakdown(0.0, 0.5),
                 0, bid, order, text=text, caption_target_id=target)


def test_mentions_link_to_the_chunk_that_holds_the_thing():
    chunks = build_chunks([
        _blk("a", "text", "Sales rose, see Figure 2 and Table 1. Figure 9 is not here.", 0),
        _blk("f", "figure", "2021 2022 2023 Sales Costs", 1),
        _blk("fc", "caption", "Figure 2: Sales by year", 2, "f"),
        _blk("t", "table", "Year  Sales\n2021  4", 3),
        _blk("tc", "caption", "Table 1: Sales", 4, "t"),
    ])
    prose, figure, table = chunks
    assert figure.chunk_type == "figure_caption"
    assert figure.content == "Figure 2: Sales by year\n2021 2022 2023 Sales Costs"
    assert prose.metadata["refers_to"] == {"Figure 2": figure.chunk_id, "Table 1": table.chunk_id}
    assert "refers_to" not in figure.metadata


def test_procedures_and_warnings_are_marked():
    steps, = build_chunks([_blk("a", "text", "WARNING: hot surface.\n1. Unplug it.\n2. Open the lid.", 0)])
    assert steps.metadata["contains"] == ["warning", "steps"]
    prose, = build_chunks([_blk("a", "text", "The warning signs were clear.\n2021 was a good year.", 0)])
    assert "contains" not in prose.metadata
