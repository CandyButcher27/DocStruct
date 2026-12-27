import pytest

from docstruct.chunking.assembler import build_chunks
from docstruct.chunking.references import find_mentions
from docstruct.schema import Block, ConfidenceBreakdown
from tests.conftest import make_bbox


@pytest.mark.parametrize("text,numbers", [
    ("Figure 2A shows", "2A"), ("Fig. 3b,c", "3B"), ("Figs. 2 and 3", "2 3"), ("Figures 2, 4, and 6", "2 4 6"),
    ("Tables 2\u20134 list", "2 3 4"), ("Figures 2-4", "2 3 4"), ("Table 2-1", "2-1"), ("Table 2 and 3 men", "2"),
    ("Supplementary Figure 2", ""), ("Appendix 1\u2014figure 2", "1"),
])
def test_wording_of_mentions(text, numbers):
    assert [number for _, _, number, _ in find_mentions(text)] == numbers.split()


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


def test_footnotes_go_into_the_chunk_of_their_table():
    blocks = [
        _blk("t", "table", "Year  Sales\n2021  4*", 0),
        _blk("n", "text", "* Without the Asian branches.", 1),
        _blk("s", "text", "Source: company reports", 2),
        _blk("p", "text", "The next section is about costs.", 3),
    ]
    table, prose = build_chunks(blocks)
    assert table.content.endswith("2021  4*\n* Without the Asian branches.\nSource: company reports")
    assert prose.content == "The next section is about costs."


def test_a_warning_stays_with_the_step_after_it():
    from docstruct import config

    with config.override(MAX_CHUNK_TOKENS=20, CHUNK_OVERLAP_TOKENS=0):
        first, second = build_chunks([
            _blk("a", "text", "1. " + "Turn the handle slowly. " * 4, 0),
            _blk("w", "text", "CAUTION: the plate is hot.", 1),
            _blk("b", "text", "2. Lift the plate.", 2),
        ])
    assert second.content == "CAUTION: the plate is hot.\n2. Lift the plate."
