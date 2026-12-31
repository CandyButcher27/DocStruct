import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from docstruct.eval.benchmark import recall_within  # noqa: E402
from markup_budget import started  # noqa: E402


def test_one_long_chunk_earns_no_more_than_its_share():
    assert recall_within([0, 1], [400, 1000], 900) == 0.5
    assert recall_within([1], [1000], 500) == 0.5


def test_started_counts_only_hits_that_begin_inside_the_budget():
    assert started([0, 1], [400, 1000], 500)
    assert not started([0, 1], [500, 100], 500)
    assert not started([0, 0], [10, 10], 500)
