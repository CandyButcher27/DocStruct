import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from second_benchmark import items, kind, spread  # noqa: E402


def test_kind_and_unique_ids():
    assert kind("Assets\n2019\n2018\nCash\n4,466\n4,249\n197\n") == "table"
    assert kind("In 2022, 40% of our revenues were earned under 3 contracts.") == "text"
    rows = items()
    assert len({r["source_chunk_id"] for r in rows}) == len(rows) == 189


def test_spread_takes_one_per_document_first():
    rows = [{"d": "a", "i": i} for i in range(9)] + [{"d": "b", "i": 9}]
    assert {r["d"] for r in spread(rows, 2, "d", 1)} == {"a", "b"}
