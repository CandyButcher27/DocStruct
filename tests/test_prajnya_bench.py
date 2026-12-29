from pathlib import Path
from statistics import fmean

import pytest

from scripts import prajnya_bench as bench


@pytest.fixture
def harness(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    for folder in (root / "prajnya", root.parent / "prajnya"):
        if (folder / "benchmark/adapters/common.py").exists():
            monkeypatch.syspath_prepend(str(folder / "benchmark"))
            return
    pytest.skip("Prajnya checkout required")


def test_adapter(harness):
    elements = [
        ("h", "heading", "Title", {"level": 1}),
        ("p", "text", "See Fig. 2 and Table 1.", {}),
        ("l", "list", "1. Example", {}),
        ("f", "figure", "", {"page": 2, "bbox": [1, 2, 3, 4]}),
        ("c", "caption", "Figure 2. Result", {}),
        ("o", "caption", "Figure 3. Orphan", {}),
        ("t", "table", "", {"rows": [["A&B", ""]], "spans": [
            {"row": 0, "column": 0, "rows": 1, "columns": 2}]}),
        ("d", "caption", "Table 1. Data", {}),
        ("r", "heading", "References", {"level": 2}),
        ("b", "text", "Ignore", {}),
        ("a", "heading", "Appendix", {"level": 2}),
        ("w", "warning", "Check", {}),
    ]
    doc = bench.adapt({
        "elements": [dict(id=i, type=k, text=s, **extra) for i, k, s, extra in elements],
        "relations": [{"type": "caption_of", "from": "c", "to": "f"},
                      {"type": "caption_of", "from": "d", "to": "t"},
                      {"type": "refers_to", "from": "p", "to": "f", "text": "Fig. 2"}],
    }, "paper")
    assert doc["body_paragraphs"] == ["See Fig. 2 and Table 1.", "1. Example", "Check"]
    assert doc["lone_top_heading"] == "Title"
    assert len(doc["figures"]) == 1
    assert doc["figures"][0]["crops"] == [{"page_index": 1, "box": [1, 2, 3, 4], "unit": "pt"}]
    assert '<td colspan="2">A&amp;B</td>' in doc["tables"][0]["html"]
    assert doc["figure_links"] == [{"paragraph_index": 0, "offset": 4, "figure_ids": ["2"]}]
    assert doc["table_links"] == doc["formulas"] == []
    assert doc["metadata"]["title"] is doc["abstract"] is doc["references"] is doc["citation_links"] is None


def test_published_groups(harness):
    from harness import overall

    for groups in bench.read(bench.PUBLISHED)["groups"].values():
        tables = {m: {"paper": dict.fromkeys(bench.TOOLS[1:], value)}
                  for value, measures in zip(groups, overall.WITH_TITLE.values()) for m in measures}
        scores = bench.estimates(tables, ["paper"])
        assert scores["docstruct"] == pytest.approx(bench.published_scores(groups), abs=.001)
        assert scores["docstruct"][2] == pytest.approx(fmean(groups[:3]))
        assert scores["docstruct − docling"] == [0, 0, 0]
