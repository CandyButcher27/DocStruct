import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from compare_benchmarks import report, reversals, value  # noqa: E402


def test_value():
    row = {"hits": {"page": [0, 1, 0, 0, 0, 1]}, "words": [100] * 6}
    assert value(row, "page", "top5") == 1
    assert value(row, "page", "mrr") == 0.5
    assert value(row, "page", "500") == 1


def test_only_a_sure_reversal_is_clear():
    steady = np.tile([0.9, 0.1], (100, 1))
    assert reversals([0.9, 0.1], steady, [0.1, 0.9], steady[:, ::-1], ["a", "b"]) == (["a>b"], 1)
    shaky = np.vstack([steady[:50], steady[:50, ::-1]])
    assert reversals([0.9, 0.1], steady, [0.4, 0.6], shaky, ["a", "b"]) == ([], 1)


def test_report_runs():
    keys = ("page", "span_raw", "span_both", "region_raw", "region_both")
    rows = {t: {f"q{i}": {"doc": f"d{i % 3}", "words": [200] * 12,
                          "hits": {k: [int(r == (i + s) % 7) for r in range(12)] for k in keys}}
                for i in range(12)} for s, t in enumerate("abc")}
    kind = {f"q{i}": "table" if i % 2 else "text" for i in range(12)}
    assert "| rule page/span |" in "\n".join(report("x", rows, ["a", "b", "c"], kind))
