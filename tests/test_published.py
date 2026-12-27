import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / ".github" / "scripts"))
from compare_published import compare

sys.path.pop(0)


@pytest.mark.parametrize("change", ["same", "text", "structure", "regions", "missing"])
def test_compare(change, capsys):
    hashes = {"text": "a", "structure": "b", "regions": "c"}
    reports = {"pip": {"packages": {}, "pdfs": {"test.pdf": hashes}}}
    if change != "missing":
        other = hashes.copy()
        if change != "same":
            other[change] = "different"
        reports["npm"] = {"packages": {}, "pdfs": {"test.pdf": other}}
    table, failed = compare(reports, ["pip", "npm"], ["test.pdf"])
    assert failed == (change in {"text", "structure", "missing"})
    assert ("missing" in table) == (change == "missing")
    assert ("::warning::" in capsys.readouterr().out) == (change == "regions")
