import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import answer_test as at  # noqa: E402


def test_last_passage_is_cut_to_the_words_left():
    assert at.cut(["a b c", "d e f g", "h"], [3, 4, 1], 5) == ["a b c", "d e"]
    assert at.cut(["a b", "c"], [2, 1], 2) == ["a b"]


@pytest.mark.parametrize("answer, gold, want", [
    ("NOT FOUND", "Yes", False), ("", "5", False), ("Yes, it did", "No", False), ("no", "No", True),
    ("$1,172 million.", "$1172 million", None), ("$1,172 million.", "1,172 million", True),
    ("8.58", "0.858", None), ("1.2 billion", "1,200 million", None),
])
def test_code_grades_only_what_is_certain(answer, gold, want):
    assert at.quick_grade(answer, gold) is want


@pytest.mark.parametrize("flags, name", [
    ((1, 1, 1), "all"), ((1, 0, 1), "page_and_one"), ((1, 0, 0), "page_only"),
    ((0, 1, 0), "text_only"), ((0, 0, 0), "none"),
])
def test_outcome(flags, name):
    assert at.outcome(*flags) == name


@pytest.mark.parametrize("field, value", [("calls", at.MAX_CALLS), ("tokens_in", 10**9)])
def test_no_request_is_sent_once_a_cap_is_reached(monkeypatch, field, value):
    monkeypatch.setattr(at.urllib.request, "urlopen", lambda *a, **k: pytest.fail("request sent"))
    client = at.Client("k")
    setattr(client, field, value)
    with pytest.raises(at.Cap):
        client.ask("s", "u", 5)
