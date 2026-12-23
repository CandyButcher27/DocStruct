import os
import threading

import pytest

import docstruct
from docstruct import config
from tests.raw_pdf import text, write_pdf


def test_override_sets_and_restores():
    original = config.MIN_CHUNK_TOKENS
    with config.override(MIN_CHUNK_TOKENS=999):
        assert config.MIN_CHUNK_TOKENS == 999
    assert config.MIN_CHUNK_TOKENS == original


def test_override_restores_on_exception():
    original = config.MIN_CHUNK_TOKENS
    with pytest.raises(RuntimeError):
        with config.override(MIN_CHUNK_TOKENS=1):
            raise RuntimeError("boom")
    assert config.MIN_CHUNK_TOKENS == original


@pytest.mark.parametrize("key", ["NOT_A_REAL_KEY", "override", "contextlib", "_NAMES"])
def test_override_rejects_unknown_key(key):
    with pytest.raises(AttributeError):
        with config.override(**{key: 1}):
            pass


_PDF = os.path.join(os.path.dirname(__file__), "..", "data", "raw-pdfs", "doc11.pdf")


@pytest.mark.skipif(not os.path.exists(_PDF), reason="corpus PDF not present")
def test_parse_config_applies_and_does_not_leak():
    before = config.MAX_CHUNK_TOKENS
    default = docstruct.parse(_PDF)
    tiny = docstruct.parse(_PDF, config={"MAX_CHUNK_TOKENS": 20})
    # a tiny token ceiling forces more, smaller chunks
    assert len(tiny.chunks) > len(default.chunks)
    # the override did not permanently mutate the module global
    assert config.MAX_CHUNK_TOKENS == before


@pytest.fixture
def two_pages(tmp_path):
    page = b"".join(text(72, 740 - 14 * i, f"line {i} with a few more body words") for i in range(40))
    return str(write_pdf(tmp_path / "two.pdf", [(b"/MediaBox[0 0 612 792]", page)] * 2))


_TINY = {"MAX_CHUNK_TOKENS": 20, "MIN_CHUNK_TOKENS": 0}


def test_override_is_invisible_to_other_threads():
    seen = []
    with config.override(MIN_CHUNK_TOKENS=999):
        thread = threading.Thread(target=lambda: seen.append(config.MIN_CHUNK_TOKENS))
        thread.start()
        thread.join()
    assert seen == [config.MIN_CHUNK_TOKENS]


def test_overrides_nest_and_unwind():
    default = config.MAX_CHUNK_TOKENS
    with config.override(MIN_CHUNK_TOKENS=1, MAX_CHUNK_TOKENS=2):
        with config.override(MIN_CHUNK_TOKENS=3):
            assert (config.MIN_CHUNK_TOKENS, config.MAX_CHUNK_TOKENS) == (3, 2)
        assert config.MIN_CHUNK_TOKENS == 1
    assert config.MAX_CHUNK_TOKENS == default


def test_nested_parse_with_config_does_not_deadlock(two_pages):
    inner = []

    def on_page(i, n):
        inner.append(len(docstruct.parse(two_pages, config={"MIN_CHUNK_TOKENS": 1}).chunks))

    thread = threading.Thread(
        target=lambda: docstruct.parse(two_pages, config=_TINY, on_page=on_page), daemon=True
    )
    thread.start()
    thread.join(30)
    assert not thread.is_alive()
    assert len(inner) == 2


def test_parse_many_workers_receive_the_overrides(two_pages):
    expected = len(docstruct.parse(two_pages, config=_TINY).chunks)
    assert expected != len(docstruct.parse(two_pages).chunks)
    ((_, doc),) = docstruct.parse_many([two_pages], workers=1, config=_TINY)
    assert len(doc.chunks) == expected
    with config.override(**_TINY):
        ((_, doc),) = docstruct.parse_many([two_pages], workers=1)
    assert len(doc.chunks) == expected
