import numpy as np
import pytest

from docstruct.cli import main

fitz = pytest.importorskip("pymupdf")


def _pdf(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as doc:
        doc.new_page().insert_text((72, 72), text)
        doc.save(path)
    return path


@pytest.fixture
def fake_embedder(monkeypatch):
    pytest.importorskip("chromadb")
    st = pytest.importorskip("sentence_transformers")

    class Fake:
        def __init__(self, *args):
            pass

        def encode(self, texts, **_):
            return np.array([[1.0, len(t) % 7 + 1.0] for t in texts])

    monkeypatch.setattr(st, "SentenceTransformer", Fake)


def _error_line(capsys):
    err = capsys.readouterr().err.strip()
    assert err.startswith("error: ") and "\n" not in err
    return err


@pytest.mark.parametrize("argv", [
    ["run", "bad.pdf"],
    ["run", "missing.pdf"],
    ["run", "good.pdf", "--out", "nodir/x.json"],
    ["run", "good.pdf", "--out", "good.pdf"],
    ["visualize", "bad.pdf", "--out", "x.pdf"],
    ["visualize", "good.pdf", "--out", "nodir/x.pdf"],
    ["visualize", "good.pdf", "--out", "good.pdf"],
    ["export-annotations", "good.pdf", "--out", "good.pdf"],
])
def test_bad_paths_print_one_error_line(tmp_path, monkeypatch, capsys, fake_embedder, argv):
    monkeypatch.chdir(tmp_path)
    good = _pdf(tmp_path / "good.pdf", "some words")
    before = good.read_bytes()
    (tmp_path / "bad.pdf").write_bytes(b"hello")
    (tmp_path / "emptydir").mkdir()
    assert main(argv) == 1
    _error_line(capsys)
    assert good.read_bytes() == before
