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
    ["index", "missing.pdf"],
    ["index", "emptydir"],
    ["index", "good.pdf", "--db", "bad.pdf"],
    ["query", "words", "--db", "nodb"],
    ["query", "words"],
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
    assert not (tmp_path / "nodb").exists()


def test_index_folder_then_query_with_the_default_db(tmp_path, monkeypatch, capsys, fake_embedder):
    monkeypatch.chdir(tmp_path)
    _pdf(tmp_path / "corpus" / "a" / "report.pdf", "red apples")
    _pdf(tmp_path / "corpus" / "b" / "report.PDF", "striped zebras")
    (tmp_path / "corpus" / "bad.pdf").write_bytes(b"hello")

    assert main(["index", "corpus/"]) == 1
    assert "bad.pdf" in _error_line(capsys)

    # The same relative name from another folder is still another document.
    monkeypatch.chdir(tmp_path / "corpus" / "a")
    assert main(["index", "report.pdf", "--db", "../../chroma"]) == 0
    monkeypatch.chdir(tmp_path / "corpus" / "b")
    assert main(["index", "report.PDF", "--db", "../../chroma"]) == 0
    assert "collection now holds 2 chunks" in capsys.readouterr().out

    monkeypatch.chdir(tmp_path)
    assert main(["query", "zebras"]) == 0
    out = capsys.readouterr().out
    assert "red apples" in out and "striped zebras" in out


def test_benchmark_does_not_replace_an_earlier_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("docstruct.eval.benchmark.run_benchmark", lambda *a, **k: [])
    reports = tmp_path / "reports"
    reports.mkdir()
    for name in ("baseline_report.md", "baseline_results.json"):
        (reports / name).write_text("keep", encoding="utf-8")
    (tmp_path / "qa.json").write_text("[]", encoding="utf-8")
    argv = ["benchmark", "--pdfs-dir", ".", "--qa", "qa.json", "--tools", "langchain"]
    assert main(argv) == 0
    assert main(argv) == 0
    assert (reports / "baseline_report.md").read_text(encoding="utf-8") == "keep"
    assert (reports / "baseline_results.json").read_text(encoding="utf-8") == "keep"
    assert len(list(reports.glob("benchmark_*.md"))) == 2
    assert main([*argv, "--report-md", "out/x.md"]) == 0
    assert (tmp_path / "out" / "x.md").exists()
