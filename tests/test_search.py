import subprocess
import sys

import numpy as np
import pytest

import docstruct
from docstruct.document import Document
from docstruct.errors import EmptyDocumentError
from docstruct.schema import Chunk, SectionPath
from tests.raw_pdf import text, write_pdf


def _doc(*contents, path="a.pdf"):
    return Document(path, [], [
        Chunk(f"c{i}", "text", c, SectionPath("Main\nResults"), i, i, [], {}, i) for i, c in enumerate(contents)
    ], {})


FILLER = "alpha beta gamma delta " * 30


def test_best_passage_comes_first_and_the_budget_holds():
    r = docstruct.Rag([_doc(FILLER, "Revenue was 4,200 dollars. " + FILLER, FILLER, FILLER)])
    found = r.search("What were the revenues?", max_words=60)
    assert found[0].text.startswith("Revenue was 4,200")
    assert sum(len(p.text.split()) for p in found) == 60
    assert found[0].citation == "a.pdf, page 2, Main Results"


def test_a_cut_passage_keeps_its_line_breaks():
    r = docstruct.Rag([_doc("year | sales\n2023 | 10\n2024 | 20\n" + FILLER, FILLER)])
    assert r.search("sales", max_words=6)[0].text == "year | sales\n2023 | 10"


def test_short_text_is_returned_whole_in_reading_order():
    r = docstruct.Rag([_doc("one", "two apples", "three")])
    assert [p.text for p in r.search("apples")] == ["one", "two apples", "three"]


def test_a_question_with_no_matching_word_gets_the_start():
    r = docstruct.Rag([_doc("Opening. " + FILLER, FILLER)])
    assert r.search("Summarise!", max_words=5)[0].text.startswith("Opening.")


def test_from_file_to_answer(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [(b"/MediaBox[0 0 612 792]", text(72, 700, "The sky is green {today}."))])
    seen = []
    answer = docstruct.rag(path).ask("Which colour is the {sky}?", llm=lambda p: seen.append(p) or "green")
    assert answer == "green"
    assert "[1] (a.pdf, page 1)" in seen[0] and "{today}" in seen[0] and "the {sky}?" in seen[0]
    assert len(docstruct.rag([path, path]).documents) == 2


def test_no_text_is_an_error_that_names_ocr(tmp_path):
    path = write_pdf(tmp_path / "scan.pdf", [(b"/MediaBox[0 0 612 792]", b"")])
    with pytest.raises(EmptyDocumentError, match="OCR"):
        docstruct.rag(path)


def test_rag_needs_no_optional_package():
    code = ("import sys\nfor m in ('chromadb', 'sentence_transformers', 'rank_bm25'): sys.modules[m] = None\n"
            "import docstruct.search, docstruct; assert callable(docstruct.rag)")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_rerank_reorders_the_matches(monkeypatch):
    class Model:
        def predict(self, pairs, **kwargs):
            return ["second" in passage for _, passage in pairs]

    monkeypatch.setattr("docstruct.search._load_reranker", Model)
    doc = _doc("sales sales first " + FILLER, "sales second " + FILLER, FILLER)
    assert "first" in docstruct.Rag([doc]).search("sales", 50)[0].text
    assert "second" in docstruct.Rag([doc], rerank=True).search("sales", 50)[0].text


def test_rerank_keeps_the_matches_it_does_not_read(monkeypatch):
    class Model:
        def __init__(self, *args, **kwargs): pass
        def predict(self, pairs, **kwargs): return [0.0] * len(pairs)
    monkeypatch.setattr("docstruct.search._load_reranker", Model)
    monkeypatch.setattr(docstruct.config, "RERANK_CANDIDATES", 1)
    doc = _doc("sales one", "sales two", "sales three", "other " * 60)
    assert len(docstruct.Rag([doc], rerank=True).search("sales", 50)) == 3


@pytest.mark.parametrize("option", ["rerank", "embeddings"])
def test_missing_package_names_the_extra(monkeypatch, option):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ImportError, match=r"docstruct-rag\[retrieval\]"):
        docstruct.Rag([_doc("text")], **{option: True})


def test_default_search_loads_no_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    assert docstruct.Rag([_doc("other", "sales")]).search("sales", 1)[0].text == "sales"


@pytest.fixture
def encoder(monkeypatch):
    calls = []

    class Encoder:
        def encode(self, texts, show_progress_bar):
            calls.append(texts)
            vectors = {"income earned": [1, 0], "cash flow": [3, 4], "revenue": [1, 0], "sales": [1, 0]}
            return np.array([vectors.get(text, [0, 1]) for text in texts])

    monkeypatch.setattr("docstruct.search._load_encoder", Encoder)
    return calls


def test_embeddings_only_encode_chunks_once_when_needed(encoder):
    texts = ["cash flow", "income earned"]
    r = docstruct.Rag([_doc(*texts)], embeddings=True)
    assert [p.text for p in r.search("revenue", 4)] == texts
    assert encoder == []
    for question in ("revenue", "sales"):
        hit = r.search(question, 2)[0]
        assert hit.text == "income earned"
        assert hit.score == 1 / (docstruct.config.RRF_K + 1)
    assert encoder == [texts, ["revenue"], ["sales"]]


def test_fusion_keeps_ties_and_the_dense_tail(encoder, monkeypatch):
    monkeypatch.setattr(docstruct.config, "FUSION_CANDIDATES", 1)
    doc = _doc("sales report", "other text", "income earned", "cash flow", "last text")
    hits = docstruct.Rag([doc], embeddings=True).search("sales", 9)
    assert [p.text for p in hits] == ["income earned", "sales report", "cash flow", "other text", "last"]
    assert hits[0].score == hits[1].score
    assert hits[2].score == 0


def test_rerank_reads_fused_candidates_and_keeps_the_rest(encoder, monkeypatch):
    class Model:
        def predict(self, pairs, **kwargs):
            assert pairs == [("sales", "sales report"), ("sales", "income earned")]
            return [0, 1]

    monkeypatch.setattr("docstruct.search._load_reranker", Model)
    monkeypatch.setattr(docstruct.config, "RERANK_CANDIDATES", 2)
    doc = _doc("other text", "sales report", "income earned", "cash flow")
    hits = docstruct.Rag([doc], embeddings=True, rerank=True).search("sales", 7)
    assert [p.text for p in hits] == ["income earned", "sales report", "cash flow", "other"]
    k = docstruct.config.RRF_K
    assert hits[1].score == 1 / (k + 4) + 1 / (k + 1)


def test_rag_makes_smaller_chunks_unless_told_otherwise(tmp_path):
    lines = b"".join(text(50, 700 - 12 * n, f"line {n} of a long paragraph about many things") for n in range(50))
    path = write_pdf(tmp_path / "a.pdf", [(b"/MediaBox[0 0 612 792]", lines)])
    small = docstruct.rag(path).documents[0].chunks
    assert len(small) > len(docstruct.parse(path).chunks)
    same = docstruct.rag(path, config=dict.fromkeys(["MIN_CHUNK_TOKENS", "MAX_CHUNK_TOKENS", "SPLIT_BLOCK_WORDS"], 9999))
    assert len(same.documents[0].chunks) == 1
