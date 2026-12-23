import numpy as np
import pytest

from docstruct.schema import Chunk, SectionPath

pytest.importorskip("chromadb")

from docstruct.indexing.vector_store import VectorStore  # noqa: E402


class LengthEmbedder:
    def encode(self, texts, **_):
        return np.array([[1.0, len(t) % 7 + 1.0] for t in texts])


def _chunks(*texts, h1=None):
    return [
        Chunk(f"chunk_{i:04d}", "text", t, SectionPath(h1=h1), 0, i, [], {})
        for i, t in enumerate(texts)
    ]


def _store(**kwargs):
    return VectorStore(embedder=LengthEmbedder(), **kwargs)


def _docs(store):
    return sorted(store.collection.get()["documents"])


def test_reindexing_a_doc_id_replaces_the_document():
    store = _store()
    store.index(_chunks("other"), doc_id="b")
    store.index(_chunks("old one", "old two", "old three", h1="Old"), doc_id="a")
    assert store.index(_chunks("new one"), doc_id="a") == 1
    assert _docs(store) == ["new one", "other"]
    assert "h1" not in store.collection.get(ids=["a:chunk_0000"])["metadatas"][0]


def test_reindexing_with_no_chunks_removes_the_document():
    store = _store()
    store.index(_chunks("old"), doc_id="a")
    assert store.index([], doc_id="a") == 0
    assert store.count() == 0


def test_second_document_without_doc_id_is_refused():
    store = _store()
    store.index(_chunks("first"))
    with pytest.raises(ValueError, match="doc_id"):
        store.index(_chunks("second", "third"))
    assert _docs(store) == ["first"]


def test_repeated_chunk_ids_are_refused_before_anything_is_deleted():
    store = _store()
    store.index(_chunks("old"), doc_id="a")
    with pytest.raises(ValueError, match="doc_id"):
        store.index(_chunks("x") + _chunks("y"), doc_id="a")
    assert _docs(store) == ["old"]


def test_in_memory_stores_are_independent():
    first, second = _store(), _store()
    first.index(_chunks("apples"))
    assert second.count() == 0
    second.index(_chunks("zebras"))
    assert _docs(first) == ["apples"]
    assert _docs(second) == ["zebras"]


def test_index_accepts_more_chunks_than_one_chroma_batch(tmp_path):
    store = _store(persist_dir=str(tmp_path))
    chunks = _chunks(*(f"text {i}" for i in range(6000)))
    for _ in range(2):  # the second pass also replaces more than one batch
        assert store.index(chunks, doc_id="big") == 6000
        assert store.count() == 6000


def test_hybrid_sees_documents_indexed_after_the_first_query(tmp_path):
    pytest.importorskip("rank_bm25")
    from docstruct.query.retriever import Retriever

    store = _store(persist_dir=str(tmp_path))
    store.index(_chunks("red apples", "green apples"), doc_id="a")
    retriever = Retriever(store, hybrid=True)
    retriever.retrieve("apples")

    # Through a second store object, as another part of an application would.
    _store(persist_dir=str(tmp_path)).index(_chunks("striped zebras"), doc_id="b")
    results = retriever.retrieve("zebras")
    assert {r.content for r in results} == {"red apples", "green apples", "striped zebras"}

    store.index(_chunks("ripe pears"), doc_id="b")  # same number of chunks, new text
    assert "ripe pears" in {r.content for r in retriever.retrieve("pears")}


@pytest.mark.parametrize("hybrid", [False, True])
def test_filter_on_two_keys_and_top_k_zero(hybrid):
    pytest.importorskip("rank_bm25")
    from docstruct.query.retriever import Retriever

    store = _store()
    store.index(_chunks("a methods", h1="Methods"), doc_id="a")
    store.index(_chunks("b methods", h1="Methods"), doc_id="b")
    store.index(_chunks("b results", h1="Results"), doc_id="c")
    retriever = Retriever(store, hybrid=hybrid)
    hits = retriever.retrieve("methods", where={"h1": "Methods", "doc_id": "b"})
    assert [h.content for h in hits] == ["b methods"]
    assert len(retriever.retrieve("methods", where={})) == 3
    assert retriever.retrieve("methods", top_k=0) == []
