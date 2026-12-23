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


def test_in_memory_stores_are_independent():
    first, second = _store(), _store()
    first.index(_chunks("apples"))
    assert second.count() == 0
    second.index(_chunks("zebras"))
    assert _docs(first) == ["apples"]
    assert _docs(second) == ["zebras"]
