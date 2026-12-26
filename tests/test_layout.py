import pytest

import docstruct
from tests.raw_pdf import text, write_pdf


def sample(tmp_path):
    body = text(30, 350, "Annual report") + text(30, 250, "Alpha Beta Gamma") + text(30, 100, "Final line")
    return write_pdf(tmp_path / "page.pdf", [(b"/MediaBox[0 0 400 400]", body)])


def test_layout_owns_words_once(tmp_path):
    path = sample(tmp_path)
    calls = []

    def boxes(image, number):
        calls.append((image.mode, number))
        return [
            ("title", .99, 0, 0, 1, .2),
            ("text", .95, 0, .2, .21, .5),
            ("unknown", .9, .14, .2, 1, .5),
            ("page_footer", .9, 0, .7, 1, .9),
        ]

    cache = str(tmp_path / "cache")
    plain = docstruct.parse(path, cache_dir=cache)
    first = docstruct.parse(path, layout=boxes, cache_dir=cache)
    second = docstruct.parse(path, layout=boxes, cache_dir=cache)
    assert calls == [("RGB", 0), ("RGB", 0)]
    assert first.to_json() == second.to_json()
    assert [(b.label, b.text) for b in sorted(first.blocks, key=lambda b: b.reading_order)] == [
        ("header", "Annual report"), ("text", "Alpha Beta"), ("text", "Gamma"), ("furniture", "Final line")
    ]
    assert docstruct.parse(path, layout=None, cache_dir=cache).blocks == plain.blocks


@pytest.mark.parametrize("label", ["form", "key_value_region"])
def test_fields_stay_separate(tmp_path, label):
    path = sample(tmp_path)
    plain = docstruct.parse(path)
    doc = docstruct.parse(path, layout=lambda image, n: [(label, .99, 0, 0, 1, 1)])
    assert sorted(b.text for b in doc.blocks) == sorted(b.text for b in plain.blocks)


def test_amounts_keep_geometry(tmp_path):
    body = text(30, 350, "Item 20.00") + text(30, 250, "Total 20.00")
    path = write_pdf(tmp_path / "amount.pdf", [(b"/MediaBox[0 0 400 400]", body)])
    doc = docstruct.parse(path, layout=lambda image, n: [("table", .99, 0, 0, 1, 1)])
    assert doc.blocks == docstruct.parse(path).blocks


def test_named_layout_cache(tmp_path, monkeypatch):
    import docstruct.layout as layout

    path = sample(tmp_path)
    cache = str(tmp_path / "cache")
    monkeypatch.setattr(layout, "heron", lambda image, n: [("caption", .95, 0, 0, 1, 1)])
    plain = docstruct.parse(path, cache_dir=cache)
    model = docstruct.parse(path, cache_dir=cache, layout="heron")
    assert model.blocks != plain.blocks
    assert docstruct.parse(path, cache_dir=cache, layout="heron").blocks == model.blocks
    assert docstruct.parse(path, cache_dir=cache).blocks == plain.blocks


def test_skew_uses_original_image(tmp_path, monkeypatch):
    from docstruct import pipeline

    path = sample(tmp_path)
    monkeypatch.setattr(pipeline, "read_page", lambda *args: {"skew": 90})
    doc = docstruct.parse(
        path, extraction_backend=lambda *args: [],
        layout=lambda image, n: [("caption", .95, .8, 0, 1, .4)],
    )
    assert [b.text for b in doc.blocks if b.label == "caption"] == ["Annual report"]


def test_table_and_nested_boxes(tmp_path):
    path = sample(tmp_path)
    doc = docstruct.parse(path, layout=lambda image, n: [
        ("table", .95, 0, .25, .9, .8),
        ("text", .85, 0, .25, .5, .45),
        ("table", .75, 0, .25, .9, .8),
    ])
    assert [b.text for b in doc.blocks if b.label == "table"] == ["Alpha Beta Gamma\nFinal line"]
    assert sorted(w for b in doc.blocks for w in b.text.split()) == sorted(
        "Annual report Alpha Beta Gamma Final line".split()
    )


def test_missing_layout_extra(tmp_path, monkeypatch):
    import sys

    from docstruct.ocr import ExtractionBackendError

    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ExtractionBackendError, match=r"docstruct-rag\[layout\]"):
        docstruct.parse(sample(tmp_path), layout="heron")
