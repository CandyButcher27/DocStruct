import contextlib
import json
import os
import shutil

import pytest

import docstruct
from docstruct.document import Document
from docstruct.schema import Block, ConfidenceBreakdown
from tests.conftest import make_bbox


def _blk(bid, label, text, ro, font_size=None, table_data=None, page=0):
    return Block(
        bbox=make_bbox(0, ro * 50, 100, ro * 50 + 12),
        label=label,
        confidence=ConfidenceBreakdown(0.0, 0.8),
        page_num=page,
        block_id=bid,
        reading_order=ro,
        font_size=font_size,
        text=text,
        table_data=table_data,
    )


def _doc():
    blocks = [
        _blk("h1", "header", "Introduction", 0, font_size=18),
        _blk("t1", "text", "we present a system", 1),
        _blk("h2", "header", "Setup", 2, font_size=13),
        _blk("tb", "table", "a  b\n1  2", 3, table_data=[["a", "b"], ["1", "2"]]),
        _blk("cap", "caption", "Figure 1: a plot", 4, page=1),
    ]
    from docstruct.chunking.assembler import build_chunks

    return Document("paper.pdf", blocks, build_chunks(blocks), {"pages": 2})


def test_public_api_exports_parse():
    assert callable(docstruct.parse)
    assert docstruct.Document is Document


def test_text_is_reading_ordered_and_complete():
    text = _doc().text
    assert text.index("Introduction") < text.index("we present a system") < text.index("Setup")
    assert "Figure 1: a plot" in text


def test_markdown_uses_heading_levels_and_table_syntax():
    md = _doc().markdown
    assert "# Introduction" in md
    assert "## Setup" in md
    assert "| a | b |" in md
    assert "*Figure 1: a plot*" in md


def test_pages_splits_by_page_number():
    pages = _doc().pages()
    assert set(pages) == {0, 1}
    assert "Figure 1: a plot" in pages[1]
    assert "Figure 1" not in pages[0]


def test_sections_lists_distinct_paths_in_order():
    assert _doc().sections()[0] == "Introduction"


def test_len_and_iter_walk_chunks():
    doc = _doc()
    assert len(doc) == len(doc.chunks)
    assert [c.chunk_id for c in doc] == [c.chunk_id for c in doc.chunks]


def test_to_json_roundtrips(tmp_path):
    doc = _doc()
    out = tmp_path / "chunks.json"
    doc.to_json(str(out))
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["path"] == "paper.pdf"
    assert len(payload["chunks"]) == len(doc.chunks)


def test_chunks_of_type_filters():
    doc = _doc()
    assert all(c.chunk_type == "table" for c in doc.chunks_of_type("table"))
    assert doc.chunks_of_type("table")


def test_tables_accessor_returns_grid_page_section():
    grid, page, section = _doc().tables[0]
    assert grid == [["a", "b"], ["1", "2"]]
    assert page == 0
    assert section.h2 == "Setup"


def test_figures_accessor_lists_figure_blocks():
    blocks = [
        _blk("f", "figure", "", 0),
        _blk("t", "text", "body", 1),
    ]
    from docstruct.chunking.assembler import build_chunks

    doc = Document("p.pdf", blocks, build_chunks(blocks), {})
    assert doc.figures == [(0, blocks[0].bbox)]


def test_markdown_escapes_control_chars_and_renders_figure_placeholder():
    blocks = [
        _blk("t", "text", "use pipe | and star * literally", 0),
        _blk("f", "figure", "", 1, page=1),
    ]
    from docstruct.chunking.assembler import build_chunks

    md = Document("p.pdf", blocks, build_chunks(blocks), {}).markdown
    assert r"\|" in md and r"\*" in md
    assert "![figure](page=1" in md


def test_to_markdown_writes_file(tmp_path):
    out = tmp_path / "doc.md"
    md = _doc().to_markdown(str(out))
    assert out.read_text(encoding="utf-8") == md
    assert "# Introduction" in md


def test_parse_on_page_callback_fires_per_page():
    import os
    import docstruct as _d
    pdf = os.path.join(os.path.dirname(__file__), "..", "data", "raw-pdfs", "doc11.pdf")
    if not os.path.exists(pdf):
        return
    seen = []
    doc = _d.parse(pdf, on_page=lambda i, n: seen.append((i, n)))
    assert seen and seen[0][0] == 0
    assert all(n == seen[0][1] for _, n in seen)
    assert [i for i, _ in seen] == list(range(len(seen)))


@pytest.mark.parametrize("method", ["to_json", "to_jsonl", "to_markdown"])
def test_export_refuses_to_overwrite_the_input(tmp_path, monkeypatch, method):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF original")
    (tmp_path / "sub").mkdir()
    os.link(pdf, tmp_path / "hardlink.pdf")
    monkeypatch.chdir(tmp_path)
    doc = Document("paper.pdf", _doc().blocks, _doc().chunks, {})
    for out in ("paper.pdf", pdf, "sub/../paper.pdf", "hardlink.pdf"):
        with pytest.raises(shutil.SameFileError):
            getattr(doc, method)(out)
    monkeypatch.chdir(tmp_path / "sub")
    with pytest.raises(shutil.SameFileError):
        getattr(doc, method)("../paper.pdf")
    assert pdf.read_bytes() == b"%PDF original"

    other = tmp_path / "existing.txt"
    other.write_text("old", encoding="utf-8")
    getattr(doc, method)(other)
    assert other.read_text(encoding="utf-8") != "old"


@pytest.mark.parametrize("args", [["--out"], ["--format", "md", "--out"],
                                  ["--format", "text", "--out"], ["--json"]])
def test_cli_run_refuses_to_overwrite_the_input(tmp_path, args):
    fitz = pytest.importorskip("fitz")
    from docstruct.cli import main

    pdf = tmp_path / "paper.pdf"
    with fitz.open() as src:
        src.new_page().insert_text((72, 72), "some text")
        src.save(pdf)
    before = pdf.read_bytes()
    (tmp_path / "sub").mkdir()
    with contextlib.suppress(shutil.SameFileError):
        main(["run", str(pdf), *args, str(tmp_path / "sub" / ".." / "paper.pdf")])
    assert pdf.read_bytes() == before


def _export_ids(doc, how):
    if how == "jsonl":
        return [json.loads(line)["id"] for line in doc.to_jsonl().splitlines()]
    if how == "langchain":
        pytest.importorskip("langchain_core")
        return [d.id for d in doc.to_langchain()]
    pytest.importorskip("llama_index.core")
    return [n.node_id for n in doc.to_llamaindex()]


@pytest.mark.parametrize("how", ["jsonl", "langchain", "llamaindex"])
def test_exported_ids_do_not_collide_across_documents(how):
    first = _doc()
    renamed = Document("other.pdf", first.blocks, first.chunks, {})
    edited = _doc()
    edited.chunks[0].content += " changed"  # another upload with the same file name
    ids = [i for d in (first, renamed, edited) for i in _export_ids(d, how)]
    assert len(set(ids)) == 3 * len(first.chunks)
    assert _export_ids(first, how) == _export_ids(_doc(), how)
    assert first.chunks[0].chunk_id == "chunk_0000"


def test_exported_metadata_is_accepted_by_chroma():
    chromadb = pytest.importorskip("chromadb")
    doc = _doc()
    metadatas = [json.loads(line)["metadata"] for line in doc.to_jsonl().splitlines()]
    assert not any(value is None for meta in metadatas for value in meta.values())
    ids = [str(i) for i in range(len(metadatas))]
    collection = chromadb.EphemeralClient().create_collection("exported-metadata")
    collection.add(ids=ids, documents=ids, embeddings=[[1.0, 0.0]] * len(ids), metadatas=metadatas)
    assert collection.count() == len(ids)
