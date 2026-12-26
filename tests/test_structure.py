import json
import os

import pytest

import docstruct
from docstruct.cli import main
from docstruct.document import Document
from docstruct.extraction.forms import CHECKED
from docstruct.schema import Block, ConfidenceBreakdown
from docstruct.structure import _items
from tests.conftest import make_bbox
from tests.raw_pdf import text, write_pdf

_PDF = os.path.join(os.path.dirname(__file__), "..", "data", "raw-pdfs", "doc1.pdf")
_PAGE = b"/MediaBox[0 0 612 792]"


def _blk(bid, label, words, order, page=0, **more):
    return Block(make_bbox(50, 50 + 20 * order, 550, 65 + 20 * order), label, ConfidenceBreakdown(0.0, 0.5),
                 page, bid, order, text=words, **more)


def _structure(*blocks, **diagnostics):
    return _check(Document("a.pdf", list(blocks), [], diagnostics).structure())


def _not_none(value):
    assert value is not None and not (isinstance(value, list) and None in value)


def _check(structure):
    ids = [e["id"] for e in structure["elements"]]
    assert len(ids) == len(set(ids))
    assert [e["order"] for e in structure["elements"]] == list(range(len(ids)))
    assert sorted(i for p in structure["pages"] for i in p["elements"]) == sorted(ids)
    assert all(r["from"] in ids and r["to"] in ids and r["from"] != r["to"] for r in structure["relations"])
    json.loads(json.dumps(structure), object_pairs_hook=lambda pairs: [_not_none(v) for _, v in pairs])
    return structure


def _pairs(structure, kind):
    return [(r["from"], r["to"]) for r in structure["relations"] if r["type"] == kind]


def _by_text(structure, start):
    return next(e for e in structure["elements"] if e["text"].startswith(start))


def test_page_of_a_manual(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [
        (_PAGE, b"".join([
            text(72, 720, "1 Safety", 18), text(72, 690, "Read this part before you use the machine."),
            text(72, 650, "1.1 Cleaning", 14), text(72, 620, "WARNING: The plate is hot."),
            text(72, 590, "1. Unplug the machine as Figure 1 shows."), text(72, 560, "2. Wipe the plate."),
            b"150 300 200 150 re 160 310 100 80 re f\n", text(72, 280, "Figure 1: The plug of the machine"),
        ])),
        (_PAGE, b""),
    ])
    out = _check(docstruct.parse(path, cache_dir=str(tmp_path / "c")).structure())
    assert out["pages"][1] == {"page": 2, "elements": []}
    top, sub = _by_text(out, "1 Safety"), _by_text(out, "1.1 Cleaning")
    warning, first, second = (_by_text(out, s) for s in ("WARNING", "1. Unplug", "2. Wipe"))
    caption = _by_text(out, "Figure 1")
    assert (top["type"], top["level"], sub["level"]) == ("heading", 1, 2)
    assert [e["type"] for e in (warning, first, second, caption)] == ["warning", "list", "list", "caption"]
    sections = _pairs(out, "section_of")
    assert (top["id"], sub["id"]) in sections and (sub["id"], first["id"]) in sections
    assert (top["id"], first["id"]) not in sections
    assert _pairs(out, "warns") == [(warning["id"], first["id"])]
    assert _pairs(out, "next_step") == [(first["id"], second["id"])]
    figure = next(e for e in out["elements"] if e["type"] == "figure")
    assert _pairs(out, "caption_of") == [(caption["id"], figure["id"])]
    assert _pairs(out, "refers_to") == [(first["id"], figure["id"])]
    assert docstruct.parse(path, cache_dir=str(tmp_path / "c")).structure() == out
    assert main(["run", str(path), "--format", "structure", "--out", str(tmp_path / "a.json")]) == 0
    assert json.loads((tmp_path / "a.json").read_text(encoding="utf-8")) == out


def test_depth_comes_from_the_kind_of_the_marker():
    out = _structure(
        _blk("a", "text", "Do this:\n1. Open it\nwith care\na) left\nb) right\ni) up\nii) down\n2. Close it", 0),
        _blk("b", "text", "a) twice", 1),
        _blk("c", "text", "Other things to know.", 2),
        _blk("d", "text", "\u2022 one\n\u25e6 inner\n\u2022 two", 3),
    )
    a, b, c, d = out["elements"]
    assert [(i["marker"], i["depth"]) for i in a["items"]] == [
        ("1.", 0), ("a)", 1), ("b)", 1), ("i)", 2), ("ii)", 2), ("2.", 0)]
    assert a["items"][0]["text"] == "Open it with care"
    assert (a["type"], b["type"], b["depth"], c["type"]) == ("list", "list", 1, "text")
    assert [i["depth"] for i in d["items"]] == [0, 1, 0]


@pytest.mark.parametrize("words", [
    "as was shown in Section\n3. The next part", "J. Smith and K. Jones", "3.5 million people", "* Without Asia.",
    "\u25a0", "(a) Speed (b) Cost", "- 12 -", "2021. A good year", "the plan \n- so they said - failed",
])
def test_prose_is_not_a_list(words):
    assert _items(words) == []


def test_table_knows_the_text_that_introduces_it():
    def table(bid, order, **more):
        return _blk(bid, "table", "Year  Sales\n2021  4", order, table_data=[["Year", None], ["2021", "4"]], **more)

    out = _structure(
        _blk("a", "text", "Table 1 shows the sales.", 0),
        _blk("c1", "caption", "Table 1: Sales", 1, caption_target_id="t1"),
        table("t1", 2, header_rows=1, table_spans=[{"row": 0, "column": 0, "rows": 1, "columns": 2}]),
        _blk("b", "text", "The costs were:", 3), table("t2", 4),
        _blk("d", "text", "Nothing about it.", 5), table("t3", 6),
        _blk("e", "text", "The rest:", 7), _blk("h", "header", "Costs", 8), table("t4", 9),
    )
    tables = [e for e in out["elements"] if e["type"] == "table"]
    assert [t.get("context") for t in tables] == ["a", "b", None, None]
    assert (tables[0]["rows"][0], tables[0]["header_rows"], len(tables[0]["spans"])) == (["Year", ""], 1, 1)


def test_mentions_find_sections_appendices_and_captions_without_a_figure():
    out = _structure(
        _blk("t", "header", "A Study of Rivers", 0),
        _blk("a", "text", "See Section 4.1, Appendix A, Figure 2b, Figure 2b and Table 9.", 1),
        _blk("s", "header", "4.1 Data", 2),
        _blk("c", "caption", "Figure 2: Rain", 3), _blk("d", "caption", "Figure 2 shows rain", 3),
        _blk("x", "header", "A Proofs", 4),
    )
    assert [(r["to"], r["text"]) for r in out["relations"] if r["type"] == "refers_to"] == [
        ("s", "Section 4.1"), ("x", "Appendix A"), ("c", "Figure 2b")]


def test_step_captions_keep_their_type():
    s = _structure(
        _blk("a", "caption", "Step 10 — Wheel", 0),
        _blk("b", "caption", "Step 11", 1),
        _blk("c", "caption", "Step 12 shows the finished wheel.", 2),
        _blk("d", "caption", "Figure 12: Step 12", 3),
    )
    assert _pairs(s, "next_step") == [("a", "b")]
    assert all(e["type"] == "caption" for e in s["elements"])


def test_overprinted_step_labels_link_instructions_across_photos():
    blocks = [
        _blk("a", "caption", "SStteepp 1100 —— WWhheeeell", 0),
        _blk("photo", "figure", "", 1),
        _blk("b", "text", "Loosen the nuts.", 2),
        _blk("c", "caption", "SStteepp 1111", 3),
        _blk("d", "caption", "Lift the wheel.", 4),
    ]
    s = _structure(*blocks)
    assert _pairs(s, "next_step") == [("b", "d")]
    assert [e["text"] for e in s["elements"]] == [b.text for b in blocks]


def test_warnings_and_steps_stay_in_their_section():
    out = _structure(
        _blk("h1", "header", "Setup", 0),
        _blk("s1", "text", "1. Open the lid.", 1), _blk("w1", "text", "Caution: sharp edge.", 2),
        _blk("h2", "header", "Use", 3),
        _blk("s2", "text", "2. Unrelated.", 4), _blk("w2", "header", "WARNING", 5),
        _blk("p", "text", "It is hot.", 6), _blk("s3", "text", "3. Lift it.\n4. Turn it.", 7),
        _blk("s5", "text", "5. Close it.", 8),
        _blk("r", "header", "References", 9),
        _blk("r1", "text", "1. Smith, Rivers.", 10), _blk("r2", "text", "2. Jones, Lakes.", 11),
    )
    assert _pairs(out, "warns") == [("w1", "s1"), ("w2", "s3")]
    assert _pairs(out, "next_step") == [("s2", "s3"), ("s3", "s5")]


def test_a_table_over_two_pages_has_regions():
    parts = [{"page": 0, "bbox": [50, 50, 550, 700], "lines": 2}, {"page": 1, "bbox": [50, 60, 550, 200], "lines": 1}]
    out = _structure(
        _blk("t", "table", "a  b\n1  2\n3  4", 0, table_data=[["a", "b"], ["1", "2"], ["3", "4"]], parts=parts),
        _blk("c", "caption", "Table 1: goes on", 1, page=1, caption_target_id="gone"),
        pages=2, ocr={"1": {"skew": 3.0}},
    )
    first, second = out["elements"][0]["regions"]
    assert first == {"page": 1, "bbox": [50, 50, 550, 700]}
    assert second["page"] == 2 and second["bbox"] != [50, 60, 550, 200]
    assert _pairs(out, "caption_of") == [("c", "t")]


def test_form_fields_follow_the_block_they_stand_in(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [(_PAGE, b"".join([
        text(72, 700, "Name:"), text(130, 700, "Asha Rao"), text(300, 700, "Date:"), text(350, 700, "1 May 2024"),
        text(72, 680, "City:"), text(72, 666, "Chennai"),
    ]))])
    fields = [e for e in _check(docstruct.parse(path).structure())["elements"] if e["type"] == "form_field"]
    assert [(f["name"], f["value"]) for f in fields] == [
        ("Name", "Asha Rao"), ("Date", "1 May 2024"), ("City", "Chennai")]

    box = {"name": "I agree", "value": CHECKED, "page": 0, "bbox": [50, 52, 60, 62], "field": "agree"}
    out = _structure(_blk("h", "header", "Consent", 0), _blk("a", "text", "far below", 9), fields=[box])
    assert [e["id"] for e in out["elements"]] == ["h", "field_0000", "a"]
    assert out["elements"][1]["checked"] is True
    assert ("h", "field_0000") in _pairs(out, "section_of")


def test_a_document_without_blocks():
    out = _structure(pages=1)
    assert out == {"source": "a.pdf", "pages": [{"page": 1, "elements": []}], "elements": [], "relations": []}


@pytest.mark.skipif(not os.path.exists(_PDF), reason="sample PDF not present")
def test_a_whole_paper(tmp_path):
    doc = docstruct.parse(_PDF)
    before = doc.to_json()
    out = _check(doc.structure())
    assert {"section_of", "refers_to"} <= {r["type"] for r in out["relations"]}
    assert json.loads(doc.to_structure_json(str(tmp_path / "s.json"))) == out
    assert doc.to_json() == before
