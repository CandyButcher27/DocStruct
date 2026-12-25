import pytest

import docstruct
from docstruct.document import Document
from docstruct.chunking.assembler import build_chunks
from docstruct.schema import Block, ConfidenceBreakdown
from docstruct.search import tokens
from docstruct.utils.geometry import turn_back
from tests.conftest import make_bbox
from tests.raw_pdf import text, write_pdf


def test_rag_chunks_have_text_type_section_pages_and_regions(tmp_path):
    body = b"".join(text(72, 640 - 14 * i, f"Revenue grew in quarter {i} of the year.") for i in range(6))
    path = write_pdf(tmp_path / "a.pdf", [(b"/MediaBox[0 0 612 792]", text(72, 680, "Revenue", 20) + body)])
    chunk = docstruct.rag(path).chunks[0]
    assert set(chunk) == {"id", "text", "type", "section", "page_start", "page_end", "metadata", "source_regions"}
    assert (chunk["type"], chunk["section"], chunk["page_start"], chunk["page_end"]) == ("text", ["Revenue"], 1, 1)
    assert [r["type"] for r in chunk["source_regions"]] == ["header", "text"]
    x0, y0, x1, y1 = chunk["source_regions"][1]["bbox"]
    assert 70 <= x0 < x1 and 140 <= y0 < y1 <= 225


def test_long_table_is_split_by_rows_that_know_their_page():
    rows = [["Name", "Value"], *([f"row {i}", str(i)] for i in range(40))]
    lines = ["  ".join(r) for r in rows]
    block = Block(make_bbox(50, 50, 550, 700), "table", ConfidenceBreakdown(0.8, 0.5), 3, "b0", 0,
                  text="\n".join(lines), table_data=rows,
                  parts=[{"page": 3, "bbox": [50, 50, 550, 700], "lines": 21},
                         {"page": 4, "bbox": [50, 60, 550, 400], "lines": 20}])
    with docstruct.config.override(MAX_CHUNK_TOKENS=32):
        records = Document("a.pdf", [block], build_chunks([block]), {}).records()
    assert all(r["text"].startswith("Name  Value\n") for r in records)
    assert [line for r in records for line in r["text"].splitlines()[1:]] == lines[1:]
    assert (records[0]["page_start"], records[0]["page_end"]) == (4, 4)
    assert (records[-1]["page_start"], records[-1]["page_end"]) == (5, 5)
    assert [r["page"] for r in records[-1]["source_regions"]] == [5]


def test_turned_box_goes_back_to_where_it_was_on_the_scan():
    page = make_bbox(0, 0, 1, 1)
    x0, y0, x1, y1 = turn_back([500, 390, 520, 410], 3.0, page)
    assert (x0 + x1) / 2 == pytest.approx(300 + 210 * 0.99863, abs=0.1)
    assert (y0 + y1) / 2 == pytest.approx(400 + 210 * 0.05234, abs=0.1)


@pytest.mark.parametrize("word", ["हिन्दी", "தமிழ்", "తెలుగు"])
def test_vowel_signs_do_not_cut_a_word(word):
    assert tokens(f"{word}।") == [word]


def test_two_spellings_of_one_letter_match():
    assert tokens("\u0958") == tokens("\u0915\u093c")
