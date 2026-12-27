import pytest

import docstruct
from docstruct import config
from docstruct.chunking.assembler import build_chunks
from docstruct.chunking.outline import Entry, outline_sections
from docstruct.schema import Block, BoundingBox, SectionPath

pymupdf = pytest.importorskip("pymupdf")

TITLES = ["Overview", "Context", "Findings", "Discussion", "Conclusions"]
CONFIG = {"MIN_CHUNK_TOKENS": 1, "MAX_CHUNK_TOKENS": 40, "CHUNK_OVERLAP_TOKENS": 0}


def _pdf(depths=(1, 2, 2, 1, 2), titles=TITLES, extra=0, damage=None):
    with pymupdf.open() as pdf:
        for i, text in enumerate(TITLES + ["Later material"] * extra):
            page = pdf.new_page()
            heading = "2 C O N T E X T" if i == 1 else text
            page.insert_text((72, 110), heading, fontsize=18)
            for j in range(10):
                page.insert_text((72, 150 + j * 16), f"Paragraph {j} on page {i} gives the reader some details.")
            page.insert_text((72, 400), "5. Go to stage 3.", fontsize=18)
            page.insert_text((72, 450), "This line belongs to the same section as the earlier details.")
        pdf.set_toc([[d, title, i + 1] for i, (d, title) in enumerate(zip(depths, titles))])
        refs = pdf.get_outline_xrefs()
        if damage == "cycle":
            pdf.xref_set_key(refs[-1], "Next", f"{refs[0]} 0 R")
        if damage == "missing":
            pdf.xref_set_key(refs[1], "A", "<< /S /GoTo /D (absent) >>")
        if damage == "wrong":
            pdf.xref_set_key(refs[1], "A", f"<< /S /GoTo /D [{pdf.page_xref(0)} 0 R /Fit] >>")
        if damage == "named":
            pdf.xref_set_key(refs[1], "A", "<< /S /GoTo /D (target) >>")
            pdf.xref_set_key(pdf.pdf_catalog(), "Names",
                             f"<< /Dests << /Names [(target) [{pdf.page_xref(1)} 0 R /FitH 480]] >> >>")
        if damage == "one":
            for ref in refs:
                pdf.xref_set_key(ref, "A", f"<< /S /GoTo /D [{pdf.page_xref(0)} 0 R /Fit] >>")
        if damage == "encrypted":
            return pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="pass")
        return pdf.tobytes()


def _parse(data, enabled=True, **kwargs):
    return docstruct.parse_bytes(data, config={**CONFIG, "OUTLINE_SECTIONS": enabled}, **kwargs)


def test_nested_cache_and_chunk_identity(tmp_path):
    data = _pdf()
    old = _parse(data, False, cache_dir=tmp_path)
    cached = _parse(data, cache_dir=tmp_path)
    fresh = _parse(data)
    assert cached.diagnostics["cached_blocks"]
    assert cached.chunks == fresh.chunks
    assert cached.blocks == fresh.blocks == old.blocks
    assert cached.markdown == fresh.markdown
    assert cached.structure() == fresh.structure()
    assert "## 2 C O N T E X T" in fresh.markdown
    headings = [e for e in fresh.structure()["elements"] if e["type"] == "heading"]
    assert next(e for e in headings if "C O N" in e["text"])["level"] == 2
    assert len(old.chunks) == len(fresh.chunks)
    for before, after in zip(old.chunks, fresh.chunks):
        assert before.content == after.content
        assert before.chunk_type == after.chunk_type
        assert before.source_block_ids == after.source_block_ids
        if after.page_num == 1:
            assert after.section_path == SectionPath("Overview", "Context")
            assert after.metadata["h2"] == "Context"


@pytest.mark.parametrize("titles", [
    ["Slide 1", "page425", "Untitled", "x.pdf", "Slide 5"],
    ["Red", "Blue", "Yellow", "Green", "Orange"],
    TITLES[:3],
])
def test_unusable(titles):
    data = _pdf(titles=titles)
    assert _parse(data).chunks == _parse(data, False).chunks


@pytest.mark.parametrize("damage", ["cycle", "one"])
def test_invalid_tree(damage):
    data = _pdf(damage=damage)
    assert _parse(data).chunks == _parse(data, False).chunks


@pytest.mark.parametrize("damage", ["missing", "wrong"])
def test_bad_destination(damage):
    doc = _parse(_pdf(damage=damage))
    assert next(c for c in doc if c.page_num == 1).section_path == SectionPath("Overview")
    assert next(c for c in doc if c.page_num == 2).section_path == SectionPath("Overview", "Findings")


def test_unmatched_title_uses_named_destination_height():
    data = _pdf(titles=["Overview", "Second topic", *TITLES[2:]], damage="named")
    chunks = [c for c in _parse(data) if c.page_num == 1]
    assert chunks[0].section_path == SectionPath("Overview")
    assert chunks[-1].section_path == SectionPath("Overview", "Second topic")


def test_part_and_document_title_leave_room_for_chapter():
    data = _pdf((1, 2, 3, 4, 5), ["Overview", "Part 1 Context", *TITLES[2:]])
    doc = _parse(data)
    assert doc.chunks[-1].section_path == SectionPath("Findings", "Discussion", "Conclusions")
    assert "### Conclusions" in doc.markdown


def test_split_heading_precedes_destination():
    with pymupdf.open(stream=_pdf(), filetype="pdf") as pdf:
        page = pdf[1]
        page.insert_text((72, 520), "Fresh", fontsize=18)
        page.insert_text((72, 570), "Evidence", fontsize=16)
        page.insert_text((72, 625), "The paragraph after the split heading.")
        pdf.set_toc([[1, "Overview", 1], [2, "Context", 2], [2, "Fresh evidence", 2, 700],
                     [1, "Findings", 3], [1, "Discussion", 4]])
        doc = _parse(pdf.tobytes())
    chunks = [c for c in doc if c.page_num == 1]
    assert chunks[0].section_path.h2 == "Context"
    assert chunks[-1].section_path.h2 == "Fresh evidence"


def test_deep_encrypted():
    doc = _parse(_pdf((1, 2, 3, 4, 5), damage="encrypted"), password="pass")
    assert doc.chunks[-1].section_path == SectionPath("Context", "Findings", "Conclusions")


def test_partial():
    doc = _parse(_pdf(extra=10))
    assert doc.chunks[-1].section_path.h1 != "Discussion"
    assert doc.chunks[-1].section_path.h2 != "Conclusions"


def _run_in(text, limit=100):
    block = Block(BoundingBox(0, 0, 400, 500, 600, 800), "text", None, 0, "body", 0, text=text)
    entries = [Entry(1, title, 0, 250) for title in TITLES]
    _, paths = outline_sections(entries, [block], 1)
    with config.override(MAX_CHUNK_TOKENS=limit, SPLIT_BLOCK_WORDS=limit, CHUNK_OVERLAP_TOKENS=0):
        return build_chunks([block], outline_paths=paths)


def test_middle_word_between_run_in_headings():
    chunks = _run_in("Overview\nContext\nFindings\nDiscus-\nsion. Here are several points to consider.\nConclusions. Done.")
    assert chunks[0].section_path == SectionPath("Discussion")


def test_split_block_keeps_repeated_piece_offsets():
    text = "Overview a b\nContext a b\nFindings a b\nsame three words\nDiscussion a b\nsame three words\nConclusions a b"
    chunks = _run_in(text, 3)
    assert [c.content for c in chunks] == text.splitlines()
    assert [c.section_path.h1 for c in chunks] == [
        "Overview", "Context", "Findings", "Findings", "Discussion", "Discussion", "Conclusions"
    ]


def test_running_mention_is_not_a_heading():
    chunks = _run_in("Overview\nContext\nFindings\nDiscussion\nFor more see Conclusions and the following notes.")
    assert chunks[0].section_path == SectionPath("Discussion")


def test_later_heading_wins_over_earlier_duplicate():
    chunks = _run_in("Overview\nDiscussion\nContext\nFindings\nDiscussion follows here\nConclusions", 1)
    assert [c.section_path.h1 for c in chunks] == ["Overview", *TITLES]
