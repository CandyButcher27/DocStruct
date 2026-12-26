import pytest

from docstruct import config
from docstruct.schema import Block, ConfidenceBreakdown
from docstruct.chunking.hierarchy_builder import assign_header_levels
from docstruct.chunking.assembler import build_chunks
from tests.conftest import make_bbox


@pytest.fixture(autouse=True)
def drop_references(monkeypatch):
    # Dropping shows which text was taken for citations; kept, both end up in chunks.
    monkeypatch.setattr(config, "KEEP_REFERENCES", False)


def _blk(bid, label, text, ro, font_size=None, height=12, caption_target=None, page=0):
    box = make_bbox(0, ro * 50, 100, ro * 50 + height)
    return Block(
        bbox=box,
        label=label,
        confidence=ConfidenceBreakdown(0.0, 0.8),
        page_num=page,
        block_id=bid,
        reading_order=ro,
        font_size=font_size,
        text=text,
        caption_target_id=caption_target,
    )


@pytest.mark.parametrize("lines", [
    [("text", "Body words here"), ("furniture", "ACME")],
    [("header", "References"), ("text", "Smith et al. 2020"), ("furniture", "Annual report")],
    [("furniture", "Annual report 12"), ("text", "Several words in this long body of prose"),
     ("furniture", "Annual report 13")],
    [("furniture", "Only line on page")],
    [("furniture", "Page 7"), ("furniture", "Page 7 Summary")],
    [("header", "References"), ("caption", "Sales by region"), ("figure", "West"), ("table", "East")],
], ids=["short", "references", "digits", "only-line", "page-number", "caption"])
def test_chunk_word_coverage(monkeypatch, lines):
    monkeypatch.setattr(config, "KEEP_REFERENCES", True)
    blocks = [
        _blk(str(i), label, text, i, caption_target="2" if label == "caption" else None)
        for i, (label, text) in enumerate(lines)
    ]
    chunks = build_chunks(blocks)
    for block in blocks:
        assert any(block.text in chunk.content.splitlines() for chunk in chunks) == (block.text != "Page 7")


def test_margin_lines_do_not_hide_a_section_after_references():
    blocks = [
        _blk("a", "furniture", "Annual results 1", 0, page=0),
        _blk("b", "furniture", "Annual results 2", 1, page=1),
        _blk("refs", "header", "References", 2, page=2),
        _blk("section", "header", "Annual results 3", 3, page=2),
        _blk("body", "text", "Revenue in 2024 exceeded expectations", 4, page=2),
    ]
    for block in (blocks[0], blocks[1], blocks[3]):
        block.bbox = make_bbox(0, 10, 100, 22)
    chunks = build_chunks(blocks, {"refs": 1, "section": 1})
    for block in blocks:
        if block.block_id != "refs":
            assert any(block.text in chunk.content for chunk in chunks)


def test_margin_only_pages_after_references():
    blocks = [_blk("refs", "header", "References", 0)]
    for page in range(1, 4):
        blocks.append(_blk(str(page), "furniture", f"Sales in 202{page}", page, page=page))
    chunks = build_chunks(blocks)
    for block in blocks[1:]:
        assert any(block.text in chunk.content for chunk in chunks)


def test_header_levels_ranked_by_font_size():
    blocks = [
        _blk("h1", "header", "Title", 0, font_size=20),
        _blk("h2", "header", "Section", 1, font_size=14),
        _blk("h3", "header", "Subsection", 2, font_size=12),
        _blk("h4", "header", "Another section", 3, font_size=14),
    ]
    levels = assign_header_levels(blocks)
    assert levels["h1"] == 1
    assert levels["h2"] == 2
    assert levels["h4"] == 2  # same size as h2
    assert levels["h3"] == 3


def test_header_updates_section_path_and_clears_deeper(monkeypatch):
    # cut at every boundary so each section lands in its own chunk
    monkeypatch.setattr(config, "MIN_CHUNK_TOKENS", 0)
    monkeypatch.setattr(config, "INLINE_HEADER_TEXT", False)
    blocks = [
        _blk("h1", "header", "Methods", 0, font_size=16),
        _blk("t1", "text", "intro to methods", 1),
        _blk("h2", "header", "Setup", 2, font_size=12),
        _blk("t2", "text", "setup details", 3),
        _blk("h1b", "header", "Results", 4, font_size=16),
        _blk("t3", "text", "results text", 5),
    ]
    chunks = build_chunks(blocks)
    paths = {c.content: c.section_path for c in chunks}
    assert paths["intro to methods"].h1 == "Methods"
    assert paths["setup details"].h2 == "Setup"
    # new h1 clears h2
    assert paths["results text"].h1 == "Results"
    assert paths["results text"].h2 is None


def test_header_text_is_retrievable_in_chunk_body():
    """Headings must live in some chunk body, not only in section metadata."""
    blocks = [
        _blk("h1", "header", "Attention Is All You Need", 0, font_size=16),
        _blk("t1", "text", "we propose the Transformer", 1),
    ]
    chunks = build_chunks(blocks)
    assert any("Attention Is All You Need" in c.content for c in chunks)


def test_boundary_below_floor_does_not_split(monkeypatch):
    monkeypatch.setattr(config, "MIN_CHUNK_TOKENS", 50)
    monkeypatch.setattr(config, "INLINE_HEADER_TEXT", False)
    blocks = [
        _blk("t1", "text", "alpha beta gamma", 0),
        _blk("h", "header", "Section Two", 1, font_size=16),
        _blk("t2", "text", "delta epsilon zeta", 2),
    ]
    chunks = build_chunks(blocks)
    text_chunks = [c for c in chunks if c.chunk_type == "text"]
    assert len(text_chunks) == 1
    assert "alpha beta gamma" in text_chunks[0].content
    assert "delta epsilon zeta" in text_chunks[0].content


def test_boundary_above_floor_splits(monkeypatch):
    monkeypatch.setattr(config, "MIN_CHUNK_TOKENS", 2)
    monkeypatch.setattr(config, "INLINE_HEADER_TEXT", False)
    blocks = [
        _blk("t1", "text", "alpha beta gamma", 0),
        _blk("h", "header", "Section Two", 1, font_size=16),
        _blk("t2", "text", "delta epsilon zeta", 2),
    ]
    chunks = build_chunks(blocks)
    assert [c.content for c in chunks] == ["alpha beta gamma", "delta epsilon zeta"]


def test_chunk_keeps_the_section_it_started_in(monkeypatch):
    """Crossing a header to reach the floor must not relabel the earlier text."""


    monkeypatch.setattr(config, "MIN_CHUNK_TOKENS", 50)
    monkeypatch.setattr(config, "INLINE_HEADER_TEXT", False)
    blocks = [
        _blk("h1", "header", "Methods", 0, font_size=16),
        _blk("t1", "text", "short methods line", 1),
        _blk("h2", "header", "Results", 2, font_size=16),
        _blk("t2", "text", "short results line", 3),
    ]
    chunks = build_chunks(blocks)
    assert len(chunks) == 1
    assert chunks[0].section_path.h1 == "Methods"


def test_table_does_not_split_surrounding_prose(monkeypatch):
    monkeypatch.setattr(config, "MIN_CHUNK_TOKENS", 0)
    monkeypatch.setattr(config, "BREAK_TEXT_ON_TABLE", False)
    blocks = [
        _blk("t1", "text", "before the table", 0),
        _blk("tb", "table", "a b\n1 2", 1),
        _blk("t2", "text", "after the table", 2),
    ]
    chunks = build_chunks(blocks)
    text_chunks = [c for c in chunks if c.chunk_type == "text"]
    assert len(text_chunks) == 1
    assert "before the table" in text_chunks[0].content
    assert "after the table" in text_chunks[0].content
    assert any(c.chunk_type == "table" for c in chunks)


def test_text_accumulates_until_token_limit(monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNK_TOKENS", 5)
    monkeypatch.setattr(config, "CHUNK_OVERLAP_TOKENS", 0)
    blocks = [
        _blk("t1", "text", "one two three", 0),
        _blk("t2", "text", "four five six", 1),  # crosses limit -> flush
        _blk("t3", "text", "seven", 2),
    ]
    chunks = build_chunks(blocks)
    assert len(chunks) == 2


def test_chunk_overlap_carries_tail_into_next(monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNK_TOKENS", 6)
    monkeypatch.setattr(config, "CHUNK_OVERLAP_TOKENS", 3)
    blocks = [
        _blk("t1", "text", "a b c", 0),
        _blk("t2", "text", "d e f", 1),  # total 6 -> flush, t2 kept as overlap
        _blk("t3", "text", "g h i", 2),
    ]
    chunks = build_chunks(blocks)
    all_content = " ".join(c.content for c in chunks)
    # overlap tail (t2) must appear in more than one chunk
    assert sum("d e f" in c.content for c in chunks) >= 2
    # all content from all blocks must appear somewhere
    assert "a b c" in all_content
    assert "g h i" in all_content


def test_table_is_atomic_chunk():
    blocks = [
        _blk("h", "header", "Data", 0, font_size=16),
        _blk("tb", "table", "| a | b |\n| --- | --- |\n| 1 | 2 |", 1),
    ]
    chunks = build_chunks(blocks)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert table_chunks[0].source_block_ids == ["tb", "h"]
    assert table_chunks[0].content.startswith("Data\n| a | b |")


def test_table_chunk_opens_with_its_caption_wherever_it_stands():
    blocks = [
        _blk("p", "text", "unrelated words", 0),
        _blk("t", "table", "a 1", 1),
        _blk("c", "caption", "Table 1: scores", 2, caption_target="t"),
        _blk("f", "figure", "", 3),
        _blk("d", "caption", "Figure 1: a plot", 4, caption_target="f"),
    ]
    chunks = build_chunks(blocks)
    assert [(c.chunk_type, c.content) for c in chunks] == [
        ("text", "unrelated words"),
        ("table", "Table 1: scores\na 1"),
        ("figure_caption", "Figure 1: a plot"),
    ]


def test_table_context_stops_at_the_word_limit_and_the_page():
    blocks = [
        _blk("old", "text", "previous page", 0),
        _blk("p", "text", " ".join(f"w{i}" for i in range(100)), 1, page=1),
        _blk("t1", "table", "a 1", 2, page=1),
        _blk("t2", "table", "b 2", 3, page=1),
        _blk("t3", "table", "c 3", 4, page=2),
    ]
    tables = [c.content for c in build_chunks(blocks) if c.chunk_type == "table"]
    n = config.TABLE_CONTEXT_TOKENS
    assert tables == [" ".join(f"w{i}" for i in range(100 - n, 100)) + "\na 1", "b 2", "c 3"]


def test_caption_becomes_figure_caption_linked_to_target():
    blocks = [
        _blk("fig", "figure", "", 0),
        _blk("cap", "caption", "Figure 1: a plot", 1, caption_target="fig"),
    ]
    chunks = build_chunks(blocks)
    fc = [c for c in chunks if c.chunk_type == "figure_caption"]
    assert len(fc) == 1
    assert "fig" in fc[0].source_block_ids
    assert "cap" in fc[0].source_block_ids


def test_references_section_skipped():
    blocks = [
        _blk("h", "header", "References", 0, font_size=14),
        _blk("r1", "text", "[1] Some citation 2020", 1),
    ]
    chunks = build_chunks(blocks)
    assert chunks == []


def test_abstract_chunk_type():
    blocks = [
        _blk("h", "header", "Abstract", 0, font_size=14),
        _blk("a1", "text", "we present a system", 1),
    ]
    chunks = build_chunks(blocks)
    assert any(c.chunk_type == "abstract" for c in chunks)


def test_section_number_overrides_font_rank():
    """A document that marks depth by numbering, not by size.

    All four headings share one font size, so the font-rank signal alone would
    call every one of them level 1 and flatten the hierarchy completely.
    """
    blocks = [
        _blk("a", "header", "3 Method", 0, font_size=12),
        _blk("b", "header", "3.2 Setup", 1, font_size=12),
        _blk("c", "header", "3.2.1 Ablations", 2, font_size=12),
        _blk("d", "header", "4 Results", 3, font_size=12),
    ]
    levels = assign_header_levels(blocks)
    assert [levels["a"], levels["b"], levels["c"], levels["d"]] == [1, 2, 3, 1]


def test_font_rank_still_applies_to_unnumbered_headers():
    blocks = [
        _blk("a", "header", "Introduction", 0, font_size=18),
        _blk("b", "header", "2.1 Related work", 1, font_size=18),
        _blk("c", "header", "Background", 2, font_size=12),
    ]
    levels = assign_header_levels(blocks)
    assert levels["a"] == 1      # unnumbered, largest size
    assert levels["b"] == 2      # numbering wins over its (level-1) size
    assert levels["c"] == 2      # unnumbered, second size rank


def test_numbering_depth_ignores_non_headings():
    from docstruct.chunking.hierarchy_builder import numbering_depth

    assert numbering_depth("4 Experiments") == 1
    assert numbering_depth("4.2. Setup") == 2
    assert numbering_depth("  4.2.1 Ablation") == 3
    assert numbering_depth("4.2.1.7.3 Very deep") == 3      # clamped to HEADER_LEVELS
    assert numbering_depth("12") is None                    # a bare page number
    assert numbering_depth("Introduction") is None
    assert numbering_depth("") is None
    assert numbering_depth(None) is None
    assert numbering_depth("Section 3 covers this") is None  # not anchored


def test_numbering_depth_appendix_and_roman():
    from docstruct.chunking.hierarchy_builder import numbering_depth

    assert numbering_depth("A. Notation") == 1
    assert numbering_depth("A.1 Proof") == 2
    assert numbering_depth("B.2.1 Details") == 3
    assert numbering_depth("IV. Results") == 1
    assert numbering_depth("IX.1 Corollary") == 2
    # guards against false positives
    assert numbering_depth("A survey of methods") is None
    assert numbering_depth("ABSTRACT") is None
    assert numbering_depth("We propose") is None


def test_numbering_signal_can_be_switched_off(monkeypatch):
    monkeypatch.setattr(config, "HEADER_NUMBERING_LEVELS", False)
    blocks = [
        _blk("a", "header", "3 Method", 0, font_size=12),
        _blk("b", "header", "3.2 Setup", 1, font_size=12),
    ]
    levels = assign_header_levels(blocks)
    assert levels["a"] == levels["b"] == 1


def test_table_split_rows_emits_multiple_chunks_with_header(monkeypatch):
    from docstruct.extraction.table_extractor import serialize_table
    monkeypatch.setattr(config, "TABLE_SPLIT_ROWS", True)
    monkeypatch.setattr(config, "MAX_CHUNK_TOKENS", 6)
    grid = [["Quarter", "Revenue"]] + [[f"Q{i}", f"{i}.0"] for i in range(1, 9)]
    tbl = Block(
        bbox=make_bbox(0, 0, 100, 200),
        label="table",
        confidence=ConfidenceBreakdown(0.0, 0.8),
        page_num=0,
        block_id="tb",
        reading_order=0,
        text=serialize_table(grid),
        table_data=grid,
    )
    chunks = [c for c in build_chunks([tbl]) if c.chunk_type == "table"]
    assert len(chunks) > 1
    assert all(c.content.startswith("Quarter") for c in chunks)


def test_table_not_split_when_disabled():
    from docstruct.extraction.table_extractor import serialize_table
    grid = [["Quarter", "Revenue"]] + [[f"Q{i}", f"{i}.0"] for i in range(1, 30)]
    tbl = Block(
        bbox=make_bbox(0, 0, 100, 200),
        label="table",
        confidence=ConfidenceBreakdown(0.0, 0.8),
        page_num=0,
        block_id="tb",
        reading_order=0,
        text=serialize_table(grid),
        table_data=grid,
    )
    chunks = [c for c in build_chunks([tbl]) if c.chunk_type == "table"]
    assert len(chunks) == 1


def test_header_rank_by_weight_separates_bold_from_regular(monkeypatch):
    from docstruct.chunking.hierarchy_builder import assign_header_levels
    monkeypatch.setattr(config, "HEADER_RANK_BY_WEIGHT", True)
    monkeypatch.setattr(config, "HEADER_NUMBERING_LEVELS", False)
    bold = _blk("b", "header", "Bold Heading", 0, font_size=12)
    reg = _blk("r", "header", "Regular Heading", 1, font_size=12)
    bold.is_bold, reg.is_bold = True, False
    levels = assign_header_levels([bold, reg])
    assert levels["b"] < levels["r"]  # bold ranks above regular at equal size


def test_header_rank_by_weight_off_collapses_equal_size(monkeypatch):
    from docstruct.chunking.hierarchy_builder import assign_header_levels
    monkeypatch.setattr(config, "HEADER_NUMBERING_LEVELS", False)
    bold = _blk("b", "header", "Bold", 0, font_size=12)
    reg = _blk("r", "header", "Regular", 1, font_size=12)
    bold.is_bold, reg.is_bold = True, False
    levels = assign_header_levels([bold, reg])
    assert levels["b"] == levels["r"]  # default: size only


def test_references_kept_as_chunks_when_enabled(monkeypatch):
    monkeypatch.setattr(config, "KEEP_REFERENCES", True)
    blocks = [
        _blk("h", "header", "References", 0, font_size=14),
        _blk("r1", "text", "[1] Some citation 2020", 1),
        _blk("r2", "text", "[2] Another citation 2021", 2),
    ]
    chunks = build_chunks(blocks)
    refs = [c for c in chunks if c.chunk_type == "references"]
    assert len(refs) == 1
    assert "[1] Some citation 2020" in refs[0].content
    assert "[2] Another citation 2021" in refs[0].content


def test_mean_confidence_is_the_same_on_every_python_version():
    # Left-to-right addition (built-in sum() before 3.12) gives 0.4463 here.
    from docstruct.chunking.assembler import _metadata
    from docstruct.schema import SectionPath

    finals = [0.48] * 5 + [0.39] * 3
    blocks = [_blk(f"b{i}", "text", "w", i) for i in range(len(finals))]
    for block, final in zip(blocks, finals):
        block.confidence.final = final
    assert _metadata(SectionPath(), blocks)["mean_confidence"] == 0.4462


@pytest.mark.parametrize("heading, kept", [
    ("References to Prior Work", True),
    ("Bibliography of the Author", True),
    ("References", False),
    ("REFERENCES:", False),
    ("References and Notes", False),
    ("Works Cited", False),
])
def test_only_a_whole_references_heading_drops_its_section(heading, kept):
    chunks = build_chunks([
        _blk("h", "header", heading, 0, font_size=14),
        _blk("t", "text", "[1] A. Someone. In: Proceedings, 2020.", 1),
    ])
    assert bool(chunks) is kept


@pytest.mark.parametrize("appendix_size", [20, 16, 12])
def test_section_after_references_is_kept_at_any_level(appendix_size):
    chunks = build_chunks([
        _blk("h0", "header", "Introduction", 0, font_size=20),
        _blk("t0", "text", "intro words", 1),
        _blk("h1", "header", "References", 2, font_size=16),
        _blk("r", "text", "[1] A. Someone. A paper. In: Proceedings, 2020.", 3),
        _blk("h2", "header", "Appendix", 4, font_size=appendix_size),
        _blk("t", "text", "proof words", 5),
    ])
    text = " ".join(c.content for c in chunks)
    assert "Appendix" in text and "proof words" in text
    assert "Someone" not in text


def test_section_after_references_is_not_nested_under_them():
    chunks = build_chunks([
        _blk("h1", "header", "References", 0, font_size=20),
        _blk("h2", "header", "Appendix", 1, font_size=16),
        _blk("t", "text", "proof words", 2),
    ])
    assert (chunks[0].section_path.h1, chunks[0].section_path.h2) == (None, "Appendix")


def test_running_header_does_not_end_the_references():
    blocks = [_blk("h1", "header", "References", 0, font_size=20)]
    for page in range(3):
        head = _blk(f"run{page}", "header", f"{page} Journal of Tests", 1, font_size=12)
        cite = _blk(f"r{page}", "text", "[1] A. Someone. In: Proceedings, 2020.", 2)
        for block in (head, cite):
            block.page_num = page
            block.reading_order += 2 * page
        blocks += [head, cite]
    assert build_chunks(blocks) == []


_CITATION = ("[1] A. Aghajanyan, A. Gupta, and L. Zettlemoyer. Muppet: Massive multi-task "
             "representations. In Proceedings of EMNLP 2021, pages 5799-5811.")


def test_body_ordered_after_the_references_heading_is_kept():
    # Headings of a single-column page can all be ordered ahead of their bodies.
    chunks = build_chunks([
        _blk("h0", "header", "Conclusion", 0, font_size=14),
        _blk("h1", "header", "References", 1, font_size=14),
        _blk("t", "text", "We investigate the limitation of bounded memory", 2),
        _blk("r", "text", _CITATION, 3),
        _blk("n", "text", "10", 4),
    ])
    assert [c.content for c in chunks] == [
        "Conclusion\nWe investigate the limitation of bounded memory"]
    assert chunks[0].section_path.h1 == "Conclusion"


def test_tables_and_captions_after_references_are_kept():
    chunks = build_chunks([
        _blk("h", "header", "References", 0, font_size=14),
        _blk("r", "text", _CITATION, 1),
        _blk("c", "caption", "Table 5: Sales by year", 2),
        _blk("t", "table", "Sales 2019 2020 2021", 3),
    ])
    assert [c.chunk_type for c in chunks] == ["figure_caption", "table"]


def test_keep_references_loses_no_words(monkeypatch):
    monkeypatch.setattr(config, "KEEP_REFERENCES", True)
    blocks = []
    for page in range(3):
        cells = [("header", "References")] if page == 0 else []
        cells += [("header", f"Journal of Tests {page}"), ("text", _CITATION),
                  ("table", f"cell {page}"), ("caption", f"Table {page}: cells")]
        for label, text in cells:
            block = _blk(f"b{len(blocks)}", label, text, len(blocks), font_size=12)
            block.page_num = page
            if text.startswith("Journal"):
                block.bbox = make_bbox(0, 5, 100, 15)
            blocks.append(block)
    chunks = build_chunks(blocks)
    assert sorted(" ".join(c.content for c in chunks).split()) == sorted(
        " ".join(b.text for b in blocks).split())


def test_no_chunk_is_only_the_overlap_of_the_previous_one(monkeypatch):
    monkeypatch.setattr(config, "MAX_CHUNK_TOKENS", 20)
    monkeypatch.setattr(config, "CHUNK_OVERLAP_TOKENS", 5)
    blocks = [
        _blk("a", "text", " ".join(f"a{i}" for i in range(16)), 0),
        _blk("b", "text", "b0 b1 b2 b3", 1),
    ]
    assert len(build_chunks(blocks)) == 1
    more = build_chunks(blocks + [_blk("c", "text", "new words", 2)])
    assert more[1].content == "b0 b1 b2 b3\nnew words"


def test_reference_entry_detected_as_a_heading_does_not_end_the_references():
    chunks = build_chunks([
        _blk("h", "header", "References", 0, font_size=14),
        _blk("r1", "text", _CITATION, 1),
        _blk("x", "header", "Anton L, De Vine A, Polyak E", 2, font_size=11),
        _blk("r2", "text", "2019. HIF-1 stabilization. Placenta 80:41-47.", 3),
        _blk("a", "header", "Appendix", 4, font_size=12),
        _blk("n", "text", "12", 5),
        _blk("t", "text", "proof words", 6),
    ])
    assert [c.content for c in chunks] == [
        "Anton L, De Vine A, Polyak E\nAppendix\n12\nproof words"]


def test_numbered_exhibits_end_the_references():
    blocks = [_blk("h", "header", "References", 0, font_size=16)]
    for page in range(3):
        head = _blk(f"e{page}", "header", f"Exhibit {page + 1}", 1, font_size=16)
        body = _blk(f"b{page}", "text", "R. Carla paid 3-4 May 2021 and 7-9 June 2022.", 2)
        for block in (head, body):
            block.page_num = page
            block.reading_order += 2 * page
        blocks += [head, body]
    text = "\n".join(c.content for c in build_chunks(blocks))
    assert text.count("Exhibit") == text.count("Carla") == 3


def test_chunk_over_a_page_break_names_both_pages():
    from docstruct.document import Document
    from docstruct.query.retriever import RetrievalResult

    blocks = [_blk("a", "text", "the clause starts here and", 0), _blk("b", "text", "ends here", 1)]
    blocks[0].page_num, blocks[1].page_num = 3, 4
    (chunk,) = build_chunks(blocks)
    assert (chunk.page_num, chunk.page_end) == (3, 4)
    meta = Document("x.pdf", blocks, [chunk], {})._metadata(chunk)
    assert (meta["page"], meta["page_end"]) == (3, 4)
    assert "pages 4-5" in RetrievalResult("c", "", "text", 3, "", 0.5, 4).citation()
    assert "(page 4," in RetrievalResult("c", "", "text", 3, "", 0.5, 3).citation()


def test_a_long_block_is_cut_at_line_ends_only_when_asked():
    lines = [f"line {n} has five words" for n in range(40)]
    block = [_blk("a", "text", "\n".join(lines), 0)]
    assert len(build_chunks(block)) == 1
    with config.override(SPLIT_BLOCK_WORDS=20, MIN_CHUNK_TOKENS=20, MAX_CHUNK_TOKENS=40, CHUNK_OVERLAP_TOKENS=0):
        chunks = build_chunks(block)
    assert max(len(c.content.split()) for c in chunks) <= 60
    assert "\n".join(c.content for c in chunks).split("\n") == lines
    assert all(c.source_block_ids == ["a"] for c in chunks)
