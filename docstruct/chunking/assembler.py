"""Assemble reading-ordered blocks into retrieval-ready chunks.

Walks blocks in reading order maintaining a running :class:`SectionPath`:

- header     -> updates the section path; its text opens the chunk it introduces
                (``INLINE_HEADER_TEXT``), so headings stay retrievable
- text       -> accumulated under the current section up to MAX_CHUNK_TOKENS
- table      -> atomic chunk (plaintext rows), never split, opened by its caption or,
                without one, by the last ``TABLE_CONTEXT_TOKENS`` words before it. One with
                a caption and under ``MIN_CHUNK_TOKENS`` words stays in the text instead,
                next to the prose that discusses it
- caption    -> goes with its table, or a figure_caption chunk linked to its figure
- figure     -> represented through its caption (standalone figures are skipped)
- abstract   -> emitted with chunk_type "abstract" (detected by section name)
- references -> citation text under a references heading becomes "references" chunks
                (dropped with ``KEEP_REFERENCES = False``); anything there that does
                not read like citations stays in its section

A structural boundary only *ends* the running text chunk once it holds at least
``MIN_CHUNK_TOKENS`` words; below the floor the boundary is crossed and the buffer
keeps accumulating. Tables and captions emit their own chunk without splitting the
prose around them unless ``BREAK_TEXT_ON_TABLE`` / ``BREAK_TEXT_ON_CAPTION`` say so.
Together these stop a page of prose interleaved with figures from collapsing into a
handful of unretrievable stubs.

A chunk is attributed to the section it *started* in, so crossing a header to reach
the floor never silently relabels the text that came before it.

Token counts approximate with whitespace word counts to stay tokenizer-free.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, List, Optional, Set

from docstruct import config
from docstruct.schema import Block, Chunk, SectionPath
from docstruct.chunking.hierarchy_builder import assign_header_levels
from docstruct.extraction.furniture import _normalize

# The whole heading must match: "References to Prior Work" is an ordinary section.
_REFERENCES_RE = re.compile(
    r"^\s*(references|bibliography|works\s+cited)"
    r"(\s+(and\s+(notes|further\s+reading)|cited|\(?continued\)?))?[\s.:]*$",
    re.IGNORECASE,
)
_CITATION_MARK_RE = re.compile(
    r"\b(?:19|20)\d\d[a-z]?\b|\b[A-Z]\.|\d\s?[-\u2013]\s?\d"
    r"|^\s*(?:\[\d+\]|\d{1,3}\.\s(?=[A-Z]))"
    r"|(?i:\bdoi\b|arxiv|https?://|\bet al\b|\bpp\.|\bin:"
    r"|\b(?:proceedings|conference|journal)\b)",
    re.MULTILINE,
)
# "Exhibit 1", "Exhibit 2" on consecutive pages are headings, not one running header.
_NUMBERED_HEADING_RE = re.compile(r"(?!page\b)[a-z]+ #\W*")
_ABSTRACT_RE = re.compile(r"^\s*abstract\b", re.IGNORECASE)


def _section_names(section: SectionPath) -> List[str]:
    return [s for s in (section.h1, section.h2, section.h3) if s]


def _in_abstract(section: SectionPath) -> bool:
    return any(_ABSTRACT_RE.match(s) for s in _section_names(section))


def set_section(section: SectionPath, level: int, name: Optional[str]) -> None:
    if level <= 1:
        section.h1, section.h2, section.h3 = name, None, None
    elif level == 2:
        section.h2, section.h3 = name, None
    else:
        section.h3 = name


def _is_citation_text(text: str) -> bool:
    marks = len(_CITATION_MARK_RE.findall(text))
    return marks >= config.REFERENCE_MIN_CITATION_DENSITY * max(len(text.split()), 1)


def _running_line_ids(blocks: List[Block]) -> Set[str]:
    """Ids of lines repeated at the same height on FURNITURE_MIN_PAGES pages."""
    lines: Dict[tuple, List[Block]] = defaultdict(list)
    for block in blocks:
        if block.label in ("header", "text"):
            line = _normalize(block.text or "")
            if _NUMBERED_HEADING_RE.fullmatch(line):
                continue
            band = round(block.bbox.y0 / config.FURNITURE_Y_TOLERANCE)
            lines[(line, band)].append(block)
    return {
        b.block_id
        for group in lines.values()
        if len({b.page_num for b in group}) >= config.FURNITURE_MIN_PAGES
        for b in group
    }


def _token_count(blocks: List[Block]) -> int:
    return sum(len((b.text or "").split()) for b in blocks)


def _table_segments(block: Block) -> List[str]:
    """Rendered text for a table block: one string, or several when TABLE_SPLIT_ROWS
    splits an oversized table by rows (repeating the header row per segment)."""
    text = block.text or ""
    grid = block.table_data
    if not (config.TABLE_SPLIT_ROWS and grid and len(grid) > 2):
        return [text] if text.strip() else []
    if len(text.split()) <= config.MAX_CHUNK_TOKENS:
        return [text]

    from docstruct.extraction.table_extractor import serialize_table

    header, body = grid[0], grid[1:]
    segments: List[str] = []
    current: List[List[str]] = [header]
    for row in body:
        trial = current + [row]
        if len(current) > 1 and len(serialize_table(trial).split()) > config.MAX_CHUNK_TOKENS:
            segments.append(serialize_table(current))
            current = [header, row]
        else:
            current = trial
    if len(current) > 1:
        segments.append(serialize_table(current))
    return segments or ([text] if text.strip() else [])


def _table_context(ordered: List[Block], index: int) -> List[Block]:
    """Blocks before a table that say what it shows, back to the nearest heading."""
    context: List[Block] = []
    for block in reversed(ordered[:index]):
        if (
            block.page_num != ordered[index].page_num
            or block.label in ("table", "figure")
            or _token_count(context) >= config.TABLE_CONTEXT_TOKENS
        ):
            break
        context.insert(0, block)
        if block.label == "header":
            break
    return context


def _snapshot(section: SectionPath) -> SectionPath:
    return SectionPath(section.h1, section.h2, section.h3)


def _metadata(section: SectionPath, blocks: List[Block]) -> dict:
    # fsum: built-in sum() rounds floats differently from Python 3.12 on.
    finals = [b.confidence.final for b in blocks if b.confidence]
    return {
        "h1": section.h1,
        "h2": section.h2,
        "h3": section.h3,
        "mean_confidence": round(math.fsum(finals) / len(finals), 4) if finals else None,
    }


def build_chunks(
    blocks: List[Block], levels: Optional[Dict[str, int]] = None
) -> List[Chunk]:
    """Build the chunk list from reading-ordered, text-populated blocks."""
    if levels is None:
        levels = assign_header_levels(blocks)

    ordered = sorted(blocks, key=lambda b: b.reading_order)
    section = SectionPath()
    chunks: List[Chunk] = []
    buffer: List[Block] = []
    buffer_section: Optional[SectionPath] = None
    carried = 0  # leading buffer blocks already emitted, kept as overlap
    ref_buffer: List[Block] = []
    ref_path = SectionPath("References")
    # Level of the open references heading. `section` stays on the section before it,
    # so nothing kept from here on is filed under "References".
    refs_level: Optional[int] = None
    running_lines = _running_line_ids(ordered)
    captioned = {b.caption_target_id for b in ordered if b.label == "caption"}
    small_tables = {
        b.block_id
        for b in ordered
        if b.label == "table"
        and b.block_id in captioned
        and 0 < _token_count([b]) < config.MIN_CHUNK_TOKENS
    }
    large_tables = {
        b.block_id for b in ordered if b.label == "table" and _token_count([b])
    } - small_tables
    captions: Dict[Optional[str], List[Block]] = defaultdict(list)
    for block in ordered:
        if block.label == "caption" and block.caption_target_id in large_tables:
            captions[block.caption_target_id].append(block)

    def is_page_line(block: Block) -> bool:
        text = (block.text or "").strip()
        return not text or text.isdigit() or block.block_id in running_lines

    def citations_follow(index: int) -> bool:
        for block in ordered[index + 1:]:
            if block.label == "text" and not is_page_line(block):
                return _is_citation_text(block.text or "")
        return False

    def skip_reference(block: Block) -> None:
        if config.KEEP_REFERENCES and (block.text or "").strip():
            ref_buffer.append(block)

    counter = 0

    def emit(
        chunk_type: str,
        content: str,
        blocks_in: List[Block],
        ids=None,
        section_path: Optional[SectionPath] = None,
    ) -> None:
        nonlocal counter
        if not content.strip():
            return
        path = section_path if section_path is not None else _snapshot(section)
        chunks.append(
            Chunk(
                chunk_id=f"chunk_{counter:04d}",
                chunk_type=chunk_type,
                content=content.strip(),
                section_path=path,
                page_num=blocks_in[0].page_num,
                reading_order=blocks_in[0].reading_order,
                source_block_ids=ids or [b.block_id for b in blocks_in],
                metadata=_metadata(path, blocks_in),
                page_end=max(b.page_num for b in blocks_in),
            )
        )
        counter += 1

    def buffer_append(block: Block) -> None:
        """Add a block to the running text buffer, tracking where the chunk began."""
        nonlocal buffer_section
        if not (block.text or "").strip():
            return
        if not buffer:
            buffer_section = _snapshot(section)
        buffer.append(block)

    def flush_text(keep_overlap: bool = False, force: bool = True) -> None:
        """Emit the running text buffer.

        ``force=False`` is a structural boundary: the buffer is only cut if it
        already holds ``MIN_CHUNK_TOKENS`` words, otherwise the boundary is crossed
        and accumulation continues.
        """
        nonlocal buffer, buffer_section, carried
        if not buffer:
            return
        path = buffer_section if buffer_section is not None else _snapshot(section)
        if not force and _token_count(buffer) < config.MIN_CHUNK_TOKENS:
            return
        if len(buffer) == carried:
            buffer, buffer_section, carried = [], None, 0
            return
        chunk_type = "abstract" if _in_abstract(path) else "text"
        content = "\n".join(b.text for b in buffer if b.text)
        emit(chunk_type, content, buffer, section_path=path)
        if keep_overlap and config.CHUNK_OVERLAP_TOKENS > 0:
            overlap: List[Block] = []
            words = 0
            for block in reversed(buffer):
                bw = len((block.text or "").split())
                if words + bw > config.CHUNK_OVERLAP_TOKENS:
                    break
                overlap.insert(0, block)
                words += bw
            buffer = overlap
            buffer_section = _snapshot(section) if overlap else None
            carried = len(overlap)
        else:
            buffer, buffer_section, carried = [], None, 0

    def boundary_flush() -> None:
        flush_text(keep_overlap=config.OVERLAP_ON_BOUNDARY, force=False)

    for index, block in enumerate(ordered):
        if block.label == "header":
            # A running header on a bibliography page does not end the bibliography,
            # nor does a lower-level heading (often a misread entry) that is followed
            # by more citations.
            if refs_level is not None and block.block_id in running_lines:
                skip_reference(block)
                continue
            boundary_flush()
            name = (block.text or "").strip()
            level = levels.get(block.block_id, config.HEADER_LEVELS)
            if refs_level is not None and (
                level <= refs_level or not citations_follow(index)
            ):
                set_section(section, refs_level, None)
                refs_level = None
            if _REFERENCES_RE.match(name):
                refs_level = level
                ref_path = _snapshot(section)
                set_section(ref_path, level, name)
                skip_reference(block)
                continue
            set_section(section, level, name)
            if config.INLINE_HEADER_TEXT:
                buffer_append(block)

        elif block.block_id in small_tables or (
            block.label == "caption" and block.caption_target_id in small_tables
        ):
            buffer_append(block)
            if _token_count(buffer) >= config.MAX_CHUNK_TOKENS:
                flush_text(keep_overlap=True)

        elif block.label == "table":
            if config.BREAK_TEXT_ON_TABLE:
                boundary_flush()
            context = captions.get(block.block_id, [])
            lead = "\n".join(b.text or "" for b in context)
            if not context and refs_level is None:
                context = _table_context(ordered, index)
                words = [w for b in context for w in (b.text or "").split()]
                lead = " ".join(words[-config.TABLE_CONTEXT_TOKENS :])
            for segment in _table_segments(block):
                emit("table", f"{lead}\n{segment}", [block, *context])

        elif block.label == "caption":
            if config.BREAK_TEXT_ON_CAPTION:
                boundary_flush()
            if block.caption_target_id in captions:
                continue  # it opens the chunk of its table
            ids = [block.block_id]
            if block.caption_target_id:
                ids.append(block.caption_target_id)
            emit("figure_caption", block.text or "", [block], ids=ids)

        elif block.label == "figure":
            continue

        else:  # text
            if refs_level is not None and (
                is_page_line(block) or _is_citation_text(block.text or "")
            ):
                skip_reference(block)
                continue
            buffer_append(block)
            if _token_count(buffer) >= config.MAX_CHUNK_TOKENS:
                flush_text(keep_overlap=True)

    flush_text()

    # References are dropped by default; when kept, emit them as their own chunks,
    # sized like text chunks and attributed to the references section.
    if ref_buffer:
        segment: List[Block] = []
        for block in ref_buffer:
            segment.append(block)
            if _token_count(segment) >= config.MAX_CHUNK_TOKENS:
                emit("references", "\n".join(b.text for b in segment if b.text),
                     segment, section_path=ref_path)
                segment = []
        if segment:
            emit("references", "\n".join(b.text for b in segment if b.text),
                 segment, section_path=ref_path)

    # Tables and captions emit while the text buffer is still open, so chunks are
    # produced out of document order. Restore reading order and renumber, so
    # chunk_id ordering means what callers assume it means.
    chunks.sort(key=lambda c: c.reading_order)
    for index, chunk in enumerate(chunks):
        chunk.chunk_id = f"chunk_{index:04d}"
    return chunks
