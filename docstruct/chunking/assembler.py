"""Assemble reading-ordered blocks into retrieval-ready chunks.

Walks blocks in reading order maintaining a running :class:`SectionPath`:

- header     -> updates the section path; its text opens the chunk it introduces
                (``INLINE_HEADER_TEXT``), so headings stay retrievable
- text       -> accumulated under the current section up to MAX_CHUNK_TOKENS
- table      -> atomic chunk (plaintext rows), never split, opened by its caption or,
                without one, by the last ``TABLE_CONTEXT_TOKENS`` words before it
- furniture  -> page numbers are left out; a running header or footer stands once in a
                chunk, because its title or chapter name helps to find the chunk
- caption    -> part of the chunk of its table or figure, or a figure_caption chunk
- figure     -> its caption with the labels drawn on it; without a caption, the labels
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
import statistics
from collections import defaultdict
from dataclasses import replace
from typing import Dict, List, Optional, Set, Tuple

from docstruct import config
from docstruct.schema import Block, Chunk, SectionPath
from docstruct.chunking.hierarchy_builder import assign_header_levels
from docstruct.chunking.references import WARNING_RE, link_references
from docstruct.extraction.furniture import NUMBERED_HEADING_RE, _normalize
from docstruct.geometry.tables import is_number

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
_NOTE_RE = re.compile(
    r"\s*(?:[*\u2020\u2021\u00a7#]|\(?[a-z0-9]\)\s|[a-z]\s+[A-Z]|[\u00b9\u00b2\u00b3]|(?i:notes?|sources?)\b\s*[:.\-])"
)
_WORDS_RE = re.compile(r"[^\W\d_]{3,}")
_ABSTRACT_RE = re.compile(r"^\s*abstract\b", re.IGNORECASE)


def _section_names(section: SectionPath) -> List[str]:
    return [s for s in (section.h1, section.h2, section.h3) if s]


def _in_abstract(section: SectionPath) -> bool:
    return any(_ABSTRACT_RE.match(s) for s in _section_names(section))


def _set_section(section: SectionPath, level: int, name: Optional[str]) -> None:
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
            if NUMBERED_HEADING_RE.fullmatch(line):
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


def _pieces(block: Block) -> List[Block]:
    """A text block cut at line ends into parts of about ``SPLIT_BLOCK_WORDS`` words."""
    limit = config.SPLIT_BLOCK_WORDS
    if not limit or len((block.text or "").split()) <= limit:
        return [block]
    parts: List[List[str]] = [[]]
    words = 0
    for line in block.text.split("\n"):
        n = len(line.split())
        if parts[-1] and words + n > limit:
            parts.append([])
            words = 0
        parts[-1].append(line)
        words += n
    return [replace(block, text="\n".join(lines)) for lines in parts]


def _header_lines(block: Block) -> int:
    """Lines of a table before its first row of figures, when a grid says which they are."""
    if block.is_label_table:
        return 0
    grid = block.table_data or []
    for n, row in enumerate(grid[: config.TABLE_MAX_HEADER_ROWS]):
        if any(is_number(cell) for cell in row[1:]):
            return n
    return min(1, len(grid) - 1) if grid else 0


def _table_segments(block: Block) -> List[Tuple[str, int, int]]:
    """A table's text with its first and last page: whole, or in parts of up to
    ``MAX_CHUNK_TOKENS`` words that each repeat the header lines."""
    lines = (block.text or "").splitlines()
    if not any(line.strip() for line in lines):
        return []
    pages = [block.page_num] * len(lines)
    if block.parts:
        pages = [part["page"] for part in block.parts for _ in range(part["lines"])]
        pages += [block.last_page] * (len(lines) - len(pages))
    n = _header_lines(block)
    header = lines[:n]
    size = [len(line.split()) for line in lines]
    limit = config.MAX_CHUNK_TOKENS
    if not config.TABLE_SPLIT_ROWS or sum(size) <= config.TABLE_SPLIT_SLACK * limit or 2 * sum(size[:n]) > limit:
        return [(block.text, block.page_num, block.last_page)]
    segments: List[Tuple[str, int, int]] = []
    start, words = n, sum(size[:n])
    for i in range(n, len(lines) + 1):
        if i == len(lines) or i > start and words + size[i] > limit:
            segments.append(("\n".join(header + lines[start:i]), pages[start], pages[i - 1]))
            start, words = i, sum(size[:n])
        if i < len(lines):
            words += size[i]
    return segments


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


def _is_slides(ordered: List[Block]) -> bool:
    """Pages wider than high that hold few words, as a presentation saved as PDF."""
    words: Dict[int, int] = defaultdict(int)
    wide: Dict[int, bool] = {}
    for block in ordered:
        words[block.page_num] += len((block.text or "").split())
        wide[block.page_num] = block.bbox.page_width >= config.SLIDE_MIN_ASPECT * block.bbox.page_height
    return (
        bool(words)
        and 2 * sum(wide.values()) > len(wide)
        and statistics.median(words.values()) <= config.SLIDE_MAX_WORDS
    )


def _table_notes(ordered: List[Block], index: int) -> List[Block]:
    """The footnotes and the source line right under a table."""
    table = ordered[index]
    bottom = table.parts[-1]["bbox"][3] if table.parts else table.bbox.y1
    notes: List[Block] = []
    for block in ordered[index + 1:]:
        lines = (block.text or "").splitlines()
        if (
            not lines
            or block.label not in ("text", "caption")
            or block.page_num != table.last_page
            or not _NOTE_RE.match(block.text)
            or len(block.text.split()) > config.TABLE_NOTE_WORDS
            or not 0 <= block.bbox.y0 - bottom + 1 <= config.TABLE_NOTE_GAP * block.bbox.height / len(lines) + 1
        ):
            break
        notes.append(block)
        bottom = block.bbox.y1
    return notes


def _is_running_text(block: Block) -> bool:
    """A running header or footer that says something, unlike a page number."""
    return config.RUNNING_TEXT_IN_CHUNKS and len(_WORDS_RE.findall(block.text or "")) >= 2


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
    blocks: List[Block], levels: Optional[Dict[str, int]] = None, *, outline_paths=None
) -> List[Chunk]:
    """Build the chunk list from reading-ordered, text-populated blocks."""
    if levels is None:
        levels = assign_header_levels(blocks)

    ordered = sorted(
        (b for b in blocks if b.label != "furniture" or _is_running_text(b)), key=lambda b: b.reading_order
    )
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
    # What a caption names and holds text itself: both go into one chunk.
    named = {b.block_id for b in ordered if b.label in ("table", "figure") and (b.text or "").strip()}
    captions: Dict[Optional[str], List[Block]] = defaultdict(list)
    for block in ordered:
        if block.label == "caption" and block.caption_target_id in named:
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

    offsets = {}
    counter = 0

    def emit(
        chunk_type: str,
        content: str,
        blocks_in: List[Block],
        ids=None,
        section_path: Optional[SectionPath] = None,
        pages: Optional[Tuple[int, int]] = None,
    ) -> None:
        nonlocal counter
        if not content.strip():
            return
        path = section_path if section_path is not None else _snapshot(section)
        if outline_paths:
            # Only the emitted metadata changes. The buffer and reference logic use the original path.
            middle = 0 if chunk_type == "table" else len(content.split()) // 2
            anchor = blocks_in[0]
            if chunk_type in ("text", "abstract", "references"):
                for anchor in blocks_in:
                    size = len((anchor.text or "").split())
                    if middle < size:
                        break
                    middle -= size
            middle += offsets.get(id(anchor), 0)
            changes = outline_paths[anchor.block_id]
            outline = next(p for start, p in reversed(changes) if start <= middle)
            if outline:
                path = SectionPath(*outline)
        chunks.append(
            Chunk(
                chunk_id=f"chunk_{counter:04d}",
                chunk_type=chunk_type,
                content=content.strip(),
                section_path=path,
                page_num=pages[0] if pages else blocks_in[0].page_num,
                reading_order=blocks_in[0].reading_order,
                source_block_ids=ids or list(dict.fromkeys(b.block_id for b in blocks_in)),
                metadata=_metadata(path, blocks_in),
                page_end=pages[1] if pages else max(b.last_page for b in blocks_in),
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
        # A warning belongs to the step after it.
        held = []
        if keep_overlap and len(buffer) > carried + 1 and WARNING_RE.match(buffer[-1].text or ""):
            if len(buffer[-1].text.split()) <= config.WARNING_MAX_WORDS:
                held = [buffer.pop()]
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
        for block in held:
            buffer_append(block)

    def boundary_flush() -> None:
        flush_text(keep_overlap=config.OVERLAP_ON_BOUNDARY, force=False)

    slides = _is_slides(ordered)
    noted: Set[str] = set()  # footnotes that went into the chunk of their table
    for index, block in enumerate(ordered):
        if slides and buffer and block.page_num != buffer[-1].page_num:
            if _token_count(buffer) >= config.SLIDE_MIN_WORDS:
                flush_text()
        if block.block_id in noted:
            continue
        if block.label == "furniture":
            line = _normalize(block.text)
            if refs_level is None and all(
                b.label != "furniture" or _normalize(b.text) != line for b in buffer
            ):
                buffer_append(block)
            continue
        if block.label == "header":
            # A running header on a bibliography page does not end the bibliography,
            # nor does a lower-level heading (often a misread entry) that is followed
            # by more citations.
            if refs_level is not None and block.block_id in running_lines:
                skip_reference(block)
                continue
            if not slides:
                boundary_flush()
            name = (block.text or "").strip()
            level = levels.get(block.block_id, config.HEADER_LEVELS)
            if refs_level is not None and (
                level <= refs_level or not citations_follow(index)
            ):
                _set_section(section, refs_level, None)
                refs_level = None
            if _REFERENCES_RE.match(name):
                refs_level = level
                ref_path = _snapshot(section)
                _set_section(ref_path, level, name)
                skip_reference(block)
                continue
            _set_section(section, level, name)
            if config.INLINE_HEADER_TEXT:
                buffer_append(block)

        elif block.label == "table":
            if config.BREAK_TEXT_ON_TABLE:
                boundary_flush()
            context = captions.get(block.block_id, [])
            lead = "\n".join(b.text or "" for b in context)
            if not context and refs_level is None:
                context = _table_context(ordered, index)
                words = [w for b in context for w in (b.text or "").split()]
                lead = " ".join(words[-config.TABLE_CONTEXT_TOKENS :])
            notes = _table_notes(ordered, index)
            noted.update(b.block_id for b in notes)
            tail = "".join(f"\n{b.text}" for b in notes)
            for segment, first, last in _table_segments(block):
                emit("table", f"{lead}\n{segment}{tail}", [block, *context, *notes], pages=(first, last))

        elif block.label == "caption":
            if config.BREAK_TEXT_ON_CAPTION:
                boundary_flush()
            if block.caption_target_id in captions:
                continue  # it opens the chunk of its table or figure
            ids = [block.block_id]
            if block.caption_target_id:
                ids.append(block.caption_target_id)
            emit("figure_caption", block.text or "", [block], ids=ids)

        elif block.label == "figure":
            context = captions.get(block.block_id, [])
            labels = len((block.text or "").split())
            if context or labels >= config.FIGURE_MIN_CHUNK_WORDS and not slides:
                lead = "".join(f"{b.text}\n" for b in context)
                emit("figure_caption" if context else "figure", f"{lead}{block.text or ''}", [block, *context])
            else:
                buffer_append(block)

        else:  # text
            if refs_level is not None and (
                is_page_line(block) or _is_citation_text(block.text or "")
            ):
                skip_reference(block)
                continue
            offset = 0
            for piece in _pieces(block):
                if outline_paths and piece is not block:
                    offsets[id(piece)] = offset
                    offset += len(piece.text.split())
                buffer_append(piece)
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
    link_references(chunks, blocks)
    return chunks
