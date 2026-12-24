"""Extract table cell grids and serialize them for retrieval and display."""

from __future__ import annotations

import logging
import re
from typing import List, Tuple

from pdfplumber.table import (
    Table,
    TableFinder,
    TableSettings,
    cells_to_tables,
    edges_to_intersections,
    intersections_to_cells,
)

from docstruct import config
from docstruct.extraction.text_extractor import _text_kwargs, crop_objects
from docstruct.geometry.tables import is_currency, is_number, text_grid
from docstruct.schema import Block


_log = logging.getLogger(__name__)

_CONTINUED_RE = re.compile(r"\b(?:continued|cont(?:'d|d)?\.?)(?:\W|$)", re.IGNORECASE)


class _BoundedTableFinder(TableFinder):
    """pdfplumber's finder, stopping before the quadratic steps on a pathological page."""

    def __init__(self, page, settings: dict | None) -> None:
        self.page = page
        self.settings = TableSettings.resolve(settings)
        self.intersections, self.cells, self.tables = {}, [], []
        self.edges = self.get_edges()
        if self._too_many(self.edges, "ruled lines"):
            return
        self.intersections = edges_to_intersections(
            self.edges,
            self.settings.intersection_x_tolerance,
            self.settings.intersection_y_tolerance,
        )
        if self._too_many(self.intersections, "ruled-line intersections"):
            return
        self.cells = intersections_to_cells(self.intersections)
        self.tables = [Table(page, group) for group in cells_to_tables(self.cells)]

    def _too_many(self, items, what: str) -> bool:
        if len(items) <= config.TABLE_MAX_INTERSECTIONS:
            return False
        _log.warning(
            "page %d: %d %s exceeds cap %d; skipping table detection",
            self.page.page_number - 1, len(items), what, config.TABLE_MAX_INTERSECTIONS,
        )
        return True


def find_tables(page, settings: dict | None = None) -> List[Table]:
    """``page.find_tables()``, bounded by ``TABLE_MAX_INTERSECTIONS``."""
    return _BoundedTableFinder(page, settings).tables


def _extract_tables(page, settings: dict | None) -> List[List[List[str | None]]]:
    text_settings = TableSettings.resolve(settings).text_settings or {}
    return [table.extract(**text_settings) for table in find_tables(page, settings)]


# Everything table finding reads: characters plus the three edge sources.
_TABLE_KINDS = ("char", "line", "rect", "curve")


def _ruled_grid(region) -> List[List[str]] | None:
    tables = _extract_tables(region, config.TABLE_SETTINGS or None)
    if not tables:
        return None
    best = max(tables, key=lambda t: len(t) * (len(t[0]) if t else 0))
    return [[(cell or "").strip() for cell in row] for row in best]


def _word_grid(region) -> List[List[str]] | None:
    upright = region.filter(lambda obj: obj.get("upright", True))
    return text_grid(upright.extract_words(**_text_kwargs()))


def _is_misruled(cell: str) -> bool:
    """Whether the cell is a currency sign, several rows of numbers, or several columns."""
    lines = [[t for t in line.split() if not is_currency(t)] for line in cell.splitlines()]
    if cell and not any(lines):
        return True
    rows = sum(len(line) == 1 and is_number(line[0]) for line in lines)
    return rows >= config.TABLE_MISRULED_CELLS or any(
        len(line) > 1 and is_number(line[-1]) and is_number(line[-2]) for line in lines
    )


def _is_sound(ruled: List[List[str]], raw: str) -> bool:
    """Whether the rules draw the whole grid, and not just bands behind some of it."""
    misruled = sum(_is_misruled(cell) for row in ruled for cell in row)
    return misruled < config.TABLE_MISRULED_CELLS and _grid_covers_region(
        serialize_table(ruled), raw
    )


def _best_grid(region, raw: str) -> Tuple[List[List[str]] | None, bool]:
    """The region's grid, and whether it is the ruled one."""
    ruled = _ruled_grid(region)
    if ruled and _is_sound(ruled, raw):
        return ruled, True
    if grid := _word_grid(region):
        return grid, False
    # One cell per line: no columns, but nothing missing either.
    return [[line] for line in raw.splitlines()] if ruled else None, False


def extract_table(region) -> List[List[str]] | None:
    """Return the cell grid of a cropped table region, or None.

    The ruled grid is used when it is complete; otherwise the rules are only partial and
    the grid is built from the word positions.
    """
    return _best_grid(region, region.extract_text(**_text_kwargs()) or "")[0]


def _md_cell(cell: str) -> str:
    """Escape what would end a Markdown table cell or row early."""
    cell = cell.replace("\\", "\\\\").replace("|", "\\|")
    return "<br>".join(cell.splitlines())


def table_to_markdown(grid: List[List[str]]) -> str:
    """Render a cell grid as a GitHub-flavored Markdown table.

    Used by ``Document.markdown`` for human-readable export. Chunk text uses
    :func:`table_to_plaintext` instead — Markdown pipes break the verbatim
    substring containment that retrieval relevance is scored on.
    """
    if not grid:
        return ""
    width = max(len(row) for row in grid)
    norm = [[_md_cell(c) for c in row] + [""] * (width - len(row)) for row in grid]
    lines = [
        "| " + " | ".join(norm[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for row in norm[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def table_to_plaintext(grid: List[List[str]]) -> str:
    """Render a cell grid as space-joined rows.

    Each row becomes one line of space-separated values. This preserves the
    verbatim cell content as substrings, matching how pdfplumber extract_text()
    renders table regions — which is what the Q&A gold standard is built from.
    Markdown pipes break substring-containment relevance checks.
    """
    if not grid:
        return ""
    return "\n".join("  ".join(cell for cell in row if cell) for row in grid)


def _looks_like_header(row: List[str]) -> bool:
    """Row 0 is a plausible header when every non-empty cell is non-numeric."""
    cells = [c for c in row if c]
    return bool(cells) and not any(re.search(r"\d", c) for c in cells)


def table_to_keyvalue(grid: List[List[str]]) -> str:
    """Render body rows as ``header: cell; ...`` pairs using row 0 as headers.

    Keeps a value's column identity ("Q3 revenue: 4.5") that space-joined rows lose,
    which is what makes a table chunk answerable for "what was X in Q3". Falls back to
    plaintext when row 0 is not a plausible header.
    """
    if not grid or len(grid) < 2 or not _looks_like_header(grid[0]):
        return table_to_plaintext(grid)
    headers = grid[0]
    lines = []
    for row in grid[1:]:
        pairs = [
            f"{headers[i]}: {cell}" if i < len(headers) and headers[i] else cell
            for i, cell in enumerate(row)
            if cell
        ]
        if pairs:
            lines.append("; ".join(pairs))
    return "\n".join(lines)


def serialize_table(grid: List[List[str]]) -> str:
    """Render a grid to chunk text using the configured serialization."""
    if config.TABLE_SERIALIZATION == "keyvalue":
        return table_to_keyvalue(grid)
    return table_to_plaintext(grid)


def _grid_covers_region(rendered: str, raw: str) -> bool:
    """Did the extracted grid keep most of the words actually in the region?

    ``extract_tables`` is ruled-line based, so on a table where only part of the
    grid is ruled it happily returns that fragment — and rendering only the
    fragment silently drops every unruled row from the block's text. Comparing
    word counts against the raw region text catches that.
    """
    raw_words = len(raw.split())
    if not raw_words:
        return True
    return len(rendered.split()) >= config.TABLE_GRID_MIN_COVERAGE * raw_words


def _cols(grid: List[List[str]]) -> int:
    return max((len(r) for r in grid), default=0)


def _continues(top: Block, bottom: Block) -> bool:
    """Whether ``bottom`` has the columns of ``top``, in the same place on the page."""
    if _cols(top.table_data) != _cols(bottom.table_data):
        return False
    width = top.bbox.page_width or 1.0
    return max(
        abs(top.bbox.x0 - bottom.bbox.x0), abs(top.bbox.x1 - bottom.bbox.x1)
    ) <= config.MULTIPAGE_TABLE_X_TOLERANCE * width


def merge_multipage_tables(blocks: List[Block]) -> List[Block]:
    """Join a table that goes on over page breaks, however many, into one block.

    The parts must follow each other with nothing but page furniture, or a caption that
    says "continued", in between. A header row repeated on the next page is dropped.
    """
    if not config.MERGE_MULTIPAGE_TABLES:
        return blocks

    drop: set = set()
    table: Block | None = None  # the last thing read, if that was a table
    between: List[Block] = []
    for block in sorted(blocks, key=lambda b: b.reading_order):
        if block.label == "furniture":
            continue
        if (
            table is not None
            and block.label in ("caption", "text", "header")
            and _CONTINUED_RE.search(block.text or "")
        ):
            between.append(block)
            continue
        if block.label != "table" or not block.table_data:
            table, between = None, []
            continue
        if table is None or block.page_num != table.last_page + 1 or not _continues(table, block):
            table, between = block, []
            continue
        rows, lines = block.table_data, (block.text or "").splitlines()
        if rows[0] == table.table_data[0]:
            rows = rows[1:]
            if lines[:1] == (table.text or "").splitlines()[:1]:
                lines = lines[1:]
        if table.parts is None:
            table.parts = [_part(table, len((table.text or "").splitlines()))]
        table.parts.append(_part(block, len(lines)))
        table.table_data = table.table_data + rows
        table.text = "\n".join([table.text or "", *lines])
        drop.update(b.block_id for b in (block, *between))
        between = []
    return [b for b in blocks if b.block_id not in drop]


def _part(block: Block, lines: int) -> dict:
    box = block.bbox
    return {"page": block.page_num, "bbox": [box.x0, box.y0, box.x1, box.y1], "lines": lines}


def populate_tables(page, blocks: List[Block]) -> None:
    """Set ``table_data`` and serialized ``text`` on one page's table blocks."""
    for block in blocks:
        if block.label != "table":
            continue
        region = crop_objects(page, block.bbox, _TABLE_KINDS)
        if region is None:
            continue
        raw = (region.extract_text(**_text_kwargs()) or "").strip()
        block.table_data, is_ruled = _best_grid(region, raw)
        # Unless a ruled grid holds every character, the page's own lines stay the text:
        # nothing is lost, and joining a wrapped cell cannot move words.
        plain = table_to_plaintext(block.table_data) if is_ruled else ""
        complete = sorted("".join(plain.split())) == sorted("".join(raw.split()))
        block.text = serialize_table(block.table_data) if complete else raw or None
