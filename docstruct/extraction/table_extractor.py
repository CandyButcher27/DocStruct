"""Extract table cell grids and serialize them for retrieval and display."""

from __future__ import annotations

import logging
import re
from bisect import bisect_left
from itertools import zip_longest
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
from docstruct.extraction.text_extractor import _text_kwargs, crop_objects, reading_order
from docstruct.geometry.tables import YEAR_RE, TableGrid, is_currency, is_number, text_table
from docstruct.schema import Block, BoundingBox


_log = logging.getLogger(__name__)

# "Table 3. Results (continued)", "Cont'd", "Continued on next page", and not a sentence with the word in it.
_CONTINUED_RE = re.compile(
    r"(?:\(?table\b.*?)?\(?\b(?:continued|cont(?:'d|d)?)\b\.?(?:\s+(?:on|from)\b.{0,30})?\)?\.?", re.IGNORECASE | re.DOTALL
)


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


# Everything table finding reads: characters plus the three edge sources.
_TABLE_KINDS = ("char", "line", "rect", "curve")


def _is_figure(cell: str) -> bool:
    return is_number(cell) and not YEAR_RE.fullmatch(cell)


def _ruled_grid(region) -> TableGrid | None:
    settings = config.TABLE_SETTINGS or None
    tables = find_tables(region, settings)
    if not tables:
        return None
    table = max(tables, key=lambda t: len({b[0] for b in t.cells}) * len({b[1] for b in t.cells}))
    left, top, right, bottom = region.bbox
    table.cells = [
        cell for cell in table.cells
        if left <= (cell[0] + cell[2]) / 2 <= right and top <= (cell[1] + cell[3]) / 2 <= bottom
    ]
    if not table.cells:
        return None
    raw = table.extract(**(TableSettings.resolve(settings).text_settings or {}))
    grid = [[reading_order((cell or "").strip(), region) for cell in row] for row in raw]
    xs = sorted({b[0] for b in table.cells})
    ys = sorted({b[1] for b in table.cells})
    spans = []
    # None can mean either direction or a hole in a partial grid. Use the anchor's edges.
    for r, row in enumerate(table.rows):
        for c, box in enumerate(row.cells):
            if box is None:
                continue
            end = bisect_left(xs, box[2])
            bottom = bisect_left(ys, box[3])
            if (end > c + 1 or bottom > r + 1) and all(
                raw[i][j] is None for i in range(r, bottom) for j in range(c, end) if (i, j) != (r, c)
            ):
                spans.append(dict(row=r, column=c, rows=bottom - r, columns=end - c))
    header = next((i for i, row in enumerate(grid) if any(map(_is_figure, row[1:]))), None)
    return TableGrid(grid, spans, header)


def _word_grid(region) -> TableGrid | None:
    upright = region.filter(lambda obj: obj.get("upright", True))
    return text_table(upright.extract_words(**_text_kwargs()))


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
    if _cols(ruled) < 2:
        return False
    misruled = sum(_is_misruled(cell) for row in ruled for cell in row)
    return misruled < config.TABLE_MISRULED_CELLS and _grid_covers_region(
        serialize_table(ruled), raw
    )


def _best_grid(region, raw: str) -> Tuple[TableGrid | None, bool]:
    """The region's grid, and whether it is the ruled one."""
    ruled = _ruled_grid(region)
    if ruled and _is_sound(ruled.data, raw):
        return ruled, True
    if grid := _word_grid(region):
        for row in grid.data:
            row[:] = [reading_order(cell, region) for cell in row]
        return grid, False
    # One cell per line: no columns, but nothing missing either.
    return TableGrid([[line] for line in raw.splitlines()], []) if ruled else None, False


def extract_table(region) -> List[List[str]] | None:
    """Return the cell grid of a cropped table region, or None.

    The ruled grid is used when it is complete; otherwise the rules are only partial and
    the grid is built from the word positions.
    """
    grid, _ = _best_grid(region, reading_order(region.extract_text(**_text_kwargs()) or "", region))
    return grid.data if grid else None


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


def merge_multipage_tables(
    blocks: List[Block], continuations: dict[int, BoundingBox] | None = None
) -> List[Block]:
    """Join a table that goes on over page breaks, however many, into one block.

    The parts must follow each other with nothing but page furniture, or a caption that
    says "continued", in between. A header row repeated on the next page is dropped.
    """
    if not config.MERGE_MULTIPAGE_TABLES:
        return blocks

    drop: set = set()
    table: Block | None = None  # the last thing read, if that was a table
    last_table = None
    between: List[Block] = []
    for block in sorted(blocks, key=lambda b: b.reading_order):
        if block.label == "furniture":
            continue
        if (
            table is not None
            and block.label in ("caption", "text", "header")
            and _CONTINUED_RE.fullmatch((block.text or "").strip())
        ):
            between.append(block)
            continue
        if block.label != "table" or not block.table_data:
            table, between = None, []
            continue
        recovered = continuations is not None and continuations.get(block.page_num) == block.bbox
        if recovered and table is None:
            table = last_table
        last_table = block
        if table is None or block.page_num != table.last_page + 1 or not _continues(table, block):
            table, between = block, []
            continue
        rows, lines = block.table_data, (block.text or "").splitlines()
        skip = 0 if recovered or table.is_label_table else table.header_rows or 1
        if rows[:skip] != table.table_data[:skip] or any(
            s["row"] < skip < s["row"] + s["rows"] for s in block.table_spans or ()
        ):
            skip = 0
        if skip and lines[:skip] == (table.text or "").splitlines()[:skip]:
            lines = lines[skip:]
        split = not skip and bool(rows[0]) and not rows[0][0].strip() and (recovered or continuations is None)
        if split and (
            any(s["row"] == 0 for s in block.table_spans or ())
            or any(s["row"] + s["rows"] == len(table.table_data) for s in table.table_spans or ())
        ):
            split = False
        offset = len(table.table_data) - skip - int(split)
        if block.table_spans:
            table.table_spans = (table.table_spans or []) + [
                {**s, "row": s["row"] + offset} for s in block.table_spans if s["row"] >= skip
            ]
        if table.parts is None:
            table.parts = [_part(table, len((table.text or "").splitlines()))]
        table.parts.append(_part(block, len(lines)))
        if table.is_label_table and block.is_label_table and _cols(rows) == 2 and not rows[0][0]:
            label, value = table.table_data[-1]
            table.table_data = table.table_data[:-1] + [[label, "\n".join(filter(None, [value, rows[0][1]]))]]
            rows = rows[1:]
        elif split:
            table.table_data[-1] = [
                " ".join(filter(None, pair)) for pair in zip_longest(table.table_data[-1], rows[0], fillvalue="")
            ]
            skip = 1
        table.table_data = table.table_data + rows[skip:]
        last_table = table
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
        box = block.bbox
        if block.is_label_table:
            region = page.within_bbox((box.x0, box.y0, box.x1, box.y1), strict=False)
            block.table_data = [[reading_order(cell, region) for cell in row] for row in block.table_data]
        else:
            region = crop_objects(page, box, _TABLE_KINDS)
        if region is None:
            continue
        raw = reading_order((region.extract_text(**_text_kwargs()) or "").strip(), region)
        if block.is_label_table:
            plain = table_to_plaintext(block.table_data)
            block.text = plain if sorted("".join(plain.split())) == sorted("".join(raw.split())) else raw
            continue
        grid, is_ruled = _best_grid(region, raw)
        block.table_data = grid.data if grid else None
        block.table_spans = grid.spans if grid else None
        block.header_rows = grid.header_rows if grid else None
        # Unless a ruled grid holds every character, the page's own lines stay the text:
        # nothing is lost, and joining a wrapped cell cannot move words.
        plain = table_to_plaintext(block.table_data) if is_ruled else ""
        complete = sorted("".join(plain.split())) == sorted("".join(raw.split()))
        block.text = serialize_table(block.table_data) if complete else raw or None
