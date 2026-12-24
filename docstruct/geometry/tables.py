"""Find tables that have no ruled grid from word boxes, and build their cell grid.

The evidence is a run of rows that each hold a number away from the row's start, with
the numbers standing under each other. A row of prose has no wide gap, a reference or a
numbered paragraph has its number first, and a table of contents or a numbered equation
has a single column of plain rising integers. Weak evidence means no table: the text
then stays in the reading flow.

A table is a range of consecutive rows, so taking it out of the flow cannot lose or
reorder a word.
"""

from __future__ import annotations

import re
import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from docstruct import config
from docstruct.geometry.columns import group_rows

Word = Dict[str, Any]
Row = List[Word]
Span = Tuple[float, float]

_CURRENCY = r"(?:US|C|A)?[$\u20ac\u00a3\u00a5]"
_DASH = r"[-\u2010-\u2015\u2212]"
_NUMBER_RE = re.compile(
    rf"[(<>~*+\u00b1]*{_DASH}?{_CURRENCY}?{_DASH}?\(?{_CURRENCY}?\.?\d[\d,.]*"
    rf"(?:{_DASH}\d[\d,.]*)?[%)xMBK]*(?:\(?[a-z0-9]{{1,2}}\)|[*\u2020\u2021]+|bps?)?"
)
_BLANK_RE = re.compile(rf"\$?(?:{_DASH}{{1,3}}|\*+)%?|N/?A|n/?a|N/?M|n/?m|\(X\)|nil")
_CURRENCY_RE = re.compile(rf"\(?{_CURRENCY}\(?")
_SUFFIX_RE = re.compile(r"[%)]+|\)%|pts?|bps")
_LEADER_RE = re.compile(r"[.\u2026_ ]{3,}$|^[.\u00b7]$")
_FOOTNOTE_RE = re.compile(r"\([a-z0-9]\)")
_OPEN_ENDINGS = (",", "&", "/", "-", "\u2013", " and", " or", " of", " the", " to", " for", " in", " on")
_YEAR_RE = re.compile(r"(?:19|20)\d\d(?:E|\(\w\))?")


@dataclass
class _Cell:
    x0: float
    x1: float
    text: str

    @property
    def number(self) -> bool:
        return bool(_NUMBER_RE.fullmatch(self.text) or _BLANK_RE.fullmatch(self.text))


def is_number(text: str) -> bool:
    return bool(_NUMBER_RE.fullmatch(text)) and not _FOOTNOTE_RE.fullmatch(text)


def is_currency(text: str) -> bool:
    return _CURRENCY_RE.fullmatch(text) is not None


def _starts_number(text: str) -> bool:
    return any(p.fullmatch(text) for p in (_NUMBER_RE, _BLANK_RE, _CURRENCY_RE))


def _cells(row: Row, em: float, separators: List[Span] = ()) -> List[_Cell]:
    """Split a row at its wide gaps, and at narrower ones that sit on a separator.

    A currency sign belongs to the number after it, a "%" or ")" to the one before,
    whatever space the page leaves between them. Leader dots are dropped.
    """
    cells: List[_Cell] = []
    joins_next = False
    for w in row:
        text = _LEADER_RE.sub("", w["text"])
        if not text:
            continue
        if cells:
            prev = cells[-1]
            gap = w["x0"] - prev.x1
            suffix = _SUFFIX_RE.fullmatch(text) and gap <= config.TABLE_CELL_GAP * em
            wide = gap >= config.TABLE_CELL_GAP * em or (
                gap >= config.TABLE_NARROW_GAP * em
                and (
                    any(prev.x1 < hi and w["x0"] > lo for lo, hi in separators)
                    or (prev.number and _starts_number(text) and not _FOOTNOTE_RE.fullmatch(text))
                )
            )
            if joins_next or suffix or not wide:
                prev.x1 = w["x1"]
                glue = "" if joins_next or suffix else " "
                prev.text += glue + text
                joins_next = bool(_CURRENCY_RE.fullmatch(text))
                continue
        cells.append(_Cell(w["x0"], w["x1"], text))
        joins_next = bool(_CURRENCY_RE.fullmatch(text))
    return cells


def _is_value(cell: _Cell) -> bool:
    return cell.number or len(cell.text) <= config.TABLE_SHORT_CELL


def _has_number(cells: List[_Cell]) -> bool:
    return any(c.number for c in cells[1:])


def _is_data(cells: List[_Cell]) -> bool:
    """A row with a number after its first cell, or with several short codes there."""
    return _has_number(cells) or (
        len(cells) > 2 and all(_is_value(c) for c in cells[1:])
    )


def _is_counter(column: List[_Cell]) -> bool:
    """Rising plain integers (page or equation numbers), or evenly spaced axis ticks."""
    if any(not re.fullmatch(r"\(?-?\d*\.?\d+\.?\)?", c.text) for c in column):
        return False
    values = [float(re.sub(r"[()]", "", c.text).strip(".") or 0) for c in column]
    steps = [b - a for a, b in zip(values, values[1:])]
    if all(v.is_integer() for v in values) and min(steps) >= 0 and max(steps) > 0:
        return True
    ticks = steps[:-1]  # the last row of a chart is its other axis
    return len(ticks) > 2 and ticks[0] != 0 and max(ticks) - min(ticks) <= 1e-6 * abs(ticks[0])


def _separators(rows: List[List[_Cell]], em: float) -> List[Span]:
    """Empty vertical strips between columns; a few long labels may cross one."""
    spans = [(c.x0, c.x1) for cells in rows for c in cells]
    middles = sorted((x0 + x1) / 2 for x0, x1 in spans)
    allowed = len(rows) // config.TABLE_ROWS_PER_CROSSING
    events = sorted([(x0, 1) for x0, _ in spans] + [(x1, -1) for _, x1 in spans])
    strips: List[Span] = []
    depth = 0
    for (x, step), (nxt, _) in zip(events, events[1:]):
        depth += step
        if depth > allowed or nxt - x < config.TABLE_COLUMN_GAP * em:
            continue
        # Tolerated crossings leave slivers with no cell of their own: one strip.
        if strips and bisect_left(middles, strips[-1][1]) == bisect_right(middles, x):
            strips[-1] = max(strips[-1], (x, nxt), key=lambda s: s[1] - s[0])
        else:
            strips.append((x, nxt))
    return [(lo, hi) for lo, hi in strips if middles[0] < lo and hi < middles[-1]]


def _column(cell: _Cell, separators: List[Span]) -> int:
    middle = (cell.x0 + cell.x1) / 2
    return sum((lo + hi) / 2 < middle for lo, hi in separators)


def _covers(cell: _Cell, separators: List[Span], em: float) -> Tuple[int, int]:
    """First and last column the cell reaches into, by more than a slight overhang."""
    column = _column(cell, separators)
    edges = [(float("-inf"), cell.x0), *separators, (cell.x1, float("inf"))]
    reached = [
        i
        for i, ((_, left), (right, _)) in enumerate(zip(edges, edges[1:]))
        if min(cell.x1, right) - max(cell.x0, left) > min(em, (right - left) / 2)
    ]
    return min([column, *reached]), max([column, *reached])


def _is_table(rows: List[List[_Cell]], em: float) -> bool:
    separators = _separators(rows, em)
    columns: List[List[_Cell]] = [[] for _ in range(len(separators) + 1)]
    for cells in rows:
        for cell in cells:
            columns[_column(cell, separators)].append(cell)
    filled = [c for c in columns[1:] if len(c) >= config.TABLE_COLUMN_FILL * len(rows)]
    numeric = [
        c
        for c in filled
        if sum(cell.number for cell in c) >= config.TABLE_NUMERIC_SHARE * len(c)
        and not (len(c) > 1 and _is_counter(c))
    ]
    codes = [c for c in filled if all(_is_value(cell) for cell in c)]
    if len(rows) < config.TABLE_MIN_DATA_ROWS:
        return len(rows) == 2 and len(numeric) > 1 and all(len(c) == 2 for c in numeric)
    if numeric:
        return True
    labels = sum(len(re.findall(r"[^\W\d_]", cell.text)) > 2 for cell in columns[0])
    return (
        len(codes) > 1
        and labels > len(rows) / 2
        and not any(_is_counter(c) for c in codes)
    )


def _is_section(cells: List[_Cell], above: List[_Cell], below: List[_Cell]) -> bool:
    """A heading between two rows, unlike a line of prose or the title of a new table."""
    if len(cells) != 1:
        return False
    x0, x1 = below[0].x0, below[-1].x1
    return cells[0].x1 - cells[0].x0 < (x1 - x0) / 2 and (
        x0 < cells[0].x0 and cells[0].x1 < x1 or len(above) == len(below) > 2
    )


def _runs(rows: List[Row], cells: List[List[_Cell]], em: float) -> List[List[int]]:
    """Groups of data rows with nothing between them that would end a table."""
    runs: List[List[int]] = []
    left = 0.0  # where the numbers of the last run start
    for i, row in enumerate(cells):
        if not _is_data(row):
            continue
        start = min(c.x0 for c in row[1:] if _is_value(c))
        if runs:
            last = runs[-1][-1]
            between = range(last + 1, i)
            tops = [rows[j][0]["top"] for j in range(last, i + 1)]
            if (
                len(between) <= config.TABLE_MAX_LABEL_ROWS
                and max(b - a for a, b in zip(tops, tops[1:])) <= config.TABLE_ROW_GAP * em
                and all(
                    c.x1 <= left or _is_value(c) or _is_section(cells[j], cells[last], row)
                    for j in between
                    for c in cells[j]
                )
                and any(_is_value(c) and c.x1 > left for c in row[1:])
            ):
                runs[-1].append(i)
                left = min(left, start)
                continue
        runs.append([i])
        left = start
    return runs


def _header_start(
    rows: List[Row], cells: List[List[_Cell]], first: int, floor: int, left: float, em: float
) -> int:
    """Index of the first header row above ``first``, not before ``floor``."""
    start = first
    i = first - 1
    while i >= floor and first - i <= config.TABLE_MAX_HEADER_ROWS:
        if rows[i + 1][0]["top"] - rows[i][0]["top"] > config.TABLE_ROW_GAP * em:
            break
        row = cells[i]
        if any(c.x0 >= left - em for c in row):
            if not all(c.x1 <= left or c.x0 >= left - em for c in row):
                break
            start = i
        elif not row or (
            row[-1].x1 > left
            and not (i > floor and _is_section(row, cells[i - 1], cells[first]))
        ):
            break
        i -= 1
    return start


def find_text_tables(rows: List[Row], em: float) -> List[Tuple[int, int]]:
    """Inclusive row ranges of the tables among one region's rows, top to bottom."""
    if em <= 0:  # mostly zero-size hidden text: every gap would start a cell
        return []
    cells = [_cells(row, em) for row in rows]
    found: List[Tuple[int, int]] = []
    floor = 0
    for run in _runs(rows, cells, em):
        body = [cells[i] for i in run]
        if not _is_table(body, em):
            continue
        left = min(c.x0 for row in body for c in row[1:] if _is_value(c))
        start = _header_start(rows, cells, run[0], floor, left, em)
        found.append((start, run[-1]))
        floor = run[-1] + 1
    return found


def _strips(rows: List[Row], width: float) -> List[Span]:
    """Vertical strips at least ``width`` wide that no word of ``rows`` enters."""
    strips: List[Span] = []
    reach = None
    for x0, x1 in sorted((w["x0"], w["x1"]) for row in rows for w in row):
        if reach is not None and x0 - reach >= width:
            strips.append((reach, x0))
        reach = x1 if reach is None else max(reach, x1)
    return strips


def find_banded_tables(
    rows: List[Row], rules: List[Tuple[float, float, float]], em: float
) -> List[Tuple[int, int]]:
    """Inclusive row ranges between horizontal rules that frame columns of any content.

    The usual printed table has a rule above and below its header and one at its end.
    Prose between two rules has no blank strip from top to bottom, and columns of prose
    have no rule under their first line.
    """
    if em <= 0 or not rows:
        return []
    left = min(row[0]["x0"] for row in rows)
    right = max(w["x1"] for row in rows for w in row)
    play = config.TABLE_BAND_PLAY
    groups: List[List[Tuple[float, float, float]]] = []
    for rule in sorted(set(rules), key=lambda r: r[2]):
        if rule[1] - rule[0] < 10 * em or rule[1] < left or rule[0] > right:
            continue
        for group in groups:
            if abs(group[0][0] - rule[0]) <= play and abs(group[0][1] - rule[1]) <= play:
                if rule[2] - group[-1][2] > 2:  # a double rule is one rule
                    group.append(rule)
                break
        else:
            groups.append([rule])
    middle = [(row[0]["top"] + row[0]["bottom"]) / 2 for row in rows]
    found: List[Tuple[int, int]] = []
    for group in groups:
        start = 0
        while start + 2 < len(group):
            # Header between the first two rules, then as far down as the columns hold.
            best = None
            for end in range(start + 2, len(group)):
                inside = [i for i, y in enumerate(middle) if group[start][2] < y < group[end][2]]
                if not inside or not _is_band(rows, inside, middle, group[start: end + 1], em):
                    break
                best = (inside[0], inside[-1], end)
            if best:
                found.append(best[:2])
                start = best[2]
            else:
                start += 1
    return found


def _is_band(rows, inside, middle, rules, em) -> bool:
    x0, x1 = rules[0][0] - em, rules[0][1] + em
    if any(w["x0"] < x0 or w["x1"] > x1 for i in inside for w in rows[i]):
        return False
    header = [i for i in inside if middle[i] < rules[1][2]]
    if not 0 < len(header) <= config.TABLE_MAX_HEADER_ROWS or len(inside) - len(header) < 1:
        return False
    return bool(_strips([rows[i] for i in inside], config.TABLE_BAND_GAP * em))


def _band_grid(rows: List[Row], em: float) -> List[List[str]] | None:
    """Grid of a table without numbers: its columns are the blank strips, and a line with
    nothing in the first column goes on with the row above."""
    strips = _strips(rows, config.TABLE_BAND_GAP * em)
    if not strips:
        return None
    grid: List[List[str]] = []
    for row in rows:
        cells = [""] * (len(strips) + 1)
        for w in row:
            column = sum(hi <= w["x0"] + 0.01 for _, hi in strips)
            cells[column] = f"{cells[column]} {w['text']}".strip()
        if cells[0] or not grid:
            grid.append(cells)
        else:
            grid[-1] = [f"{a}\n{b}".strip() for a, b in zip(grid[-1], cells)]
    return grid


def text_grid(words: List[Word]) -> List[List[str]] | None:
    """Cell grid of the words of one table: header rows, then one row per line.

    A label broken over several lines is one cell. A header that spans several columns
    stands in the first of them.
    """
    if not words:
        return None
    em = statistics.median(w["bottom"] - w["top"] for w in words)
    if em <= 0:
        return None
    rows = group_rows(words)
    split = [_cells(row, em) for row in rows]
    multi = [i for i, cells in enumerate(split) if len(cells) > 1]
    data = [i for i in multi if _has_number(split[i])]
    body = [
        i for i in data if not all(_YEAR_RE.fullmatch(c.text) for c in split[i] if c.number)
    ]
    body = next((rows for rows in (body, data, multi) if len(rows) > 1), multi)
    if len(body) < 2 or 2 * len(data) < len(multi):
        return _band_grid(rows, em)
    separators = _separators([split[i] for i in sorted({*body, *data})], em)
    if not separators:
        return _band_grid(rows, em)
    lines = [
        _Line([(c, *_covers(c, separators, em)) for c in _cells(row, em, separators)], row)
        for row in rows
    ]
    header = body[0]
    while header and lines[header - 1].label_only:
        header -= 1  # a section heading that opens the body
    merged = _merge_header(lines[:header], em) + _merge_wrapped(lines[header:], em)
    grid: List[List[str]] = []
    for line in merged:
        out = [""] * (len(separators) + 1)
        for cell, column, _ in line.cells:
            out[column] = f"{out[column]} {cell.text}".strip()
        grid.append(out)
    return grid


@dataclass
class _Line:
    cells: List[Tuple[_Cell, int, int]]  # cell, first column, last column
    row: Row

    @property
    def label_only(self) -> bool:
        return len(self.cells) == 1 and self.cells[0][1] == 0

    @property
    def label(self) -> _Cell | None:
        return self.cells[0][0] if self.cells and self.cells[0][1] == 0 else None

    @property
    def spans(self) -> List[Tuple[int, int]]:
        return [(a, b) for _, a, b in self.cells if a != b]


def _pitch(upper: _Line, lower: _Line) -> float:
    return lower.row[0]["top"] - upper.row[0]["top"]


def _join(upper: _Line, lower: _Line) -> _Line:
    return _Line(upper.cells + lower.cells, lower.row)


def _stacked(upper: _Line, lower: _Line, em: float) -> bool:
    """Whether each lower cell stands under one it can carry on, not under a year."""
    above = {column: cell for cell, column, _ in upper.cells}
    pairs = [(above[column], cell) for cell, column, _ in lower.cells if column in above]
    return bool(pairs) and all(
        not _YEAR_RE.fullmatch(a.text)
        and min(abs(a.x0 - b.x0), abs(a.x1 - b.x1), abs(a.x0 + a.x1 - b.x0 - b.x1) / 2) <= em
        for a, b in pairs
    )


def _merge_header(lines: List[_Line], em: float) -> List[_Line]:
    """Join stacked header lines, keeping apart the levels of a spanning header."""
    merged: List[_Line] = []
    for line in lines:
        if (
            merged
            and merged[-1].spans == line.spans
            and _stacked(merged[-1], line, em)
            and _pitch(merged[-1], line) <= config.TABLE_WRAP_PITCH * em
        ):
            merged[-1] = _join(merged[-1], line)
        else:
            merged.append(line)
    return merged


def _merge_wrapped(lines: List[_Line], em: float) -> List[_Line]:
    """Join the lines of a wrapped cell with the row they belong to."""
    def continues(upper: _Line, lower: _Line) -> bool:
        """Whether the label of ``lower`` carries on the one of ``upper``."""
        a, b = upper.label, lower.label
        if not a or not b or _pitch(upper, lower) > config.TABLE_WRAP_PITCH * em:
            return False
        return not a.text.endswith(":") and (
            b.text[0].islower() or a.text.endswith(_OPEN_ENDINGS)
        )

    merged: List[_Line] = []
    open_label = False  # the last merged line is a label still waiting for its values
    for i, line in enumerate(lines):
        above = lines[i - 1] if i else None
        if above and open_label and continues(above, line):
            merged[-1] = _join(merged[-1], line)
            open_label = line.label_only
        elif (
            above
            and line.label_only
            and continues(above, line)
            and (line.label.text[0].islower() or i + 1 == len(lines) or not continues(line, lines[i + 1]))
        ):
            merged[-1] = _join(merged[-1], line)
        elif (
            above
            and line.cells
            and not line.label
            and not any(c.number for c, _, _ in line.cells)
            and _pitch(above, line) <= config.TABLE_WRAP_PITCH * em
        ):
            merged[-1] = _join(merged[-1], line)
        else:
            merged.append(line)
            open_label = line.label_only
    return merged
