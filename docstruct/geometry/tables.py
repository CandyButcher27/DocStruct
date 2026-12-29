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
_LEADER_RE = re.compile(r"[.\u2026_ ]{3,}$|^[.\u00b7]+$")
_FOOTNOTE_RE = re.compile(r"\([a-z0-9]\)")
_OPEN_ENDINGS = (",", "&", "/", "-", "\u2013", " and", " or", " of", " the", " to", " for", " in", " on")
_LIST_MARK_RE = re.compile(r"[^\w\s]|[(\[]?\w{1,3}[.)\]]+")
_QUANTITY_RE = re.compile(r"(?:[^\W\d_]+ )?\d+(?:[.,]\d+)? [^\W\d_]+\.?")
YEAR_RE = re.compile(r"(?:19|20)\d\d(?:E|\(\w\))?")
_ESTIMATE_RE = re.compile(
    rf"{_DASH}?[\d,.·]+%? *(?:± *[\d,.]+|[(\[] *[{_DASH[1:-1]}\d.,% ]+[)\]])[*†‡]*(?: *\(\w ?=? ?\d+\))?"
)


@dataclass
class _Cell:
    x0: float
    x1: float
    text: str

    @property
    def number(self) -> bool:
        return bool(_NUMBER_RE.fullmatch(self.text) or _BLANK_RE.fullmatch(self.text)
                    or _ESTIMATE_RE.fullmatch(self.text))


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
                    or (
                        prev.number
                        and _starts_number(text)
                        and not _FOOTNOTE_RE.fullmatch(text)
                        and not _ESTIMATE_RE.fullmatch(f"{prev.text} {text}")
                    )
                )
            )
            # OCR reads a dollar sign that stands apart from its number as an "S".
            if len(cells) > 1 and prev.text in ("S", "s") and is_number(text):
                wide = wide and gap > config.TABLE_CURRENCY_GAP * em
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
    rows: List[Row], cells: List[List[_Cell]], first: int, floor: int, body: List[List[_Cell]], em: float
) -> int:
    """Index of the first header row above the data run, not before ``floor``."""
    left = min(c.x0 for row in body for c in row[1:] if _is_value(c))
    labels = max(row[0].x1 for row in body)
    edge = statistics.median(row[0].x0 for row in body)
    right = max(row[-1].x1 for row in body)
    start = first
    i = first - 1
    while i >= floor and first - i <= config.TABLE_MAX_HEADER_ROWS:
        if rows[i + 1][0]["top"] - rows[i][0]["top"] > config.TABLE_ROW_GAP * em:
            break
        row = cells[i]
        if len(row) == 1 and not row[0].number and abs(_centre(row[0]) - (edge + right) / 2) <= em:
            break
        if row:
            right = max(right, row[-1].x1)
        if any(c.x0 >= left - em for c in row):
            if len(row) == 1 and not row[0].number and abs(row[0].x0 - edge) <= rows[i][0]["bottom"] - rows[i][0]["top"]:
                break
            if not all(
                c.x1 <= left or c.x0 >= left - em or len(row) > 1 and c.x0 >= labels for c in row
            ):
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
        start = _header_start(rows, cells, run[0], floor, body, em)
        found.append((start, run[-1]))
        floor = run[-1] + 1
    return sorted(found + _word_tables(rows, em, found))


def _is_word_table(rows: List[Row], strips: List[Span], em: float) -> bool:
    """Columns that keep their edge, one of them of short words or, under a
    header, of codes. Columns of prose are long, and a list has a mark before each entry."""
    columns: List[Dict[int, _Cell]] = [{} for _ in range(len(strips) + 1)]
    for i, row in enumerate(rows):
        for w in row:
            column = columns[sum(hi <= w["x0"] + 0.01 for _, hi in strips)]
            if i in column:
                column[i] = _Cell(column[i].x0, w["x1"], f"{column[i].text} {w['text']}")
            else:
                column[i] = _Cell(w["x0"], w["x1"], w["text"])
    entries = [i for i in columns[0] if len(columns) == 2 or i in columns[1] or i in columns[2]]
    full = [i for i in entries if all(i in c for c in columns[1:])]
    if len(full) < config.TABLE_WORD_ROWS or 2 * len(full) < len(columns[0]):
        return False
    centred = False
    for column in columns[1:]:
        edge = statistics.median(c.x0 for c in column.values())
        need = config.TABLE_WORD_ALIGNED * len(column)
        if sum(abs(c.x0 - edge) <= em / 2 for c in column.values()) >= need:
            continue
        middle = statistics.median(_centre(c) for c in column.values())
        if len(columns) < config.GUTTER_TABLE_MIN_COLUMNS or sum(
            abs(_centre(c) - middle) <= config.TABLE_CENTRE_PLAY * em for c in column.values()
        ) < need:
            return False
        centred = True

    def share(column, test):
        passed = sum(bool(test(column[i].text)) for i in full[1:])
        return passed >= config.TABLE_WORD_ALIGNED * (len(full) - 1)

    if 2 * sum(bool(_LIST_MARK_RE.fullmatch(columns[0][i].text)) for i in full) >= len(full):
        return False
    wide = min(hi - lo for lo, hi in strips) >= config.TABLE_BAND_GAP * em
    if wide and len(columns) == 2:
        values = {columns[1][i].text for i in full}
        if (
            len(values) > 1
            and all(len(t) <= config.TABLE_SHORT_CELL and _QUANTITY_RE.fullmatch(t) for t in values)
            and len({t.split()[-1] for t in values}) == 1
        ):
            return True
    if wide and any(
        share(c, lambda t: len(t) <= config.TABLE_SHORT_CELL and re.fullmatch(r"\D*[^\W\d_]{3}\D*", t))
        for c in (columns if centred else columns[1:])
    ):
        return True
    if not share(columns[0], lambda t: len(t) <= config.TABLE_SHORT_CELL and re.search(r"\d", t)):
        return False
    prefixes = [m[1] for i in full if (m := re.fullmatch(r"([A-Z]+) ?\d+", columns[0][i].text))]
    if wide and len(prefixes) >= config.TABLE_WORD_ALIGNED * len(full) and len(set(prefixes)) > 1:
        return True
    header = [column.get(0) for column in columns]
    if all(c and not re.search(r"\d", c.text) for c in header):
        return True
    # Without a header: numbers that leave some out, unlike those of a list or of sections.
    chapters = [int(m[1]) for i in full if (m := re.fullmatch(r"(\d{1,6})(?:\.\d+)*", columns[0][i].text))]
    steps = [b - a for a, b in zip(chapters, chapters[1:])]
    return len(chapters) == len(full) and min(steps) >= 0 and max(steps) > 1 and len(set(chapters)) > 2


def _without(strips: List[Span], row: Row, width: float) -> List[Span]:
    """What the words of one more row leave of the blank strips."""
    for w in row:
        strips = [
            (lo, hi)
            for x0, x1 in strips
            for lo, hi in ([(x0, min(x1, w["x0"])), (max(x0, w["x1"]), x1)]
                           if w["x0"] < x1 and w["x1"] > x0 else [(x0, x1)])
            if hi - lo >= width
        ]
    return strips


def _word_tables(rows: List[Row], em: float, found: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Ranges of rows, outside of ``found``, with blank strips between columns of words."""
    tables: List[Tuple[int, int]] = []
    width = config.TABLE_WORD_GAP * em
    taken = {i for a, b in found for i in range(a, b + 1)}
    start = 0
    failed = [0, 0]  # the row that ended columns which made no table, and starts tried in them
    while start < len(rows):
        end = start
        strips = [] if start in taken else _strips(rows[start:start + 1], width)
        while strips:
            left: List[Span] = []
            if (
                end + 1 < len(rows)
                and end + 1 not in taken
                and rows[end + 1][0]["top"] - rows[end][0]["top"] <= config.TABLE_ROW_GAP * em
            ):
                left = _without(strips, rows[end + 1], width)
            if len(left) < len(strips):  # one column fewer from here on, or the end
                last = end
                while last > start and not any(w["x0"] >= strips[0][1] - 0.01 for w in rows[last]):
                    last -= 1
                if _is_word_table(rows[start:last + 1], strips, em):
                    tables.append((start, last))
                    end = last
                    break
            strips, end = left, end + 1
        else:
            failed = [end, failed[1] + 1 if end == failed[0] else 1]
            end = start if failed[1] <= config.TABLE_MAX_HEADER_ROWS else max(start, end - 1)
        start = end + 1
    return tables


def _strips(rows: List[Row], width: float) -> List[Span]:
    """Vertical strips at least ``width`` wide that no word of ``rows`` enters."""
    strips: List[Span] = []
    reach = None
    for x0, x1 in sorted((w["x0"], w["x1"]) for row in rows for w in row):
        if reach is not None and x0 - reach >= width:
            strips.append((reach, x0))
        reach = x1 if reach is None else max(reach, x1)
    return strips


def is_table_title(row: Row) -> bool:
    text = " ".join(w["text"] for w in row)
    return bool(re.match(r"(?i)(?:table|tab\.)\s*\d+[a-z]?\b(?!\s*(?:shows|lists|displays))", text))


def find_banded_tables(
    rows: List[Row], rules: List[Tuple[float, float, float]], em: float, boxed_rows=(), *, captioned=False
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
    # Adjacent cells often draw their own piece of the same border.
    original = set(rules)
    gap = config.TABLE_RULE_GAP if captioned else 0
    joined = []
    for x0, x1, y in sorted(rules, key=lambda r: (r[2], r[0])):
        if joined and joined[-1][2] == y and x0 <= joined[-1][1] + gap:
            a, b, _ = joined[-1]
            joined[-1] = (a, max(b, x1), y)
        else:
            joined.append((x0, x1, y))
    for rule in joined:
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
    for boxes in boxed_rows:
        _, top, _, bottom = boxes[0]
        inside = [i for i, y in enumerate(middle) if top <= y <= bottom]
        if len(inside) != 1 or inside[0] == 0:
            continue
        i = inside[0]
        if top - rows[i - 1][0]["bottom"] > config.TABLE_BOX_HEADER_GAP * em:
            continue
        header, body = _cells(rows[i - 1], em), _cells(rows[i], em)
        if len(header) != len(body) or len(header) != len(boxes):
            continue
        if any(re.search(r"\d", c.text) for c in header) or not any(re.search(r"\d", c.text) for c in body):
            continue
        if all(
            x0 <= min(h.x0, b.x0) and max(h.x1, b.x1) <= x1
            for (x0, _, x1, _), h, b in zip(boxes, header, body)
        ):
            found.append((i - 1, i))
    for group in groups:
        start = 0
        while start + 2 < len(group):
            # Header between the first two rules, then as far down as the columns hold.
            best = None
            for end in range(start + 2, len(group)):
                inside = [i for i, y in enumerate(middle) if group[start][2] < y < group[end][2]]
                if not inside or not _is_band(rows, inside, middle, group[start: end + 1], em, original, captioned):
                    break
                if best is not None and group[end - 1] not in original:
                    # A caption below a segmented border may leave the same gutter open.
                    tail = [rows[i] for i in inside if middle[i] > group[end - 1][2]]
                    if not _strips(tail, config.TABLE_BAND_GAP * em):
                        best = (best[0], best[1], end)
                        break
                best = (inside[0], inside[-1], end)
            if best:
                found.append(best[:2])
                start = best[2]
            else:
                start += 1
    return found


def _is_band(rows, inside, middle, rules, em, original, captioned) -> bool:
    x0, x1 = rules[0][0] - em, rules[0][1] + em
    if any(w["x0"] < x0 or w["x1"] > x1 for i in inside for w in rows[i]):
        return False
    header = [i for i in inside if middle[i] < rules[1][2]]
    if not 0 < len(header) <= config.TABLE_MAX_HEADER_ROWS or len(inside) - len(header) < 1:
        return False
    first, last = inside[0], inside[-1]
    if captioned and not (
        any(
            is_table_title(row) and middle[first] - row[0]["bottom"] <= config.CAPTION_MAX_DISTANCE
            for row in rows[max(0, first - config.TABLE_MAX_HEADER_ROWS):first]
        )
        or last + 1 < len(rows) and is_table_title(rows[last + 1])
        and rows[last + 1][0]["top"] - middle[last] <= config.CAPTION_MAX_DISTANCE
    ):
        return False
    if any(is_table_title(rows[i]) for i in inside):
        return False
    if any(rule not in original for rule in rules):
        if len({w["text"] for i in inside for w in rows[i]}) == 1:
            return False
        # Adjacent plots can put every vertical tick beside the horizontal ones.
        body = [i for i in inside if middle[i] >= rules[1][2]]
        if any(
            max(rows[i][-1]["x1"] for i in a) <= min(rows[i][0]["x0"] for i in b)
            for a, b in ((header, body), (body, header))
        ):
            return False
    band = [rows[i] for i in inside]
    if _strips(band, config.TABLE_BAND_GAP * em):
        return True
    if not captioned:
        return False
    return bool(_strips(band, config.TABLE_COLUMN_GAP * em) and _strips(
        [rows[i] for i in header], config.TABLE_BAND_GAP * em
    ))


def _grouped_values(rows: List[Row], split: float, em: float) -> TableGrid | None:
    labels = []
    groups = []
    grid = []
    for i, row in enumerate(rows):
        left = [w for w in row if w["x0"] < split]
        right = [w for w in row if w["x0"] >= split]
        if i == 0:
            if not left or not right:
                return None
            grid.append([" ".join(w["text"] for w in side) for side in (left, right)])
            continue
        if left:
            labels.append((left[0]["top"], " ".join(w["text"] for w in left)))
        if right:
            y = right[0]["top"]
            if not groups or y - groups[-1][-1][0] > config.TABLE_WRAP_PITCH * em:
                groups.append([])
            groups[-1].append((y, " ".join(w["text"] for w in right)))

    if len(groups) < config.TABLE_MIN_ROWS or len(groups) != len(labels):
        return None
    spans = []
    for (y, label), group in zip(labels, groups):
        middle = (group[0][0] + group[-1][0]) / 2
        if len(group) < config.TABLE_MIN_ROWS or abs(y - middle) > config.TABLE_CENTRE_PLAY * em:
            return None
        spans.append(dict(row=len(grid), column=0, rows=len(group), columns=1))
        grid.extend([label if i == 0 else "", value] for i, (_, value) in enumerate(group))
    return TableGrid(grid, spans, 1)


def _band_grid(rows: List[Row], em: float) -> TableGrid | None:
    """Grid of a table without numbers: its columns are the blank strips, and a line with
    nothing in the first column goes on with the row above."""
    strips = _strips(rows, config.TABLE_WORD_GAP * em)
    if not strips or not _is_word_table(rows, strips, em):
        strips = _strips(rows, config.TABLE_BAND_GAP * em)
    if not strips:
        return None
    if len(strips) == 1 and (grouped := _grouped_values(rows, strips[0][1], em)):
        return grouped
    grid: List[List[str]] = []
    above = 0.0
    for row in rows:
        cells = [""] * (len(strips) + 1)
        for w in row:
            column = sum(hi <= w["x0"] + 0.01 for _, hi in strips)
            cells[column] = f"{cells[column]} {w['text']}".strip()
        pitch = row[0]["top"] - above
        above = row[0]["top"]
        wrapped = not any(cells[1:]) and cells[0][:1].islower()
        if not grid or pitch > config.TABLE_WRAP_PITCH * em or cells[0] and not wrapped:
            grid.append(cells)
        else:
            grid[-1] = [f"{a}\n{b}".strip() for a, b in zip(grid[-1], cells)]
    return TableGrid(grid, [])


@dataclass
class TableGrid:
    data: list[list[str]]
    spans: list[dict]
    header_rows: int | None = None


def text_grid(words: List[Word]) -> List[List[str]] | None:
    table = text_table(words)
    return table.data if table else None


def text_table(words: List[Word]) -> TableGrid | None:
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
        i for i in data if not all(YEAR_RE.fullmatch(c.text) for c in split[i] if c.number)
    ]
    body = next((rows for rows in (body, data, multi) if len(rows) > 1), multi)
    if len(body) < 2 or 2 * len(data) < len(multi):
        return _band_grid(rows, em)
    # A year over several columns stands between them; one year for each column helps.
    widest = max(len(split[i]) for i in body)
    separators = _separators(
        [split[i] for i in sorted({*body, *data}) if i in body or len(split[i]) >= widest - 1], em
    )
    if not separators:
        return _band_grid(rows, em)
    lines = [
        _Line([(c, *_covers(c, separators, em)) for c in _cells(row, em, separators)], row)
        for row in rows
    ]
    header = body[0]
    while header and lines[header - 1].label_only:
        header -= 1  # a section heading that opens the body
    while header + 1 < len(lines) and not any(
        line.label or any(c.number for c, _, _ in line.cells[1:]) and line is not lines[header]
        for line in lines[header:header + 2]
    ):
        header += 2  # a line of units under a line of misread years
    head = _head_rows(lines[:header], lines[header:], separators, em)
    merged = head + _merge_wrapped(lines[header:], em)
    grid: List[List[str]] = []
    spans = []
    for r, line in enumerate(merged):
        if r >= len(head) and (len(line.cells) > 1 or line.cells and line.cells[0][0].number):
            line = _Line([(c, a, a) for c, a, _ in line.cells], line.row)
        out = [""] * (len(separators) + 1)
        ends = {}
        for cell, column, end in line.cells:
            out[column] = f"{out[column]} {cell.text}".strip()
            ends[column] = max(ends.get(column, column), end)
        for column, end in sorted(ends.items()):
            if column < end and not any(out[column + 1:end + 1]):
                spans.append(dict(row=r, column=column, rows=1, columns=end - column + 1))
        grid.append(out)
    return TableGrid(grid, spans, len(head))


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


def _aligned(a: _Cell, b: _Cell, em: float) -> bool:
    return min(abs(a.x0 - b.x0), abs(a.x1 - b.x1), abs(a.x0 + a.x1 - b.x0 - b.x1) / 2) <= em


def _centre(cell: _Cell) -> float:
    return (cell.x0 + cell.x1) / 2


def _head_cells(line: _Line, under: Dict[int, _Cell], em: float) -> List[_Cell]:
    """Cells of a header line, whose words may stand over a separator without being two."""
    cells: List[_Cell] = []
    fits = False
    for cell, column, _ in line.cells:
        on_edge = column in under and abs(cell.x0 - under[column].x0) <= config.TABLE_EDGE_PLAY * em
        prev = cells[-1] if cells else None
        if (
            prev
            and cell.x0 - prev.x1 < config.TABLE_HEAD_GAP * em
            and not (fits and on_edge)
            and not (prev.number and cell.number)
        ):
            cells[-1] = _Cell(prev.x0, cell.x1, f"{prev.text} {cell.text}")
        else:
            cells.append(cell)
            fits = on_edge
    return cells


def _ranges(values: List[_Cell], near: List[Tuple[_Cell, int, int]], boxes: Dict[int, _Cell],
            separators: List[Span], em: float, loose: bool, tight: bool):
    """Columns each cell of a header line stands over, and whether it heads several cells.

    A cell stands over several of the line below (``near``) when it reaches over them or
    is centred on them. Of all the ways to share the columns out, the one that has the
    most spanning headers, then the fewest columns without one, wins.
    """
    count = len(separators) + 1
    owns = [_column(c, separators) for c in values]
    # Headers over the left edge of the first of their columns.
    starts = {a: c for c, a, _ in near}
    complete = sum(b - a + 1 for _, a, b in near) == count - 1
    if complete and len(near) > len(values) > 0 and owns[0] == 1:
        ends = [o - 1 for o in owns[1:]] + [count - 1]
        sizes = {b - a for a, b in zip(owns, ends)}
        even = len(sizes) == 1 if len(values) > 1 else values[0].x1 > near[1][0].x0
        if (loose or even) and all(
            o in starts and abs(c.x0 - starts[o].x0) <= em / 2 for c, o in zip(values, owns)
        ):
            return [(a, b, a < b) for a, b in zip(owns, ends)]
    options = []
    for cell, own in zip(values, owns):
        alone = [(own, own, False)]
        for c, a, b in near:
            if a < b and a <= own <= b and sum(a <= o <= b for o in owns) == 1 and _aligned(cell, c, em):
                alone = [(a, b, False)]
        found = []
        for i, (left, a, _) in enumerate(near):
            for right, _, b in near[i + 1:]:
                if not a <= own <= b:
                    continue
                reaches = all(
                    min(cell.x1, c.x1) - max(cell.x0, c.x0) >= (em / 2 if loose else (c.x1 - c.x0) / 2)
                    for c in (left, right)
                )
                off = min(
                    abs((x.x0 + y.x1) / 2 - _centre(cell))
                    for x, y in ((left, right), (boxes.get(a, left), boxes.get(b, right)))
                )
                if reaches or off <= config.TABLE_SPAN_PLAY * em:
                    found.append((a, b, True))
        options.append(alone + found)

    best = {0: (0, 0, [])}  # by last column: spanning headers, columns with a header, ranges
    for ranges in options:
        step = {}
        for end, (spanning, filled, taken) in best.items():
            for a, b, several in ranges:
                score = spanning + several, filled + b - a + 1
                if a > end and score > step.get(b, (-1, -1))[:2]:
                    step[b] = (*score, taken + [(a, b, several)])
        best = step
    if not best:
        return [(o, o, False) for o in owns]
    _, filled, taken = max(best.values(), key=lambda v: v[:2])
    full = filled == count - 1 and all(several for *_, several in taken) and not tight
    for i, (cell, own) in enumerate(zip(values, owns)):
        a, b, several = taken[i]
        # A word over the middle one of three headers may be its first line.
        if several and own in starts and not loose and not full and (
            abs(_centre(cell) - _centre(starts[own])) <= em / 2
        ):
            taken[i] = options[i][0]
    return taken


def _head_rows(lines: List[_Line], body: List[_Line], separators, em: float):
    """Rows of the header, from its lines: one for each level of a spanning header."""
    boxes: Dict[int, _Cell] = {}
    for line in body:
        for c, a, b in line.cells:
            if a == b:
                box = boxes.setdefault(a, _Cell(c.x0, c.x1, ""))
                box.x0, box.x1 = min(box.x0, c.x0), max(box.x1, c.x1)
    rows: List[_Line] = []
    near = sorted(((c, a, a) for a, c in boxes.items() if a), key=lambda n: n[1])
    pitch = 0.0  # to the line below the one below, when both are lines of the same cells
    above = body[0]
    for line in reversed(lines):
        cells = _head_cells(line, {**boxes, **{a: c for c, a, b in near if a == b}}, em)
        labels = [c for c in cells if _column(c, separators) == 0]
        values = [c for c in cells if _column(c, separators) > 0]
        step = _pitch(line, above)
        loose = bool(rows) and step > max(config.TABLE_WRAP_PITCH * em, config.TABLE_HEAD_SPACE * pitch)
        tight = 0 < step <= config.TABLE_HEAD_SPACE * pitch
        taken = _ranges(values, near, boxes, separators, em, loose, tight)
        placed = [(c, a, b) for c, (a, b, _) in zip(values, taken)]
        line = _Line([(c, 0, 0) for c in labels] + placed, line.row)
        below = rows[0] if rows else None
        close = step <= config.TABLE_WRAP_PITCH * em
        joined = False
        if (
            below
            and close
            and not any(several for *_, several in taken)
            and _stacked(line, below, em)
            and not any(a <= y and x <= b and (a, b) != (x, y) for _, a, b in near for _, x, y in placed)
        ):
            rows[0] = _Line(line.cells + below.cells, line.row)
            joined = True
        else:
            rows.insert(0, line)
        pitch = step if joined else 0.0
        if joined:
            kept = [n for n in near if not any(a <= n[2] and n[1] <= b for _, a, b in placed)]
            near = sorted(kept + placed, key=lambda n: n[1])
        elif placed:
            near = placed
        above = line
    for i in reversed(range(1, len(rows))):
        upper, lower = rows[i - 1], rows[i]
        if (
            lower.label_only
            and upper.label
            and (lower.label.text[0].islower() or lower.label.text[0] == "(")
            and _pitch(upper, lower) <= config.TABLE_WRAP_PITCH * em
        ):
            rows[i - 1:i + 1] = [_join(upper, lower)]
    return rows


def _pitch(upper: _Line, lower: _Line) -> float:
    return lower.row[0]["top"] - upper.row[0]["top"]


def _join(upper: _Line, lower: _Line) -> _Line:
    return _Line(upper.cells + lower.cells, lower.row)


def _stacked(upper: _Line, lower: _Line, em: float) -> bool:
    """Whether each lower cell stands under one it can carry on, not under a year."""
    above = {column: cell for cell, column, _ in upper.cells}
    pairs = [(above[column], cell) for cell, column, _ in lower.cells if column in above]
    return bool(pairs) and all(
        not YEAR_RE.fullmatch(a.text)
        and _aligned(a, b, em)
        for a, b in pairs
    )


def _merge_wrapped(lines: List[_Line], em: float) -> List[_Line]:
    """Join the lines of a wrapped cell with the row they belong to."""
    def continues(upper: _Line, lower: _Line) -> bool:
        """Whether the label of ``lower`` carries on the one of ``upper``."""
        a, b = upper.label, lower.label
        if not a or not b or _pitch(upper, lower) > config.TABLE_WRAP_PITCH * em:
            return False
        return not a.text.endswith(":") and (
            b.text[0].islower() or b.text[0] == "(" or a.text.endswith(_OPEN_ENDINGS)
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
            and (
                line.label.text[0].islower()
                or line.label.text[0] == "("
                or i + 1 == len(lines)
                or not continues(line, lines[i + 1])
            )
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
