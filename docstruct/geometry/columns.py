"""Find column gutters from word boxes and split a page into reading regions.

A gutter is a tall empty rectangle with running prose on both sides of it. Empty
height alone is not evidence: the space between a table's label and value columns is
just as empty (and just as tall), so a rectangle only becomes a gutter when the lines
on *both* sides look like prose. Weak evidence means no split.

``split_regions`` applies the best gutter and recurses into the four parts around it
(above, left, right, below). Full-width titles, captions and tables cross the gutter,
so they bound the rectangle and keep their vertical place; a page whose column count
changes, or that has three or more columns, falls out of the same recursion.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from docstruct import config

Word = Dict[str, Any]
Row = List[Word]


def group_rows(words: List[Word]) -> List[Row]:
    """Words sharing a baseline (within ``LINE_Y_TOLERANCE``), left to right."""
    rows: List[Row] = []
    for w in sorted(words, key=lambda w: (round(w["top"], 1), w["x0"])):
        if rows and abs(w["top"] - rows[-1][0]["top"]) <= config.LINE_Y_TOLERANCE:
            rows[-1].append(w)
        else:
            rows.append([w])
    for row in rows:
        row.sort(key=lambda w: w["x0"])
    return rows


@dataclass
class _Rect:
    x0: float
    x1: float
    first: int  # row indices, inclusive
    last: int


def _row_gaps(row: Row, min_width: float) -> List[Tuple[float, float]]:
    gaps = []
    reach = float("-inf")
    for w in row:
        if w["x0"] - reach >= min_width:
            gaps.append((reach, w["x0"]))
        reach = max(reach, w["x1"])
    gaps.append((reach, float("inf")))
    return gaps


def _empty_rects(rows: List[Row], min_width: float) -> List[_Rect]:
    """Every maximal run of rows sharing an empty x-interval of ``min_width``."""
    active: Dict[Tuple[float, float], int] = {}
    found: List[_Rect] = []
    for i, row in enumerate(rows):
        gaps = _row_gaps(row, min_width)
        nxt: Dict[Tuple[float, float], int] = {g: i for g in gaps}
        for (x0, x1), start in active.items():
            survives = False
            for g0, g1 in gaps:
                lo, hi = max(x0, g0), min(x1, g1)
                if hi - lo >= min_width:
                    nxt[(lo, hi)] = min(start, nxt.get((lo, hi), i))
                    survives = survives or (lo, hi) == (x0, x1)
            if not survives:
                found.append(_Rect(x0, x1, start, i - 1))
        active = nxt
    found.extend(_Rect(x0, x1, s, len(rows) - 1) for (x0, x1), s in active.items())
    return [r for r in found if r.x0 != float("-inf") and r.x1 != float("inf")]


def _bar(x0: float, x1: float, top: float, bottom: float) -> Word:
    """A textless word: blocks gutters like text does, but is never output."""
    return {"text": "", "x0": x0, "x1": x1, "top": top, "bottom": bottom}


def _middle(row: Row) -> float:
    return (row[0]["top"] + row[0]["bottom"]) / 2


def _segments(rows: List[Row], rect: _Rect, left: bool, em: float) -> List[Row]:
    """The run of words touching the rectangle's edge in each row, one side only.

    The run stops at the next wide gap, so a table row contributes the single cell
    beside the rectangle while a line of prose contributes the whole line. Subscripts
    and superscripts form rows of their own; only the widest of overlapping rows counts.
    """
    segments: List[Row] = []

    def width(segment: Row) -> float:
        return segment[-1]["x1"] - segment[0]["x0"]

    for row in rows[rect.first : rect.last + 1]:
        if left:
            side = [w for w in reversed(row) if w["text"] and w["x1"] <= rect.x0]
        else:
            side = [w for w in row if w["text"] and w["x0"] >= rect.x1]
        run = side[:1]
        for w in side[1:]:
            gap = run[-1]["x0"] - w["x1"] if left else w["x0"] - run[-1]["x1"]
            if gap > config.GUTTER_SEGMENT_GAP * em:
                break
            run.append(w)
        if not run:
            continue
        if left:
            run.reverse()
        if segments and _middle(run) - _middle(segments[-1]) < config.GUTTER_SUBROW_DISTANCE * em:
            if width(run) > width(segments[-1]):
                segments[-1] = run
        else:
            segments.append(run)
    return segments


def _resumptions(segments: List[Row], em: float) -> List[float]:
    """Tops of the lines that follow a paragraph gap on one side of a gutter."""
    gap = config.GUTTER_PARAGRAPH_GAP * em
    return [
        b[0]["top"]
        for a, b in zip(segments, segments[1:])
        if b[0]["top"] - max(w["bottom"] for w in a) >= gap
    ]


def _is_grid(left: List[Row], right: List[Row], em: float) -> bool:
    """Whether both sides keep starting again at the same height, as table rows do.

    Columns of prose break their paragraphs independently of each other.
    """
    starts_l, starts_r = _resumptions(left, em), _resumptions(right, em)
    shared = sum(
        any(abs(a - b) <= config.LINE_Y_TOLERANCE for b in starts_r) for a in starts_l
    )
    return (
        shared >= config.GUTTER_GRID_MIN_SHARED
        and shared >= config.GUTTER_GRID_SHARE * min(len(starts_l), len(starts_r))
    )


def _is_prose(segments: List[Row], min_letters: int) -> bool:
    texts = ["".join(w["text"] for w in seg) for seg in segments]
    letters = [sum(c.isalpha() for c in t) for t in texts]
    digits = sum(c.isdigit() for t in texts for c in t)
    return (
        statistics.median(letters) >= min_letters
        and digits <= config.GUTTER_MAX_DIGIT_SHARE * (digits + sum(letters))
    )


def _switches(left: List[Row], right: List[Row]) -> float:
    """How often the PDF draws from one side to the other and back, per line.

    Columns are drawn one after the other (near 0); table rows are drawn across (near 1).
    """
    if any(w["drawn"] is None for seg in left + right for w in seg):
        # Unknown, on a scan: test for a table, but ask for no more prose than usual.
        return (config.GUTTER_GRID_MIN_SWITCHES + config.GUTTER_MAX_SWITCHES) / 2
    drawn = sorted(
        [(w["drawn"], 0) for seg in left for w in seg]
        + [(w["drawn"], 1) for seg in right for w in seg]
    )
    changes = sum(a[1] != b[1] for a, b in zip(drawn, drawn[1:]))
    return changes / 2 / min(len(left), len(right))


def _find_gutter(rows: List[Row], em: float) -> _Rect | None:
    """The accepted rectangle with the most lines on its shorter side."""
    gutters: List[Tuple[Tuple[int, float, float], _Rect]] = []
    tables: List[_Rect] = []
    for rect in _empty_rects(rows, config.GUTTER_MIN_WIDTH * em):
        left = _segments(rows, rect, True, em)
        right = _segments(rows, rect, False, em)
        if min(len(left), len(right)) < config.GUTTER_MIN_LINES:
            continue
        switches = _switches(left, right)
        if switches > config.GUTTER_GRID_MIN_SWITCHES and _is_grid(left, right, em):
            tables.append(rect)
            continue
        letters = config.GUTTER_MIN_LETTERS
        if switches > config.GUTTER_MAX_SWITCHES:
            # Some producers draw real columns line by line; ask for more prose there.
            if min(len(left), len(right)) < config.GUTTER_MIN_LINES_DRAWN_ACROSS:
                continue
            letters = config.GUTTER_MIN_LETTERS_DRAWN_ACROSS
        if _is_prose(left, letters) and _is_prose(right, letters):
            key = (min(len(left), len(right)), rect.x1 - rect.x0, -rect.x0)
            gutters.append((key, rect))
    # A narrower rectangle inside a table can look like prose on its own.
    gutters = [
        (key, r)
        for key, r in gutters
        if not any(
            t.first <= r.first and r.last <= t.last and t.x0 < r.x1 and r.x0 < t.x1 for t in tables
        )
    ]
    return max(gutters, key=lambda g: g[0])[1] if gutters else None


def _trim(rows: List[Row], rect: _Rect, em: float, whole_page: bool) -> _Rect:
    """Give back a first or last row that belongs above or below the columns.

    A running header, a page number, or a heading for the full-width text underneath
    does not cross the gutter, so the rectangle runs straight past it. Such a row is
    set apart by a blank band; inside the page it must also sit on the far side, where
    reading the columns in turn would misplace it.
    """
    gap = config.GUTTER_EDGE_GAP * em
    first, last = rect.first, rect.last

    def space_below(i: int) -> float:
        return min(w["top"] for w in rows[i + 1]) - max(w["bottom"] for w in rows[i])

    header = whole_page and first == 0
    footer = whole_page and last == len(rows) - 1
    if (header or rows[first][0]["x0"] >= rect.x1) and space_below(first) >= gap:
        first += 1
    if (footer or rows[last][-1]["x1"] <= rect.x0) and space_below(last - 1) >= gap:
        last -= 1
    return _Rect(rect.x0, rect.x1, first, last)


def _split(rows: List[Row], em: float) -> List[List[Word]]:
    regions: List[List[Word]] = []
    pending = [rows]  # parts of the page still to split, the next one to read last
    splits = 0
    while pending:
        rows = pending.pop()
        if not any(w["text"] for row in rows for w in row):
            continue
        rect = _find_gutter(rows, em) if splits < config.GUTTER_MAX_SPLITS else None
        if rect is None:
            regions.append([w for row in rows for w in row if w["text"]])
            continue
        rect = _trim(rows, rect, em, whole_page=splits == 0)
        splits += 1
        body = rows[rect.first : rect.last + 1]
        left = [[w for w in row if w["x1"] <= rect.x0] for row in body]
        right = [[w for w in row if w["x0"] >= rect.x1] for row in body]
        pending += [
            rows[rect.last + 1 :],
            [row for row in right if row],
            [row for row in left if row],
            rows[: rect.first],
        ]
    return regions


def split_regions(
    words: List[Word],
    rules: List[Tuple[float, float, float]] = (),
    tables: List[Tuple[float, float, float, float]] = (),
) -> List[List[Word]]:
    """Partition ``words`` into regions in reading order; one region means no columns.

    ``rules`` are horizontal strokes ``(x0, x1, y)``: one that crosses a gutter ends it.
    ``tables`` are boxes ``(x0, top, x1, bottom)`` no gutter may run through.
    """
    if not words:
        return []
    em = statistics.median(w["bottom"] - w["top"] for w in words)
    if em <= 0:  # mostly zero-size hidden text: every gap would look like a gutter
        return [words]
    rows = group_rows(words)
    for row in rows:
        y = _middle(row)
        for x0, top, x1, bottom in tables:
            if top <= y <= bottom and any(x0 <= w["x0"] <= x1 for w in row):
                row.append(_bar(x0, x1, row[0]["top"], row[0]["bottom"]))
        row.sort(key=lambda w: w["x0"])
    rows += [
        [_bar(x0, x1, y, y)]
        for x0, x1, y in sorted(set(rules), key=lambda r: (r[2], r[0], r[1]))
        if x1 - x0 >= config.GUTTER_MIN_RULE * em
    ]
    return _split(sorted(rows, key=_middle), em)
