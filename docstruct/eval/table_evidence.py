"""Complete OHR-Bench table evidence: a bare row plus what is needed to read it.

90% of the benchmark's table questions mark one table row as evidence, without its column
headings. This finds that row in the benchmark's own page text and adds the caption, the
heading rows, the group label above the row and the footnotes it points to. It never uses
the question, the answer, a chunker's output or a score, so the repair can not favour one.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from docstruct.eval.markup import strip_markup

_TABLE = re.compile(r"\\begin\{tabular\}.*?\\end\{tabular\}", re.S)   # after flatten()
_EDGE = re.compile(r"\\(begin|end)\{(?:tabular|array|aligned|gathered)\}")
_COLUMNS = re.compile(r"\\begin\{tabular\}(?:\[[^\]]*\])?\s*(?:\{(?:[^{}]|\{[^{}]*\})*\})?")
_ROW_END = re.compile(r"\\\\(?![A-Za-z%&$#_])")
_WORD = re.compile(r"[^\W_]+")
_YEAR = re.compile(r"(?:19|20)\d\d")
_MARK = re.compile(r"\(([a-z]|\d)\)")
_RAISED = re.compile(r"\^\s*\{((?:[^{}]|\{[^{}]*\})*)\}")   # footnote marks, not "(1)" for minus one
_ESCAPES = {"\t": r"\t", "\b": r"\b", "\f": r"\f", "\r": r"\r"}
_LOST = re.compile("[\t\b\f\r](?=[a-z])")
MIN_OVERLAP = 0.8       # share of words a page row and an evidence row must have in common
MAX_HEADING_ROWS = 4
MAX_CAPTION_WORDS = 60


def _words(text: str) -> List[str]:
    # Digits the page text spaces out ("2 4 , 5 7 8") are joined, on both sides alike.
    return _WORD.findall(re.sub(r"(?<=\d)[ ,.](?=\d)", "", strip_markup(text)).lower())


def flatten(page: str) -> str:
    """The page with every table inside a table cell turned into plain cell text."""
    out, depth, at = [], 0, 0
    for edge in _EDGE.finditer(page):
        part = page[at: edge.start()]
        out.append(re.sub(r"\\\\|(?<!\\)&", " ", part) if depth > 1 else part)
        opening = edge.group(1) == "begin"
        outer = "tabular" in edge.group() and depth == (0 if opening else 1)
        depth = max(depth + (1 if opening else -1), 0)
        at = edge.end()
        if outer:
            out.append(edge.group())
        elif columns := re.match(r"\s*\{[lcr|]*\}", page[at:]):
            at += columns.end()
    return "".join(out) + page[at:]


def _rows(table: str) -> List[str]:
    body = re.sub(r"\\end\{tabular\}|\\hline", " ", _COLUMNS.sub(" ", table, count=1))
    return [r.strip() for r in _ROW_END.split(body) if _words(r)]


def _cells(row: str) -> List[str]:
    return [strip_markup(c) for c in re.split(r"(?<!\\)&", row)]


def _is_data(row: str) -> bool:
    """A labelled row with a number that is no year or date."""
    first, *rest = _cells(row)
    values = [c for c in rest if re.search(r"\d", c) and not re.search(r"[A-Za-z]{3}", c)
              and not _YEAR.fullmatch(c.strip())]
    return bool(_WORD.search(first)) and bool(values)


def _is_group(row: str) -> bool:
    filled = [c for c in _cells(row) if _WORD.search(c)]
    return len(filled) == 1


def _overlap(a: List[str], b: List[str]) -> float:
    a, b = set(a), set(b)
    return len(a & b) / max(len(a | b), 1)


def _match(line: List[str], rows: List[List[str]]) -> List[int]:
    """The rows equal to ``line`` (all of them, as nothing says which), else those
    that contain it, else the closest one."""
    exact = [i for i, r in enumerate(rows) if r == line]
    if exact:
        return exact
    if len(line) >= 3:                       # the marked text is one part of a row
        inside = f" {' '.join(line)} "
        part = [i for i, r in enumerate(rows) if inside in f" {' '.join(r)} "]
        if part:
            return part
    scores = [_overlap(line, r) for r in rows]
    best = max(range(len(rows)), key=scores.__getitem__, default=None)
    return [best] if best is not None and scores[best] >= MIN_OVERLAP else []


def _caption(before: str, after: str) -> List[str]:
    """The table's own caption, else the last sentence before it, under the nearest heading."""
    after_lines = [p.strip() for p in after.split("\n") if p.strip()][:1]
    own = [p for p in after_lines if re.match(r"Table\s*\d+", p)]
    lines = [p.strip() for p in _TABLE.sub("\n", before).split("\n") if p.strip()]
    near = lines[-1:] if lines else []
    if near and len(near[0].split()) > MAX_CAPTION_WORDS:
        near = [re.split(r"(?<=[.:])\s+(?=[A-Z])", near[0])[-1]]
    heading = [p for p in lines[:-1] if len(p.split()) <= 15 and not p.endswith((".", ",", ";", ":"))][-1:]
    if any(re.match(r"Table\s*\d+", p) for p in heading + near):
        own = []
    return heading + near + own


def repair(evidence: str, page: str) -> Tuple[str, str]:
    """``(evidence to use, status)``; the evidence is unchanged unless status is "repaired"."""
    # "\\text" and "\\begin" reached the file as a tab or backspace plus the rest of the word.
    text = _LOST.sub(lambda m: _ESCAPES[m.group()], evidence)
    # Some evidence is a printed Python list of rows, or has \\hline between rows.
    marked = [x.strip() for x in re.split(r"\\\\(?=\s|$)|\n|\\hline|', '|^\['|'\]$", text)]
    marked = [x for x in marked if _words(x)]
    lines = [_words(x) for x in marked]
    page = flatten(page)
    best = None
    for table in _TABLE.finditer(page):
        rows = _rows(table.group())
        keys = [_words(r) for r in rows]
        hits = sorted({i for x in lines for i in _match(x, keys)})
        if hits and (best is None or len(hits) > len(best[2])):
            best = (table, rows, hits, keys)
    if best is None:
        text = " ".join(_words(page))
        return evidence, "prose" if " ".join(sum(lines, [])) in text else "not found"
    table, rows, hits, keys = best
    first_data = next((i for i, r in enumerate(rows) if _is_data(r)), 1)
    heads = list(range(min(max(first_data, 1), MAX_HEADING_ROWS)))
    # Group labels right above the first figures ("Year ended 2016") belong to those rows only.
    while len(heads) > 1 and _is_group(rows[heads[-1]]) and _WORD.search(_cells(rows[heads[-1]])[0]):
        heads.pop()
    keep = set(heads) | set(hits)
    for i in hits:
        group = next((j for j in range(i - 1, heads[-1], -1) if _is_group(rows[j])), None)
        if group is not None:
            keep.add(group)
    names = {}
    for i in hits:                    # a name in a cell that spans rows is printed on the first one
        if i > heads[-1] and "&" in rows[i] and not _WORD.search(_cells(rows[i])[0]):
            above = next((j for j in range(i - 1, heads[-1], -1) if _WORD.search(_cells(rows[j])[0])), None)
            if above is not None and above not in keep:
                names[above] = re.split(r"(?<!\\)&", rows[above])[0].strip()
    body = [names.get(i, rows[i]) for i in sorted(keep | set(names))]
    # Marked lines that match no row are kept as they are, never dropped.
    have = f" {' '.join(w for r in body for w in _words(r))} "
    body += [x for x, w in zip(marked, lines) if not _match(w, keys) and f" {' '.join(w)} " not in have]
    marks = set(_MARK.findall(" ".join(x for r in body for x in _RAISED.findall(r))))
    after = page[table.end():]
    notes = [p.strip() for p in after.split("\n")
             if (m := _MARK.match(p.strip())) and m.group(1) in marks]
    text = "\n".join(_caption(page[: table.start()], after) + [r + r" \\" for r in body] + notes)
    return text, "repaired"
