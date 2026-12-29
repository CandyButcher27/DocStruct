import re
from collections import Counter
from dataclasses import dataclass

from docstruct import config
from docstruct.geometry.columns import Row, _is_prose, group_rows, split_regions
from docstruct.geometry.tables import is_number

_MARK = re.compile(
    r"^(?:\((?:\d+|[a-z]|[ivxlcdm]+)\)|(?:\d+(?:\.\d+)*|[ivxlcdm]+|[a-z])[.)]|[•●▪◦‣*–-])(?:\s|$)", re.I
)
_UNMAPPED = re.compile(r"(?:\(cid:\d+\))+")
_OTHER = re.compile(
    r"^(?i:fig(?:ure)?\.?\s*\d)|^(?:if|elif|else|for|while|def|class|try|except)\b|[?=]|\.{3}|https?://"
)


@dataclass
class LabelRegion:
    words: Row
    grid: list[list[str]] | None


def _text(words):
    """The words of one line. Pieces of a word, split where its font or size changes, are joined."""
    out = ""
    for before, w in zip([None, *words], words):
        # The pieces touch and are drawn one after the other, without a space between them.
        apart = before and (
            before.get("drawn_to") is None or w["drawn"] != before["drawn_to"] + 1
            or w["x0"] - before["x1"] > config.LABEL_SPLIT_GAP * (w["bottom"] - w["top"])
        )
        out += (" " if apart else "") + w["text"]
    return out


def _seen(words):
    """The words without glyphs that have no letter, such as a tab drawn as "(cid:9)"."""
    return [w for w in words if not _UNMAPPED.fullmatch(w["text"])]


def _edges(rows, width, em):
    counts = Counter()
    start = min(row[0]["x0"] for row in rows) + config.LABEL_MIN_WIDTH * width
    for row in map(_seen, rows):
        for i, w in enumerate(row):
            x = w["x0"]
            if start <= x <= config.LABEL_MAX_WIDTH * width and (
                not i or row[i - 1]["text"].endswith(":")
                or x - row[i - 1]["x1"] >= config.TABLE_NARROW_GAP * em
            ):
                counts[round(x)] += 1
    play = config.LABEL_EDGE_PLAY
    candidates = []
    for x, count in counts.most_common():
        if any(abs(x - other) <= play for other in candidates):
            continue
        nearby = range(round(x - play), round(x + play) + 1)
        if count >= config.LABEL_MIN_PAIRS or sum(counts[i] for i in nearby) >= config.LABEL_MIN_PAIRS:
            candidates.append(x)
    return candidates


def _extra_column(words, em):
    return any(b["x0"] - a["x1"] > config.LABEL_EXTRA_GAP * em
               for a, b in zip(words, words[1:]) if not _MARK.fullmatch(a["text"]))


def _bands(rows, edge, em, blocked):
    band = []
    previous = None
    for i, row in enumerate(rows):
        if i in blocked:
            if band:
                yield band
                band = []
            continue
        top = row[0]["top"]
        j = next((j for j, w in enumerate(row) if w["x0"] >= edge - config.LABEL_EDGE_PLAY), len(row))
        left, right = row[:j], row[j:]
        whole, row = left, _seen(row)
        if not row:
            band.append((i, top, left or right, []))
            continue
        left, right = _seen(left), _seen(right)
        label = _text(left)
        title = left and not label.endswith(":") and not _MARK.match(label) and (
            _text(row).isupper() or row[0]["bottom"] - row[0]["top"] > config.HEADER_SIZE_RATIO * em
            or any(m in row[0].get("fontname", "").lower() for m in config.BOLD_FONT_MARKERS)
        ) and (not right or right[0]["x0"] - left[-1]["x1"] < config.TABLE_CELL_GAP * em)
        crosses = left and (left[-1]["x1"] > edge or right and (
            (right[0]["x0"] > edge + config.LABEL_EDGE_PLAY or not (label.endswith(":") or _MARK.match(label)))
            and right[0]["x0"] - left[-1]["x1"] < config.TABLE_CELL_GAP * em
        ))
        if title or crosses or previous is not None and top - previous > config.LABEL_BREAK * em:
            if band:
                yield band
                band = []
        if title:
            yield i
        elif not crosses:
            band.append((i, top, whole, right))
        previous = top
    if band:
        yield band


def _table(band, edge, em):
    grid = []
    aligned = marked = numeric = extra = odd = 0
    last_left = last_right = None
    ends = False  # whether the last label line closed with a colon
    depth = 0
    for _, top, left, right in band:
        label = _text(_seen(left))
        if left and not label:  # nothing but unmapped glyphs: kept, but no evidence
            if not grid:
                grid.append(["", ""])
            grid[-1][0] = (grid[-1][0] + " " + _text(left)).strip()
            last_left = top
        elif left:
            odd += bool(_OTHER.search(label))
            if not grid or not grid[-1][0] or _MARK.match(label) or ends or (
                right and grid[-1][1] and top - max(last_left, last_right) > config.LABEL_ROW_PITCH * em
            ):
                grid.append(["", ""])
                depth = 0
            depth += 1
            odd += depth == config.LABEL_MAX_LINES + 1
            grid[-1][0] = (grid[-1][0] + " " + _text(left)).strip()
            ends = label.endswith(":")
            last_left = top
        if right:
            if not grid:
                grid.append(["", ""])
            if grid[-1][0] and not grid[-1][1]:
                odd += last_left is None or top - last_left > config.LABEL_VALUE_DELAY * em
                aligned += abs(right[0]["x0"] - edge) <= config.LABEL_EDGE_PLAY
                extra += _extra_column(right, em)
            grid[-1][1] = (grid[-1][1] + "\n" + _text(right)).strip()
            last_right = top
        odd += bool(left) and _extra_column(_seen(left), em)
    pairs = [(a, b) for a, b in grid if a and b]
    for label, value in pairs:
        label = _UNMAPPED.sub("", label).strip()
        body = _MARK.sub("", label)
        odd += not any(c.isalpha() for c in body) or label.endswith(".")
        marked += bool(_MARK.match(label) or label.endswith(":"))
        numeric += all(is_number(token) for token in value.split())
    if (
        not pairs or odd > config.LABEL_ODD_SHARE * len(grid) or marked < config.LABEL_MARKED_SHARE * len(pairs)
        or aligned < config.LABEL_ALIGNED_SHARE * len(pairs)
        or numeric >= config.TABLE_NUMERIC_SHARE * len(pairs)
        or all(value.lower() in {"yes", "no"} for _, value in pairs)
        or extra >= config.TABLE_COLUMN_FILL * len(pairs)
        or (
            not any(label.endswith(":") for label, _ in pairs)
            and _is_prose([left for _, _, left, _ in band if left], config.GUTTER_MIN_LETTERS_DRAWN_ACROSS)
            and _is_prose([right for _, _, _, right in band if right], config.GUTTER_MIN_LETTERS_DRAWN_ACROSS)
        )
    ):
        return None
    return aligned, grid


def _sections(rows, edge, em, blocked):
    sections = []
    count = 0
    title = None
    for band in _bands(rows, edge, em, blocked):
        if isinstance(band, int):
            title = band
            continue
        result = _table(band, edge, em)
        if result is None:
            continue
        first, last = band[0][0], band[-1][0]
        if sections and title == first - 1 and sections[-1][1] == first - 2:
            sections.append((title, title, None))
        else:
            if count >= config.LABEL_MIN_PAIRS:
                yield count, sections
            sections = []
            count = 0
        n, grid = result
        count += n
        sections.append((first, last, grid))
    if count >= config.LABEL_MIN_PAIRS:
        yield count, sections


def _enough_marks(words):
    count = 0
    for word in words:
        token = word["text"]
        if token.endswith(":") or (len(token) == 1 or token.endswith((".", ")"))) and _MARK.match(token):
            count += 1
            if count >= config.LABEL_MIN_PAIRS * config.LABEL_MARKED_SHARE:
                return True
    return False


def label_regions(words, rules, grids, boxes, page, em):
    if em <= 0 or not _enough_marks(words):
        yield from split_regions(words, rules, grids)
        return
    rows = group_rows(words)
    blocked = {
        i for box in boxes for i, row in enumerate(rows)
        if any(w["top"] < box.y1 and w["bottom"] > box.y0 for w in row)
    }
    candidates = [
        (count, sections, edge) for edge in _edges(rows, page.width, em)
        for count, sections in _sections(rows, edge, em, blocked)
    ]
    best = {}
    for _, sections, edge in sorted(candidates, key=lambda item: -item[0]):
        indices = range(sections[0][0], sections[-1][1] + 1)
        if blocked.isdisjoint(indices):
            blocked.update(indices)
            for first, last, grid in sections:
                cells = [w for row in rows[first:last + 1] for w in row]
                if grid and sum(bool(_MARK.match(a) and _MARK.match(b)) for a, b in grid) >= config.LABEL_MARKED_SHARE * len(grid):
                    split = edge - config.LABEL_EDGE_PLAY
                    best[first] = last, [[w for w in cells if w["x0"] < split], [w for w in cells if w["x0"] >= split]]
                else:
                    best[first] = last, [LabelRegion(cells, grid)]
    if not best:
        yield from split_regions(words, rules, grids)
        return
    start = 0
    for first, (last, regions) in sorted(best.items()):
        yield from split_regions([w for row in rows[start:first] for w in row], rules, grids)
        yield from regions
        start = last + 1
    yield from split_regions([w for row in rows[start:] for w in row], rules, grids)
