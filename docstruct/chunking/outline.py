from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from operator import itemgetter

from pdfminer.pdftypes import PDFObjRef
from pdfminer.psparser import PSLiteral
from pdfminer.utils import decode_text

from docstruct import config

_MAX_DESTINATIONS = 20000


@dataclass
class Entry:
    depth: int
    title: str
    page: int
    top: float | None


def _resolve(value):
    return value.resolve() if isinstance(value, PDFObjRef) else value


def _walk(root, names=False):
    # get_outlines follows First/Next recursively, even when a cycle yields no titles.
    pending = [(root, 0)]
    seen = set()
    while pending:
        ref, depth = pending.pop()
        key = ref.objid if isinstance(ref, PDFObjRef) else id(ref)
        if key in seen or len(seen) >= config.OUTLINE_MAX_ENTRIES or depth > config.OUTLINE_MAX_DEPTH:
            raise ValueError("Invalid outline tree")
        seen.add(key)
        node = _resolve(ref)
        remaining = config.OUTLINE_MAX_ENTRIES - len(seen) - len(pending)
        if names:
            kids = _resolve(node.get("Kids", []))
            if len(kids) > remaining or kids and depth >= config.OUTLINE_MAX_DEPTH:
                raise ValueError("Too many name tree nodes")
            pending.extend((kid, depth + 1) for kid in kids)
        else:
            if "First" in node and depth >= config.OUTLINE_MAX_DEPTH:
                raise ValueError("Outline too deep")
            if ("Next" in node) + ("First" in node) > remaining:
                raise ValueError("Too many outline nodes")
            if "Next" in node:
                pending.append((node["Next"], depth))
            if "First" in node:
                pending.append((node["First"], depth + 1))
        yield depth, node


def _destinations(catalog):
    direct = _resolve(catalog.get("Dests", {}))
    if len(direct) > _MAX_DESTINATIONS:
        return {}
    result = dict(direct)
    remaining = _MAX_DESTINATIONS - len(result)
    root = _resolve(catalog.get("Names", {})).get("Dests")
    if root:
        for _, node in _walk(root, names=True):
            pairs = _resolve(node.get("Names", []))
            count = len(pairs) // 2
            if count > remaining:
                break
            remaining -= count
            result.update(zip(pairs[::2], pairs[1::2]))
    return result


def _destination_top(page, dest):
    left, low, right, high = page.page_obj.mediabox
    rotation = page.page_obj.rotate % 360
    kind = getattr(dest[1], "name", None) if len(dest) > 1 else None
    index = {
        0: {"XYZ": 3, "FitH": 2, "FitBH": 2, "FitR": 5},
        90: {"XYZ": 2, "FitV": 2, "FitBV": 2, "FitR": 2},
        180: {"XYZ": 3, "FitH": 2, "FitBH": 2, "FitR": 3},
        270: {"XYZ": 2, "FitV": 2, "FitBV": 2, "FitR": 4},
    }.get(rotation, {}).get(kind)
    if not index or index >= len(dest):
        return None
    value = _resolve(dest[index])
    start, end = {0: (high, low), 90: (left, right), 180: (low, high), 270: (right, left)}[rotation]
    if type(value) in (float, int) and min(start, end) <= value <= max(start, end):
        return page.mediabox[1] + abs(value - start)


def _entry(node, depth, pages, names):
    raw = _resolve(node["Title"])[:2 + 4 * config.OUTLINE_MAX_TITLE]
    title = decode_text(raw) if isinstance(raw, bytes) else raw
    title = "".join(" " if unicodedata.category(c).startswith("C") else c for c in title)
    title = " ".join(title.split())[:config.OUTLINE_MAX_TITLE].strip()
    if not _letters(title) or re.fullmatch(r"(?i)(?:page|slide|untitled)\s*\d*|.*\.(?:pdf|docx?|pptx?)", title):
        return
    if re.match(config.CAPTION_PREFIX_PATTERN, title, re.I) or re.search(r"\.{3,}\s*\d+$", title):
        return
    if re.match(r"^\d+(?:\.\d+)*[.)]?\s+.+(?:[.;!]|\s\d{3,})$", title):
        return
    if "Dest" in node:
        dest = _resolve(node["Dest"])
    else:
        action = _resolve(node["A"])
        if action["S"].name != "GoTo":
            return
        dest = _resolve(action["D"])
    if isinstance(dest, PSLiteral):
        dest = dest.name
    if isinstance(dest, (str, bytes)):
        if isinstance(dest, bytes) and dest not in names:
            dest = decode_text(dest)
        dest = _resolve(names[dest])
    if isinstance(dest, dict):
        dest = _resolve(dest["D"])
    number, page = pages[dest[0].objid]
    return Entry(depth, title, number, _destination_top(page, dest))


def read_outline(pdf):
    try:
        catalog = pdf.doc.catalog
        if "Outlines" not in catalog:
            return []
        pages = {p.page_obj.pageid: (i, p) for i, p in enumerate(pdf.pages)}
        try:
            names = _destinations(catalog)
        except Exception:
            names = {}
        entries = []
        for depth, node in _walk(catalog["Outlines"]):
            if depth:
                try:
                    entry = _entry(node, depth, pages, names)
                except Exception:
                    continue
                if entry:
                    entries.append(entry)
        return entries
    except Exception:
        return []


def _letters(text):
    return re.sub(r"[\W\d_]+", "", unicodedata.normalize("NFKC", text).casefold())


def _targets(title):
    short = re.sub(r"^(?:chapter|section|part)\b\s*", "", title, flags=re.I)
    short = _letters(re.sub(r"^(?:[A-Z]|[IVX]+)\.\s+", "", short))
    return tuple(dict.fromkeys(filter(None, (_letters(title), short))))


def _page_matches(blocks, targets):
    trie = {}
    for target in targets:
        node = trie
        for char in target:
            node = node.setdefault(char, {})
        node[None] = target

    lines = []
    starts = {}
    ends = set()
    length = 0
    for block in blocks:
        if block.label == "table":
            lines.append(" ")
            length += 1
            continue
        offset = 0
        for line in (block.text or "").splitlines():
            start = length
            for word in re.findall(r"\w+", unicodedata.normalize("NFKC", line).casefold()):
                value = re.sub(r"[\d_]+", "", word)
                lines.append(value)
                length += len(value)
                if word[-1].isalpha():
                    ends.add(length)
            if length > start and block.label not in ("caption", "furniture"):
                starts[start] = (block, offset, length)
                if block.label == "header" and re.match(r"^\s*[A-Z]\.\d+(?:\.\d+)*\.?\s+", line):
                    starts[start + 1] = (block, offset, length)
            offset += len(line.split())

    text = "".join(lines)
    matches = defaultdict(lambda: defaultdict(list))
    for start, (block, offset, end) in starts.items():
        node = trie
        for i in range(start, len(text)):
            node = node.get(text[i])
            if not node:
                break
            if None in node and i + 1 in ends:
                group = (block.label != "header", i + 1 != end)
                matches[node[None]][group].append(((block.reading_order, offset), block.bbox.y0, block.block_id))
    for groups in matches.values():
        for group, hits in groups.items():
            ordered = all(a[1] <= b[1] for a, b in pairwise(hits))
            groups[group] = hits, ordered
    return matches


def _nearest(hits, ordered, first, top):
    if not ordered:
        return min(hits[first:], key=lambda hit: abs(hit[1] - top))
    index = bisect_left(hits, top, lo=first, key=itemgetter(1))
    if index == first:
        return hits[first]
    lower = hits[index - 1][1]
    if index < len(hits) and hits[index][1] - top < top - lower:
        return hits[index]
    return hits[bisect_left(hits, lower, lo=first, hi=index, key=itemgetter(1))]


def _locate(entry, blocks, targets, matches, previous):
    top = entry.top or 0
    candidates = []
    for target in targets:
        exact = []
        for (body, partial), (hits, ordered) in matches.get(target, {}).items():
            first = bisect_right(hits, previous, key=itemgetter(0))
            if first == len(hits):
                continue
            pos, y, bid = _nearest(hits, ordered, first, top)
            candidate = (body, partial, abs(y - top), pos, bid)
            if not partial and entry.top is not None:
                exact.append(candidate)
            else:
                candidates.append(candidate)
        if exact:
            candidates.append(min(exact, key=lambda c: (c[2], c[0], c[3])))
    if candidates:
        *_, pos, bid = min(candidates)
        return pos, bid if not pos[1] else None, True
    first = bisect_right(blocks, previous[0], key=lambda b: b.reading_order)
    for i in range(first, len(blocks)):
        block = blocks[i]
        if block.bbox.y0 >= top:
            return (block.reading_order, 0), None, False
        if top < block.bbox.y1:
            return (block.reading_order, len((block.text or "").split())), None, False
    return (float("inf"), 0), None, False


def outline_sections(entries, blocks, pages):
    if len(entries) < config.OUTLINE_MIN_ENTRIES or pages > 1 and len({e.page for e in entries}) == 1:
        return {}, {}
    by_page = {e.page: [] for e in entries}
    for block in blocks:
        if block.page_num in by_page:
            by_page[block.page_num].append(block)
    targets = defaultdict(set)
    keys = [_targets(entry.title) for entry in entries]
    for entry, variants in zip(entries, keys):
        targets[entry.page].update(variants)
    matches = {}
    for page, group in by_page.items():
        group.sort(key=lambda b: b.reading_order)
        matches[page] = _page_matches(group, targets[page])

    depth = max(e.depth for e in entries)
    root = min(e.depth for e in entries)
    drop_root = (
        depth - root >= 3 and sum(e.depth == root for e in entries) == 1
        and not re.match(r"(?i)^(?:chapter\b|\d+\s)", entries[0].title)
    )
    headings = {}
    for block in blocks:
        if block.label == "header" and block.text:
            headings.setdefault(_letters(block.text), set()).add(block.page_num)
    stack = []
    starts = []
    levels = {}
    printed = 0
    previous = {}
    for entry, variants in zip(entries, keys):
        page = entry.page
        pos, bid, found = _locate(entry, by_page[page], variants, matches[page], previous.get(page, (-1, -1)))
        if found:
            previous[page] = pos
        printed += found
        while stack and stack[-1].depth >= entry.depth:
            stack.pop()
        elsewhere = headings.get(_letters(entry.title), set())
        if not found and len(elsewhere) == 1 and page not in elsewhere:
            continue
        path = [e.title for e in stack] + [entry.title]
        if len(path) > 3:
            path = [path[0], path[1], path[-1]]
        starts.append(((page, *pos), tuple(path)))
        if bid:
            levels[bid] = len(path)
        if drop_root and entry.depth == root:
            continue
        if depth - entry.depth >= 3 and re.match(r"(?i)^part\b", entry.title):
            continue
        stack.append(entry)
    if printed < max(config.OUTLINE_MIN_ENTRIES, len(entries) * config.OUTLINE_MIN_PRINTED):
        return {}, {}
    if pages > 1 and len({pos[0] for pos, _ in starts}) == 1:
        return {}, {}

    starts.sort(key=lambda item: item[0][0])
    positions = [pos for pos, _ in starts]
    for i in reversed(range(len(positions) - 1)):
        positions[i] = min(positions[i], positions[i + 1])
    last = positions[-1][0]
    partial = pages - last - 1 > (pages - positions[0][0]) * config.OUTLINE_TAIL_SHARE
    paths = {}
    for block in blocks:
        key = block.page_num, block.reading_order
        i = bisect_right(positions, (*key, 0))
        path = () if not i or partial and block.page_num > last else starts[i - 1][1]
        changes = [(0, path)]
        while i < len(starts) and positions[i][:2] == key:
            changes.append((positions[i][2], starts[i][1]))
            i += 1
        paths[block.block_id] = changes
    return levels, paths
