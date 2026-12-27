from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass

from pdfminer.pdftypes import PDFObjRef
from pdfminer.psparser import PSLiteral
from pdfminer.utils import decode_text

from docstruct import config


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
        if names:
            pending.extend((kid, depth + 1) for kid in _resolve(node.get("Kids", [])))
        else:
            if "Next" in node:
                pending.append((node["Next"], depth))
            if "First" in node:
                pending.append((node["First"], depth + 1))
        yield depth, node


def _destinations(catalog):
    result = dict(_resolve(catalog.get("Dests", {})))
    root = _resolve(catalog.get("Names", {})).get("Dests")
    if root:
        for _, node in _walk(root, names=True):
            pairs = _resolve(node.get("Names", []))
            result.update(zip(pairs[::2], pairs[1::2]))
    return result


def _entry(node, depth, pages, names):
    title = decode_text(_resolve(node["Title"]))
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
    page, ceiling = pages[dest[0].objid]
    index = {"XYZ": 3, "FitH": 2, "FitBH": 2, "FitR": 5}.get(dest[1].name)
    y = dest[index] if index and index < len(dest) else None
    return Entry(depth, title, page, ceiling - y if isinstance(y, (float, int)) else None)


def read_outline(pdf):
    try:
        catalog = pdf.doc.catalog
        if "Outlines" not in catalog:
            return []
        pages = {p.page_obj.pageid: (i, max(p.page_obj.mediabox[1::2])) for i, p in enumerate(pdf.pages)}
        names = _destinations(catalog)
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


def _page_lines(blocks):
    lines = []
    starts = {}
    length = 0
    for block in blocks:
        offset = 0
        for line in (block.text or "").splitlines():
            value = _letters(line)
            if value and block.label not in ("caption", "furniture"):
                starts[length] = (block, offset, len(value))
                if block.label == "header" and re.match(r"^\s*[A-Z]\.\d+(?:\.\d+)*\.?\s+", line):
                    starts[length + 1] = (block, offset, len(value) - 1)
            lines.append(value)
            length += len(value)
            offset += len(line.split())
    return "".join(lines), starts


def _locate(entry, blocks, text, lines, previous):
    key = _letters(entry.title)
    short = re.sub(r"^(?:chapter|section|part)\b\s*", "", entry.title, flags=re.I)
    short = _letters(re.sub(r"^(?:[A-Z]|[IVX]+)\.\s+", "", short))
    top = entry.top or 0
    candidates = []
    for target in dict.fromkeys((key, short)):
        if not target:
            continue
        index = text.find(target)
        while index >= 0:
            if index in lines:
                block, offset, size = lines[index]
                pos = block.reading_order, offset
                if pos > previous:
                    candidates.append((block.label != "header", size != len(target),
                                       abs(block.bbox.y0 - top), pos, block.block_id))
            index = text.find(target, index + 1)
    if candidates:
        *_, pos, bid = min(candidates)
        return pos, bid if not pos[1] else None, True
    for block in blocks:
        if block.reading_order <= previous[0]:
            continue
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
    lines = {}
    for page, group in by_page.items():
        group.sort(key=lambda b: b.reading_order)
        lines[page] = _page_lines(group)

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
    for entry in entries:
        page = entry.page
        pos, bid, found = _locate(entry, by_page[page], *lines[page], previous.get(page, (-1, -1)))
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
