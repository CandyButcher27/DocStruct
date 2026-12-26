"""Say how the parts of a document belong together: elements, and relations between them.

Read from the finished blocks, so nothing here changes what a parse returns.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from docstruct.chunking.assembler import _REFERENCES_RE
from docstruct.chunking.hierarchy_builder import assign_header_levels
from docstruct.chunking.references import _HEADING_RE, _MENTION_RE, STEP_RE, WARNING_RE, _key
from docstruct.extraction.forms import CHECKED, UNCHECKED
from docstruct.reading_order import _space_between
from docstruct.schema import Block, BoundingBox
from docstruct.utils.geometry import turn_back

_TYPES = {"header": "heading", "furniture": "header_footer"}
# The last five are the bullets of the Symbol and Wingdings fonts; a bullet without a
# character in its font reads "(cid:127)".
_BULLETS = "\u2022\u25e6\u25aa\u25ab\u25cf\u25cb\u25a0\u2023\u2043\u2219\u00b7\u27a2\u27a4\u25ba\u25b6\u2713\u2714\u2756\u25c6\u25c7\uf0b7\uf0a7\uf0d8\uf0fc\uf076"
_ITEM_RE = re.compile(
    rf"\s*(?P<marker>[{_BULLETS}]|\(cid:127\)(?=\s)|[-\u2013*](?=\s+\S)"
    r"|(?i:step)\s*\d{1,2}(?!\w)[.:)]?(?=\s+\S)"
    r"|(?:\(?(?:\d{1,2}(?:\.\d{1,2})*|[a-z]|[ivx]{2,4})[.)]|\(?[A-Z]\))(?=\s+\S))(?P<text>.*)"
)
_STEP_MARKER_RE = re.compile(r"(step\s*|\()?(\d{1,2})[.:)]?", re.IGNORECASE)

Relations = List[Dict[str, str]]


def _items(text: str) -> List[Dict]:
    """The items of a list with their markers, or nothing if the text is not a list."""
    items: List[Dict] = []
    before = ""
    for line in text.splitlines():
        if found := _ITEM_RE.match(line):
            items.append({"marker": found["marker"], "depth": 0, "text": found["text"].strip()})
        elif items:
            items[-1]["text"] = f"{items[-1]['text']} {line.strip()}".strip()
        else:
            before = line.strip() or before
    if not any(item["text"] for item in items):
        return []
    marker = items[0]["marker"]
    # A wrapped line of prose can begin with "3. " or a dash, and a footnote with a star.
    if before and not before.endswith(":") and marker not in _BULLETS or marker == "*" and len(items) == 1:
        return []
    if marker in "-\u2013" and not any(c.isalpha() for item in items for c in item["text"]):  # "- 12 -"
        return []
    if len(items) == 1 and re.fullmatch(r"\(?[a-z][.)]", marker):  # "(a) Speed (b) Cost" under a figure
        letter = marker.strip("().")
        if marker.replace(letter, chr(ord(letter) + 1)) in items[0]["text"].split():
            return []
    return items


def _depth(marker: str, levels: List[Tuple[str, str]]) -> int:
    """Depth of an item by the kind of its marker. ``levels`` holds the open kinds from the
    outside in, each with its last letter, and is brought up to date."""
    kind = re.sub(r"\d+", "1", marker.lower())
    letter = marker.strip("().")
    if letter.isascii() and letter.isalpha():
        seen = dict(levels)
        kind = marker.replace(letter, "A" if letter.isupper() else "a")
        roman = marker.replace(letter, "i")
        follows = len(letter) == 1 and seen.get(kind) == chr(ord(letter) - 1)
        if len(letter) > 1 or not follows and (letter == "i" or letter in "vx" and roman in seen):
            kind = roman
    depth = next((n for n, (known, _) in enumerate(levels) if known == kind), len(levels))
    levels[depth:] = [(kind, letter)]
    return depth


def _steps(element: Dict) -> List[Tuple[str, int]]:
    """Style and number of the steps an element holds, those of its outermost list only."""
    if element["type"] == "caption":
        text = element["text"]
        # Overprinted labels can yield two copies of each glyph, but just one space.
        if re.fullmatch(r"(?:(\S)\1|\s)+", text):
            text = re.sub(r"(\S)\1", r"\1", text)
        found = re.match(r"step\s*(\d{1,2})\s*(?:$|[-–—:])", text, re.I)
        return [("step", int(found[1]))] if found else []
    if element["type"] == "heading":
        found = STEP_RE.match(element["text"])
        return [("step", int(found[1]))] if found and found[1] else []
    steps = []
    for item in element.get("items", ()):
        found = _STEP_MARKER_RE.fullmatch(item["marker"])
        if found and item["depth"] == element["depth"]:
            is_word = item["marker"].lower().startswith("step")
            steps.append(("step" if is_word else re.sub(r"\d+", "1", item["marker"]), int(found[2])))
    return steps


def _skew(doc, page: int) -> float:
    return (doc.diagnostics.get("ocr") or {}).get(str(page), {}).get("skew", 0.0)


def _box(doc, box, page: int, size: BoundingBox) -> List[float]:
    return [round(v, 1) for v in turn_back(box, _skew(doc, page), size)]


def _block_element(doc, block: Block, levels: Dict[str, int]) -> Dict:
    box, text = block.bbox, block.text or ""
    element = {
        "id": block.block_id,
        "type": _TYPES.get(block.label, block.label),
        "text": text,
        "page": block.page_num + 1,
        "bbox": _box(doc, [box.x0, box.y0, box.x1, box.y1], block.page_num, box),
    }
    if block.label == "header":
        element["level"] = levels[block.block_id]
    elif block.label == "table":
        header_rows, spans = block.header_rows, block.table_spans
        if block.table_data:
            element["rows"] = [[cell or "" for cell in row] for row in block.table_data]
        if header_rows is not None:
            element["header_rows"] = header_rows
        if spans:
            element["spans"] = [dict(span) for span in spans]
    elif block.label == "text":
        if items := _items(text):
            element.update(type="list", items=items)
        if WARNING_RE.match(text):
            element["type"] = "warning"
    if block.parts:
        element["regions"] = [
            {"page": part["page"] + 1, "bbox": _box(doc, part["bbox"], part["page"], box)}
            for part in block.parts
        ]
    return element


def _field_element(doc, field: Dict, number: int, size: Optional[BoundingBox]) -> Dict:
    box = [round(v, 1) for v in field["bbox"]]
    if size is not None and "field" not in field:
        # Read from the words of the page, which were levelled; a fillable field never was.
        box = _box(doc, field["bbox"], field["page"] - 1, size)
    element = {
        "id": f"field_{number:04d}",
        "type": "form_field",
        "text": f"{field['name']}: {field['value']}".strip(" :"),
        "page": field["page"],
        "bbox": box,
        "name": field["name"],
        "value": field["value"],
    }
    if field["value"] in (CHECKED, UNCHECKED):
        element["checked"] = field["value"] == CHECKED
    return element


def _boxes_on(blocks: List[Block]) -> Dict[int, List[Tuple[BoundingBox, int]]]:
    """For each page (from 0) the boxes on it with the place of their block in the order."""
    out: Dict[int, List[Tuple[BoundingBox, int]]] = {}
    for n, block in enumerate(blocks):
        size = (block.bbox.page_width, block.bbox.page_height)
        out.setdefault(block.page_num, []).append((block.bbox, n))
        for part in (block.parts or [])[1:]:
            out.setdefault(part["page"], []).append((BoundingBox(*part["bbox"], *size), n))
    return out


def _elements(doc, blocks: List[Block]) -> List[Dict]:
    """Every element in reading order, a form field right after the block nearest to it."""
    levels = assign_header_levels(blocks)
    placed = [((n, 0), _block_element(doc, block, levels)) for n, block in enumerate(blocks)]
    boxes = _boxes_on(blocks)
    for number, field in enumerate(doc.fields):
        near = boxes.get(field["page"] - 1)
        if near:
            size = near[0][0]
            box = BoundingBox(*field["bbox"], size.page_width, size.page_height)
            place = min((_space_between(box, other), n) for other, n in near)[1]
        else:
            size = None
            place = max((n for n, b in enumerate(blocks) if b.page_num < field["page"]), default=-1)
        placed.append(((place, 1 + number), _field_element(doc, field, number, size)))
    elements = [element for _, element in sorted(placed, key=lambda p: p[0])]

    open_kinds: List[Tuple[str, str]] = []
    for order, element in enumerate(elements):
        element["order"] = order
        if element["type"] in ("heading", "text", "table"):
            open_kinds = []
        for item in element.get("items", ()):
            item["depth"] = _depth(item["marker"], open_kinds)
        if items := element.get("items"):
            element.update(marker=items[0]["marker"], depth=min(item["depth"] for item in items))
    return elements


def _pages(doc, blocks: List[Block], elements: List[Dict]) -> List[Dict]:
    sizes = {b.page_num + 1: (b.bbox.page_width, b.bbox.page_height) for b in blocks}
    ids: Dict[int, List[str]] = {}
    for element in elements:
        ids.setdefault(element["page"], []).append(element["id"])
    last = max([doc.diagnostics.get("pages") or 0, *ids, *(b.last_page + 1 for b in blocks)])
    pages = []
    for number in range(1, last + 1):
        page = {"page": number, "elements": ids.get(number, [])}
        if number in sizes:  # the size is known from the blocks only
            page["width"], page["height"] = (round(v, 1) for v in sizes[number])
        pages.append(page)
    return pages


def _sections(body: List[Dict]) -> Relations:
    relations: Relations = []
    path: List[Dict] = []
    for element in body:
        if element["type"] == "heading":
            while path and path[-1]["level"] >= element["level"]:
                path.pop()
        if path:
            relations.append({"type": "section_of", "from": path[-1]["id"], "to": element["id"]})
        if element["type"] == "heading":
            path.append(element)
    return relations


def _caption_targets(blocks: List[Block]) -> Dict[str, str]:
    """The figure or table of each caption that has one."""
    ids = {b.block_id for b in blocks}
    targets = {}
    for block in blocks:
        target = block.caption_target_id
        if target and target not in ids:  # a later part of a table that was joined into one block
            target = next((
                b.block_id for b in blocks
                if any(part["page"] == block.page_num for part in (b.parts or [])[1:])
            ), None)
        if target:
            targets[block.block_id] = target
    return targets


def _named(body: List[Dict], captions: Dict[str, str]) -> Dict[Tuple[str, str], str]:
    """What "Figure 3" or "Section 4.1" stands for."""
    named: Dict[Tuple[str, str], str] = {}
    # Captions with a figure or table first: a sentence "Table 2 lists ..." can pass for one.
    for element in sorted(body, key=lambda e: e["id"] not in captions):
        if element["type"] == "caption" and (found := _MENTION_RE.match(element["text"].strip())):
            named.setdefault(
                _key(found["kind"], found["number"]), captions.get(element["id"], element["id"])
            )
    is_first = True
    for element in body:
        if element["type"] == "heading":
            found = _HEADING_RE.match(element["text"] + " ")
            if found and found["kind"]:
                named.setdefault(_key(found["kind"], found["number"]), element["id"])
            elif found and found["number"][0].isdigit():
                named.setdefault(_key("section", found["number"]), element["id"])
            elif found and not is_first:  # not a title such as "A Study of Rivers"
                named.setdefault(_key("appendix", found["number"]), element["id"])
            is_first = False
    return named


def _find(named: Dict[Tuple[str, str], str], kind: str, number: str) -> Optional[str]:
    if number[0].isalpha() and kind in ("Section", "Appendix"):
        return named.get((kind, number)) or named.get(("Appendix", number)) or named.get(("Section", number))
    # "Figure 3a" is a part of Figure 3.
    return named.get((kind, number)) or named.get((kind, re.sub(r"(?<=\d)[A-Z]$", "", number)))


def _references(body: List[Dict], captions: Dict[str, str]) -> Relations:
    named = _named(body, captions)
    relations: Relations = []
    for element in body:
        if element["type"] == "form_field":  # its text is in a block too
            continue
        own = (element["id"], captions.get(element["id"]))
        seen = set()
        for found in _MENTION_RE.finditer(element["text"]):
            target = _find(named, *_key(found["kind"], found["number"]))
            text = " ".join(found[0].split())
            if element["type"] == "caption" and not element["text"][:found.start()].strip():
                continue  # its own name
            if target and target not in own and (target, text) not in seen:
                seen.add((target, text))
                relations.append({"type": "refers_to", "from": element["id"], "to": target, "text": text})
    return relations


def _procedures(body: List[Dict]) -> Relations:
    """Steps with the step after them, and warnings with the step they are about."""
    relations: Relations = []
    waiting: List[str] = []  # warnings with no step after them so far
    last: Optional[str] = None
    open_steps: Dict[str, Tuple[str, int]] = {}
    in_references = False

    def warn(step: Optional[str]) -> None:
        if step:
            relations.extend({"type": "warns", "from": w, "to": step} for w in waiting)
        waiting.clear()

    body = [e for e in body if e["type"] != "figure"]
    for i, element in enumerate(body):
        is_heading = element["type"] == "heading"
        steps = _steps(element)
        is_warning = element["type"] == "warning" or is_heading and WARNING_RE.match(element["text"])
        if is_heading and not steps and not is_warning:
            warn(last)
            last, open_steps = None, {}
            in_references = bool(_REFERENCES_RE.match(element["text"]))
        elif steps and not in_references:
            if element["type"] == "caption" and i + 1 < len(body):
                action = body[i + 1]
                if (action["type"] in ("text", "caption", "list") and not _steps(action)
                        and not STEP_RE.match(action["text"]) and not _MENTION_RE.match(action["text"])):
                    element = action
            warn(element["id"])
            style, number = steps[0]
            before = open_steps.get(style)
            if before and before[1] == number - 1:
                relations.append({"type": "next_step", "from": before[0], "to": element["id"]})
            open_steps.update({style: (element["id"], number) for style, number in steps})
            last = element["id"]
        elif is_warning:
            waiting.append(element["id"])
    warn(last)
    return relations


def _add_table_context(body: List[Dict], references: Relations) -> None:
    mentions = {(r["from"], r["to"]) for r in references}
    before: Optional[Dict] = None
    for element in body:
        if element["type"] == "table" and before is not None:
            if before["text"].rstrip().endswith(":") or (before["id"], element["id"]) in mentions:
                element["context"] = before["id"]
        if element["type"] in ("text", "list", "warning"):
            before = element
        elif element["type"] not in ("caption", "form_field"):
            before = None


def build_structure(doc) -> Dict:
    blocks = sorted(doc.blocks, key=lambda b: b.reading_order)
    elements = _elements(doc, blocks)
    body = [e for e in elements if e["type"] != "header_footer"]
    captions = _caption_targets(blocks)
    references = _references(body, captions)
    _add_table_context(body, references)
    return {
        "source": doc.path,
        "pages": _pages(doc, blocks, elements),
        "elements": elements,
        "relations": [
            *_sections(body),
            *({"type": "caption_of", "from": c, "to": target} for c, target in captions.items()),
            *references,
            *_procedures(body),
        ],
    }
