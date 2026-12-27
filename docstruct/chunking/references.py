"""Say what a chunk contains and which other chunks its text points to.

"See Table 3" is of little use to a reader who only gets that chunk. Each mention of a
numbered figure, table or section is linked to the chunk that holds it.
"""

from __future__ import annotations

import re
from typing import Dict, Iterator, List, Tuple

from docstruct.schema import Block, Chunk

_KINDS = {"fig": "Figure", "tab": "Table", "sec": "Section", "cha": "Chapter", "app": "Appendix",
          "exh": "Exhibit", "ste": "Step"}
_NUMBER = r"(?P<number>\d+(?:[.\-]\d+)*[a-zA-Z]?|[A-Z](?:[.\-]?\d+)*)(?![\w%])"
# "Supplementary Figure 2" and "Appendix 1—figure 2" are not Figure 2.
_NOT_MAIN = r"(?<!(?i:supplementary)\s)(?<!(?i:supplemental)\s)(?<!\d\u2014)"
_MENTION_RE = re.compile(rf"\b{_NOT_MAIN}(?P<kind>[Ff]ig(?:ure|\.)?|FIGURE|[Tt]able|TABLE|[Ss]ection|[Cc]hapter|[Aa]ppendix|[Ee]xhibit)(?P<many>s\.?)?\s*{_NUMBER}")
_MORE_RE = re.compile(rf"\s*(?P<join>,\s*and|,|and|&|to|[-\u2013])\s*{_NUMBER}")
_HEADING_RE = re.compile(rf"\s*(?:(?P<kind>section|chapter|appendix)\s+)?{_NUMBER}[.:)]?\s", re.IGNORECASE)

WARNING_RE = re.compile(
    r"^\W*(?:(?:W(?:arning|ARNING)|C(?:aution|AUTION)|D(?:anger|ANGER)"
    r"|\u091a\u0947\u0924\u093e\u0935\u0928\u0940|\u0938\u093e\u0935\u0927\u093e\u0928\u0940?"
    r"|\u0b8e\u0b9a\u0bcd\u0b9a\u0bb0\u0bbf\u0b95\u0bcd\u0b95\u0bc8|\u0c39\u0c46\u0c1a\u0c4d\u0c1a\u0c30\u0c3f\u0c15)"
    r"(?:\s*[:!\u2013]|\W*$)|(?:Important|IMPORTANT|Notice|NOTICE|Attention|ATTENTION)\s*[:!])",
    re.MULTILINE,
)
STEP_RE = re.compile(r"^\s*(?:step\s*(\d{1,2})\b|(\d{1,2})[.)]\s+[^\W\d])", re.IGNORECASE | re.MULTILINE)


def _has_steps(text: str) -> bool:
    """Lines numbered one after the other, as the steps of a procedure are."""
    numbers = [int(a or b) for a, b in STEP_RE.findall(text)]
    return any(b == a + 1 for a, b in zip(numbers, numbers[1:]))


def _key(kind: str, number: str) -> Tuple[str, str]:
    return _KINDS[kind.lower()[:3]], number.rstrip(".").upper()


def find_mentions(text: str) -> Iterator[Tuple[int, str, str, str]]:
    """Start, kind, number and wording of each mention; "Figs. 2 and 4-6" is four of them."""
    for found in _MENTION_RE.finditer(text):
        kind, number = _key(found["kind"], found["number"])
        numbers = [number]
        if found["many"]:
            if (span := re.fullmatch(r"(\d+)-(\d+)", number)) and int(span[1]) < int(span[2]):
                numbers = _between(span[1], span[2])
            end = found.end()
            while more := _MORE_RE.match(text, end):
                last = more["number"].rstrip(".").upper()
                is_range = more["join"] in ("to", "-", "\u2013")
                numbers += _between(numbers[-1], last)[1:] if is_range else [last]
                end = more.end()
        yield found.start(), kind, numbers[0], " ".join(found[0].split())
        for number in numbers[1:]:
            yield found.start(), kind, number, f"{kind} {number}"


def _between(first: str, last: str) -> List[str]:
    if first.isdigit() and last.isdigit() and 0 < int(last) - int(first) < 20:
        return [str(n) for n in range(int(first), int(last) + 1)]
    return [first, last]


def whole(number: str) -> str:
    """The figure that a part belongs to: "3A" is in 3."""
    return re.sub(r"(?<=\d)[A-Z]$", "", number)


def link_references(chunks: List[Chunk], blocks: List[Block]) -> None:
    """Fill ``metadata["contains"]`` and ``metadata["refers_to"]`` of each chunk."""
    holder: Dict[str, str] = {}
    for chunk in chunks:
        for block_id in chunk.source_block_ids:
            holder.setdefault(block_id, chunk.chunk_id)
    targets: Dict[Tuple[str, str], str] = {}
    for block in sorted(blocks, key=lambda b: b.reading_order):
        if block.block_id not in holder:
            continue
        if block.label == "caption" and (found := _MENTION_RE.match((block.text or "").strip())):
            targets.setdefault(_key(found["kind"], found["number"]), holder[block.block_id])
        elif block.label == "header" and (found := _HEADING_RE.match(block.text or "")):
            targets.setdefault(_key(found["kind"] or "section", found["number"]), holder[block.block_id])

    for chunk in chunks:
        contains = []
        if WARNING_RE.search(chunk.content):
            contains.append("warning")
        if chunk.chunk_type == "text" and _has_steps(chunk.content):
            contains.append("steps")
        if contains:
            chunk.metadata["contains"] = contains
        links = {}
        for _, kind, number, _ in find_mentions(chunk.content):
            target = targets.get((kind, number)) or targets.get((kind, whole(number)))
            if target and target != chunk.chunk_id:
                links[f"{kind} {number}"] = target
        if links:
            chunk.metadata["refers_to"] = links
