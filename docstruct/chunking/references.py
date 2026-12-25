"""Say what a chunk contains and which other chunks its text points to.

"See Table 3" is of little use to a reader who only gets that chunk. Each mention of a
numbered figure, table or section is linked to the chunk that holds it.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

from docstruct.schema import Block, Chunk

_KINDS = {"fig": "Figure", "tab": "Table", "sec": "Section", "cha": "Chapter", "app": "Appendix",
          "exh": "Exhibit", "ste": "Step"}
_NUMBER = r"(?P<number>\d+(?:[.\-]\d+)*[a-z]?|[A-Z](?:[.\-]?\d+)*)(?![\w%])"
_MENTION_RE = re.compile(rf"\b(?P<kind>[Ff]ig(?:ure|\.)?|FIGURE|[Tt]able|TABLE|[Ss]ection|[Cc]hapter|[Aa]ppendix|[Ee]xhibit)s?\s*{_NUMBER}")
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
        for found in _MENTION_RE.finditer(chunk.content):
            kind, number = _key(found["kind"], found["number"])
            target = targets.get((kind, number))
            if target and target != chunk.chunk_id:
                links[f"{kind} {number}"] = target
        if links:
            chunk.metadata["refers_to"] = links
