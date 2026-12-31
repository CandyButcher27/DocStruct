"""Strip LaTeX, HTML and markdown markup before the text relevance rules compare.

OHR-Bench writes most of its table evidence as LaTeX rows (``& 67.73 & $2.16 \\%$``)
while a chunk carries plain text or a markdown table. The rules in ``relevance`` split
on whitespace, so ``&``, ``$2.16`` and ``|`` count as words that never match.

The same function runs on both sides. It drops markup and nothing else: it does not
rejoin letters that the gold spaces out (``$8751 B H$``) or repair numbers. The rules
were frozen on 2026-12-29, from the gold alone, before any real chunker was scored.
"""

from __future__ import annotations

import html
import re

_STEPS = [(re.compile(p), r) for p, r in (
    (r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^<>]*)?/?>", " "),             # HTML tags
    (r"\\begin\{[^{}]*\}(?:\{[^{}]*\})?|\\end\{[^{}]*\}", " "),     # environments
    (r"\\multi(?:column|row)\{[^{}]*\}\{[^{}]*\}", " "),            # keep only the cell text
    (r"\\cline\{[^{}]*\}", " "),
    (r"\\([%&#_])", r" \1 "),                                       # escaped characters
    (r"(?<=\d) +%", "%"),                                           # "2.16 \%" is "2.16%"
    (r"\\[A-Za-z]+", " "),                                          # commands
    (r"[\\${}&|^_~*#`]", " "),
    (r"(?<!\S):?-{3,}:?(?!\S)", " "),                               # markdown header rule
)]


def strip_markup(text: str) -> str:
    text = html.unescape(text or "")
    for pattern, replacement in _STEPS:
        text = pattern.sub(replacement, text)
    return " ".join(text.split())
