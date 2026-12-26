"""Measures of scripts/compare.py. Each takes a sample and a tool's output, both plain data.

Furniture (running headers, footers, page numbers) is left out of every tool's text, by the
tool's own label, and gold furniture is measured only as a leak. All measures are 0 to 1.
"""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter
from html.parser import HTMLParser


def words(text: str) -> list[str]:
    out, current = [], []
    for c in unicodedata.normalize("NFKC", text or "").lower():
        if unicodedata.category(c)[0] in "LNM":
            current.append(c)
        elif current:
            out.append("".join(current))
            current = []
    return out + ["".join(current)] * bool(current)


def squash(text: str) -> str:
    return "".join(words(text))


def f1(gold: Counter, got: Counter):
    if not gold:
        return None
    return 2 * sum((gold & got).values()) / (sum(gold.values()) + sum(got.values()))


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def body(out) -> str:
    return "\n".join(e["text"] for e in out["elements"] if e["kind"] != "furniture")


def of_kind(out, kind) -> Counter:
    return Counter(w for e in out["elements"] if e["kind"] == kind for w in words(e["text"]))


# --- Tables -------------------------------------------------------------------

class _Table(HTMLParser):
    """Rows of (text, rowspan, colspan); head and body are one."""

    def __init__(self):
        super().__init__()
        self.tables, self.cell = [], None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th") and self.tables:
            if not self.tables[-1]:
                self.tables[-1].append([])
            spans = {k: int(v) if (v or "").isdigit() and int(v) else 1 for k, v in attrs if k.endswith("span")}
            self.cell = ["", spans.get("rowspan", 1), spans.get("colspan", 1)]

    def handle_data(self, data):
        if self.cell:
            self.cell[0] += data

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell:
            self.tables[-1][-1].append(tuple(self.cell))
            self.cell = None


def tables(markup: str) -> list:
    parser = _Table()
    parser.feed(markup or "")
    return [[row for row in table if row] for table in parser.tables if any(table)]


def output_tables(out) -> list:
    return [t for e in out["elements"] if e.get("html") for t in tables(e["html"])]


def grid(table) -> list[list[str]]:
    taken = {}
    for r, row in enumerate(table):
        c = 0
        for text, down, across in row:
            while (r, c) in taken:
                c += 1
            for y in range(down):
                for x in range(across):
                    taken[r + y, c + x] = text
            c += across
    if not taken:
        return []
    height, width = (1 + max(k[i] for k in taken) for i in (0, 1))
    return [[taken.get((r, c), "") for c in range(width)] for r in range(height)]


def teds(gold, got) -> float:
    """Tree edit distance similarity (Zhong et al. 2020), of table, rows and cells."""
    from apted import APTED, Config
    from rapidfuzz.distance import Levenshtein

    class Costs(Config):
        def rename(self, a, b):
            if a[0][:3] != b[0][:3]:
                return 1.0
            if a[0][0] != "td":
                return 0.0
            return Levenshtein.normalized_distance(a[0][3], b[0][3])

        def children(self, node):
            return node[1]

    def tree(table):
        return (("table", 1, 1, ""), [
            (("tr", 1, 1, ""), [(("td", down, across, squash(text)), []) for text, down, across in row]) for row in table
        ])

    size = max(1 + len(t) + sum(map(len, t)) for t in (gold, got))
    return max(0.0, 1 - APTED(tree(gold), tree(got), Costs()).compute_edit_distance() / size)


def merged_cells(gold, got):
    """F1 of the cells that span several rows or columns, by text and span."""
    def spans(table):
        return Counter((squash(t), d, a) for row in table for t, d, a in row if (d > 1 or a > 1) and squash(t))
    return f1(spans(gold), spans(got))


def tables_crops(item, out):
    gold, found = tables(item["html"])[0], output_tables(out)
    scores = [teds(gold, t) for t in found]
    best = found[scores.index(max(scores))] if found else []
    return {"teds": max(scores, default=0.0), "merged_cells": merged_cells(gold, best), "found": float(bool(found)),
            "word_f1": f1(Counter(w for row in gold for c in row for w in words(c[0])), Counter(words(body(out))))}


def tables_real(item, out):
    """Tests of olmOCR-bench: a cell, and what stands beside or above it."""
    from rapidfuzz.distance import Levenshtein

    grids = [[[squash(c) for c in row] for row in grid(t)] for t in output_tables(out)]

    def same(want, cell, slack):
        return Levenshtein.distance(squash(want), cell, score_cutoff=slack) <= slack

    def holds(test, g, r, c):
        slack = test["max_diffs"]
        near = {"up": (r - 1, c), "down": (r + 1, c), "left": (r, c - 1), "right": (r, c + 1)}
        for side, (y, x) in near.items():
            if test.get(side) and not (0 <= y < len(g) and 0 <= x < len(g[y]) and same(test[side], g[y][x], slack)):
                return False
        if test.get("top_heading") and not any(same(test["top_heading"], g[y][c], slack) for y in range(r)):
            return False
        return not test.get("left_heading") or any(same(test["left_heading"], g[r][x], slack) for x in range(c))

    def passes(test):
        return any(
            same(test["cell"], cell, test["max_diffs"]) and holds(test, g, r, c)
            for g in grids for r, row in enumerate(g) for c, cell in enumerate(row)
        )
    return {"cell_tests": mean([float(passes(t)) for t in item["tests"] if squash(t["cell"])]),
            "found": float(bool(grids))}


# --- Order --------------------------------------------------------------------

def place(passage: str, text: str):
    """Where a passage starts in the text, or None. Both are squashed."""
    from rapidfuzz import fuzz

    head = passage[:80]
    if (at := text.find(head)) >= 0:
        return at
    found = fuzz.partial_ratio_alignment(head, text, score_cutoff=75)
    return found.dest_start if found else None


def ordered_pairs(blocks, text: str):
    """Share of all pairs of gold passages that are both found, the first before the second."""
    passages = [squash(b["text"]) for b in sorted(blocks, key=lambda b: b["order"])]
    passages = [p for p in passages if len(p) >= 15]
    if len(passages) < 2:
        return None
    at = [place(p, text) for p in passages]
    pairs = [(a, b) for i, a in enumerate(at) for b in at[i + 1:]]
    return sum(a is not None and b is not None and a < b for a, b in pairs) / len(pairs)


# --- Pages with gold blocks ---------------------------------------------------

def _block_text(block):
    if block["kind"] == "table":
        return " ".join(c[0] for t in tables(block["html"]) for row in t for c in row)
    return block["text"]


def blocks(item, out):
    gold = item["blocks"]

    def of(kind):
        return Counter(w for b in gold if b["kind"] == kind for w in words(b["text"]))

    content = Counter(w for b in gold if b["kind"] not in ("furniture", "figure", "formula") for w in words(_block_text(b)))
    text = body(out)
    got = Counter(words(text))
    leak = of("furniture") - content
    figure = of("figure")
    paragraphs = [Counter(words(b["text"])) for b in gold if b["kind"] == "text"]
    paragraphs = [p for p in paragraphs if sum(p.values()) >= 20]
    chunks = None if out["chunks"] is None else [Counter(words(c)) for c in out["chunks"]]
    gold_tables, found = [t for b in gold if b["kind"] == "table" for t in tables(b["html"])], output_tables(out)
    small = [t for t in gold_tables if sum(map(len, t)) <= 400]
    return {
        # Words of figures and of furniture are neither wanted nor held against a tool.
        # A display formula has no gold as plain text, so its page cannot be scored by words.
        "word_f1": None if any(b["kind"] == "formula" for b in gold) else f1(content, got - (leak + figure)),
        "ordered_pairs": ordered_pairs([b for b in gold if b["order"] is not None and b["kind"] not in ("furniture", "table", "formula")],
                                       squash(text)),
        "headings": f1(of("heading"), of_kind(out, "heading")),
        "captions": f1(of("caption"), of_kind(out, "caption")),
        "no_leak": 1 - sum((leak & (got - content)).values()) / sum(leak.values()) if leak else None,
        "figure_words": sum((figure & (got - content)).values()) / sum(figure.values()) if figure else None,
        "teds": mean([max((teds(t, f) for f in found if sum(map(len, f)) <= 600), default=0.0) for t in small]),
        "paragraph_in_chunk": None if chunks is None or not paragraphs else mean([
            float(any(sum((p & c).values()) >= 0.8 * sum(p.values()) for c in chunks)) for p in paragraphs
        ]),
        "chunk_words": None if not chunks else mean([float(sum(c.values())) for c in chunks]),
    }


# --- Others -------------------------------------------------------------------

def scans_real(item, out):
    """How much of a passage people picked can be read, at its best place in the output."""
    from rapidfuzz import fuzz

    text = squash(body(out))
    present = [t for t in item["tests"] if t["type"] == "present" and squash(t["text"])]
    pairs = [t for t in item["tests"] if t["type"] == "order"]

    def ordered(test):
        a, b = (place(squash(test[k]), text) for k in ("before", "after"))
        return float(a is not None and b is not None and a < b)

    passages = [squash(t["text"]) for t in present] or [squash(t[k]) for t in pairs for k in ("before", "after")]
    return {"passage_read": mean([fuzz.partial_ratio(p, text) / 100 if len(text) >= len(p) / 2 else 0.0 for p in passages]),
            "order_tests": mean([ordered(t) for t in pairs])}


def forms(item, out):
    from rapidfuzz.distance import Levenshtein

    by_id = {b["id"]: b for b in item["form"]}
    pairs = [(squash(by_id[q]["text"]), squash(by_id[a]["text"])) for b in item["form"] for q, a in b["linking"]
             if q == b["id"] and by_id[q]["label"] == "question" and by_id[a]["label"] == "answer"]
    pairs = [p for p in pairs if all(p)]
    text = squash(body(out))

    def follows(question, answer):
        """The answer starts within ten characters of the end of its question."""
        start = 0
        while (at := text.find(question, start)) >= 0:
            after = text[at + len(question): at + len(question) + len(answer) + 12]
            if any(Levenshtein.normalized_similarity(answer, after[i: i + len(answer)]) >= 0.8 for i in range(11)):
                return 1.0
            start = at + 1
        return 0.0

    chunks = None if out["chunks"] is None else [squash(c) for c in out["chunks"]]
    # Chinese has no spaces between words, so its characters are compared.
    units = squash if item.get("language") == "zh" else words
    return {
        "answer_after_question": mean([follows(*p) for p in pairs]),
        "word_f1": f1(Counter(w for b in item["form"] for w in units(b["text"])), Counter(units(body(out)))),
        "pair_in_chunk": None if chunks is None else mean([float(any(q in c and a in c for c in chunks)) for q, a in pairs]),
    }


def indic(item, out):
    from rapidfuzz.distance import Levenshtein

    gold, got = words(item["text"]), words(body(out))
    if not gold:
        return {}
    # As a character error rate: extra text can cost more than the whole block.
    line = " ".join(gold)
    errors = Levenshtein.distance(line, " ".join(got)) / len(line)
    return {"characters": max(0.0, 1 - errors), "word_f1": f1(Counter(gold), Counter(got))}


# --- Generated PDFs -----------------------------------------------------------

def _share_together(chunks, groups):
    """Share of the groups whose texts all stand in one chunk."""
    chunks = [squash(c) for c in chunks]
    return mean([float(any(all(squash(t) in c for t in group) for c in chunks)) for group in groups])


def made_tables(item, out):
    gold = item["made"]
    keys = [squash(r) for r in gold["rows"]]
    found = [{squash(c) for row in t for c, _, _ in row} for t in output_tables(out)]
    return {
        "one_table": max((sum(k in f for k in keys) / len(keys) for f in found), default=0.0),
        "row_with_head": None if out["chunks"] is None else
        _share_together(out["chunks"], [[r, *gold["heads"]] for r in gold["rows"]]),
    }


def made_manuals(item, out):
    return {"warning_with_step": None if out["chunks"] is None else _share_together(out["chunks"], item["made"]["pairs"])}


def made_forms(item, out):
    text = body(out)
    flat = squash(text)
    states = {True: set(), False: set()}
    for label, on in item["made"]["ticks"]:
        found = re.search(r"(\S*)\s*" + re.escape(label).replace(r"\ ", r"\s+") + r"[ \t]*([^\w\s]*)", text)
        if found is None:
            states[on].add("lost")
        else:
            states[on].add(re.sub(r"[a-z]{2,}", "", found.group(1).lower()) + found.group(2))
    return {
        "value_after_label": mean([float(squash(k + v) in flat) for k, v in item["made"]["fields"]]),
        # Any mark will do, as long as it tells ticked from not ticked.
        "ticks_told_apart": float(not states[True] & states[False] and all(states.values()))
        if len({on for _, on in item["made"]["ticks"]}) == 2 else None,
    }


def made_slides(item, out):
    if out["chunks"] is None:
        return {}
    slides = [[squash(t) for t in slide] for slide in item["made"]["slides"]]
    chunks = [squash(c) for c in out["chunks"]]

    def alone(n):
        others = [t for k, s in enumerate(slides) if k != n for t in s]
        return any(all(t in c for t in slides[n]) and not any(t in c for t in others) for c in chunks)
    return {"slide_is_chunk": mean([float(alone(n)) for n in range(len(slides))])}


def made_charts(item, out):
    gold = item["made"]
    flat = squash(body(out))
    names = [*gold["labels"], gold["axis"]]
    return {"chart_words": mean([float(squash(n) in flat) for n in names]),
            "words_with_caption": None if out["chunks"] is None else
            _share_together(out["chunks"], [[n, gold["caption"]] for n in names])}


def layout(item, out):
    """Pages with labelled regions, whose text was made of the OCR words in them (scripts/more_data.py)."""
    gold = lambda kind: Counter(w for b in item["blocks"] if b["kind"] == kind for w in words(b["text"]))
    shown = Counter(words(body(out)))
    leak = gold("furniture") - Counter(w for b in item["blocks"] if b["kind"] not in ("furniture", "figure") for w in words(b["text"]))
    everything = Counter(w for b in item["blocks"] for w in words(b["text"]))
    return {
        "headings": f1(gold("heading"), of_kind(out, "heading")),
        "captions": f1(gold("caption"), of_kind(out, "caption")),
        "table_words": f1(gold("table"), of_kind(out, "table")),
        "no_leak": 1 - sum((leak & shown).values()) / sum(leak.values()) if leak else None,
        "words_kept": sum((everything & Counter(w for e in out["elements"] for w in words(e["text"]))).values())
        / sum(everything.values()) if everything else None,
    }


def _follows_within(first, second, text, gap):
    """The second passage starts at most ``gap`` characters after the end of the first, both squashed."""
    first, second = squash(first), squash(second)
    start = 0
    while first and second and (at := text.find(first, start)) >= 0:
        if second in text[at + len(first): at + len(first) + gap + len(second)]:
            return 1.0
        start = at + 1
    return 0.0


def receipts(item, out):
    text = squash(body(out))
    chunks = None if out["chunks"] is None else [squash(c) for c in out["chunks"]]
    pairs = item["pairs"]
    return {
        # A count and a unit price may stand between the name and the price.
        "item_with_price": mean([_follows_within(*p, text, 24) for p in pairs]),
        "item_in_chunk": None if chunks is None else mean([
            float(any(squash(n) in c and squash(p) in c for c in chunks)) for n, p in pairs]),
        "fields_read": mean([float(squash(v) in text) for v in item["fields"].values()]),
        "total_after_label": _follows_within("total", item["fields"]["total"], text, 16) if item["fields"].get("total") else None,
        "word_f1": f1(Counter(words(item["text"])), Counter(words(body(out)))),
    }


def charts(item, out):
    text = squash(body(out))
    chunks = None if out["chunks"] is None else [squash(c) for c in out["chunks"]]
    labels = [squash(v) for v in item["labels"] if squash(v)]
    title = squash(item["title"])
    seen = set(words(" ".join(w["text"] for call in item.get("words") or [] for w in call)))
    # Only values that are printed on the chart: OCR read them as a word of their own.
    values = [(row[0], v) for row in item["rows"][1:] for v in row[1:2] if words(v) and set(words(v)) <= seen] \
        if item["rows"] and len(item["rows"][0]) == 2 else []
    return {
        "labels_read": mean([float(v in text) for v in labels]),
        "title_read": float(title in text) if title else None,
        "labels_with_title": mean([float(any(title in c and v in c for c in chunks)) for v in labels]) if title and chunks is not None else None,
        "value_after_label": mean([_follows_within(k, v, text, 4) for k, v in values]),
    }


SCORERS = {"scans_real": scans_real, "scans_made": blocks, "tables_crops": tables_crops, "tables_real": tables_real,
           "manuals": blocks, "forms": forms, "figures": blocks, "magazines": blocks, "slides": blocks, "mixed": blocks,
           "indic": indic, "made_tables": made_tables, "made_manuals": made_manuals, "made_forms": made_forms,
           "made_slides": made_slides, "made_charts": made_charts,
           "d4la": layout, "m6doc": layout, "receipts_cord": receipts, "receipts_sroie": receipts,
           "charts_chartqa": charts, "charts_plotqa": charts, "forms_xfund": forms}


def score(item, out) -> dict:
    return {k: v for k, v in SCORERS[item["suite"]](item, out).items() if v is not None}
