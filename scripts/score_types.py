"""Score DocStruct on one kind of document. Samples come from scripts/corpora.py.

    python scripts/score_types.py pages --limit 3 --out pages.json
    python scripts/score_types.py --compare before.json after.json

suite    sample                                  measures
pages    OmniDocBench page images                text, order, headings, captions, tables, intact
layout   DocLayNet digital PDFs                  F1 of the words of each kind of block
tables   PubTabNet and FinTabNet images          F1 of neighbouring cells
forms    FUNSD scanned forms                     answers next to their question
indic    Indian-language page images             characters and words read right

text      1 - edit distance over the words of the page in reading order
intact    share of gold paragraphs that lie whole in one chunk
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import statistics
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

import docstruct
from corpora import load
from ocr_cache import cached

LANGUAGES = {
    "Hindi": "hi", "Tamil": "ta", "Telugu": "te", "English": "en", "Marathi": "mr", "Nepali": "ne",
    "Sanskrit": "sa", "Bengali": "bn", "Gujarati": "gu", "Kannada": "kn", "Malayalam": "ml",
    "Odia": "or", "Punjabi": "pa", "Assamese": "as", "Urdu": "ur",
}


def words(text: str) -> list[str]:
    """Runs of letters, digits and the marks that belong to them (vowel signs)."""
    out, current = [], []
    for c in unicodedata.normalize("NFKC", text).lower():
        if unicodedata.category(c)[0] in "LNM":
            current.append(c)
        elif current:
            out.append("".join(current))
            current = []
    return out + ["".join(current)] * bool(current)


def f1(gold: Counter, got: Counter) -> float | None:
    if not gold:
        return None
    return 2 * sum((gold & got).values()) / (sum(gold.values()) + sum(got.values()))


def similarity(a, b) -> float:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.normalized_similarity(a, b)


def parse_image(image: bytes, backend: str, languages=("en",)):
    """Parse a page image as the scan it would be in a PDF."""
    picture = Image.open(io.BytesIO(image)).convert("RGB")
    with tempfile.TemporaryDirectory() as tmp:
        # About A4: the images do not say how large the paper was.
        dpi = max(picture.size) / 11.7
        picture.save(f"{tmp}/page.pdf", "PDF", resolution=dpi, quality=95)
        return docstruct.parse(f"{tmp}/page.pdf", extraction_backend=cached(backend), languages=languages)


def adjacency(grid) -> Counter:
    """Pairs of neighbouring non-empty cells, right and down (ICDAR 2013)."""
    pairs = Counter()
    grid = [["".join(words(cell or "")) for cell in row] for row in grid]
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if not cell:
                continue
            right = next((x for x in row[c + 1:] if x), None)
            down = next((g[c] for g in grid[r + 1:] if c < len(g) and g[c]), None)
            for kind, other in (("right", right), ("down", down)):
                if other and other != cell:
                    pairs[kind, cell, other] += 1
    return pairs


class _Html(HTMLParser):
    def __init__(self):
        super().__init__()
        self.taken, self.row, self.column, self.open = {}, -1, 0, None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row, self.column = self.row + 1, 0
        elif tag in ("td", "th"):
            spans = dict(attrs)
            self.open = [[], int(spans.get("rowspan") or 1), int(spans.get("colspan") or 1)]

    def handle_data(self, data):
        if self.open:
            self.open[0].append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.open:
            text, down, across = self.open
            while (self.row, self.column) in self.taken:
                self.column += 1
            for r in range(down):
                for c in range(across):
                    self.taken[self.row + r, self.column + c] = "".join(text)
            self.open = None


def html_grid(html: str) -> list[list[str]]:
    parser = _Html()
    parser.feed(html)
    if not parser.taken:
        return []
    rows, cols = (1 + max(k[i] for k in parser.taken) for i in (0, 1))
    return [[parser.taken.get((r, c), "") for c in range(cols)] for r in range(rows)]


# --- Suites: each takes one sample and returns its measures -------------------

_NOT_CONTENT = {"header", "footer", "page_number", "abandon"}
_NO_TEXT = {"figure", "equation_isolated", "equation_semantic", "equation_caption"}


def _omni_text(block) -> str:
    if block["category_type"] == "table":
        return " ".join(cell for row in html_grid(block.get("html") or "") for cell in row)
    return re.sub(r"\$[^$]*\$", " ", block.get("text") or "")


def pages(item, backend):
    gold = [b for b in item["blocks"] if "mask" not in b["category_type"]]
    body = sorted(
        (b for b in gold if b["category_type"] not in _NOT_CONTENT | _NO_TEXT),
        key=lambda b: b.get("order") if b.get("order") is not None else 1e9,
    )
    doc = parse_image(item["image"], backend)
    kinds = defaultdict(Counter)
    for block in doc.blocks:
        kinds[block.label].update(words(block.text or ""))

    def of(*names):
        return Counter(w for b in gold if b["category_type"] in names for w in words(_omni_text(b)))

    chunk_words = [Counter(words(c.content)) for c in doc.chunks]
    paragraphs = [Counter(words(_omni_text(b))) for b in body if b["category_type"] in ("text_block", "list_group")]
    paragraphs = [p for p in paragraphs if sum(p.values()) >= 20]
    whole = [
        any(sum((p & c).values()) >= 0.8 * sum(p.values()) for c in chunk_words) for p in paragraphs
    ]
    noise = of(*_NOT_CONTENT) - of(*{b["category_type"] for b in body})
    text = [w for b in body for w in words(_omni_text(b))]
    grids = [adjacency(html_grid(b.get("html") or "")) for b in gold if b["category_type"] == "table"]
    found = [adjacency(b.table_data) for b in doc.blocks if b.table_data]
    return {
        "text": similarity(text, words(doc.text)) if text else None,
        "recall": sum((Counter(text) & Counter(words(doc.text))).values()) / len(text) if text else None,
        "headings": f1(of("title"), kinds["header"]),
        "captions": f1(of("figure_caption", "table_caption"), kinds["caption"]),
        "tables": f1(sum(grids, Counter()), sum(found, Counter())),
        "intact": statistics.fmean(whole) if whole else None,
        "furniture_kept": (
            sum((noise & sum(chunk_words, Counter())).values()) / sum(noise.values()) if noise else None
        ),
    }


_LAYOUT_KIND = {"title": "header", "header": "header", "caption": "caption", "table": "table",
                "figure": "figure", "page_header": "furniture", "page_footer": "furniture"}


def layout(item, backend):
    """Each word of the page has a kind in the gold and one in the parse."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "page.pdf").write_bytes(item["pdf"])
        doc = docstruct.parse(f"{tmp}/page.pdf")
        from docstruct.errors import open_pdf

        with open_pdf(f"{tmp}/page.pdf") as pdf:
            page_words = pdf.pages[0].extract_words()

    def kind_at(word, regions):
        x, y = (word["x0"] + word["x1"]) / 2, (word["top"] + word["bottom"]) / 2
        hits = [((b[2] - b[0]) * (b[3] - b[1]), k) for k, b in regions if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(hits)[1] if hits else "none"

    gold = [(_LAYOUT_KIND.get(b["label"], "text"), b["box"]) for b in item["blocks"]]
    got = [
        (b.label, (b.bbox.x0 - 1, b.bbox.y0 - 1, b.bbox.x1 + 1, b.bbox.y1 + 1))
        for b in doc.blocks
    ]
    pairs = Counter((kind_at(w, gold), kind_at(w, got)) for w in page_words)
    out = {}
    for kind in ("text", "header", "caption", "table", "figure", "furniture"):
        true = sum(n for (a, _), n in pairs.items() if a == kind)
        said = sum(n for (_, b), n in pairs.items() if b == kind)
        out[kind] = 2 * pairs[kind, kind] / (true + said) if true else None
    return out


def tables(item, backend):
    # A crop has no margin; a page does.
    picture = Image.open(io.BytesIO(item["image"])).convert("RGB")
    scale = 3
    page = Image.new("RGB", (picture.width * scale + 200, max(picture.height * scale + 200, 1100)), "white")
    page.paste(picture.resize((picture.width * scale, picture.height * scale), Image.LANCZOS), (100, 100))
    out = io.BytesIO()
    page.save(out, "PNG")
    with tempfile.TemporaryDirectory() as tmp:
        page.save(f"{tmp}/t.pdf", "PDF", resolution=72 * scale, quality=95)
        doc = docstruct.parse(f"{tmp}/t.pdf", extraction_backend=cached(backend))
    found = [adjacency(b.table_data) for b in doc.blocks if b.table_data]
    gold = [w for row in item["grid"] for cell in row for w in words(cell)]
    return {
        "cells": f1(adjacency(item["grid"]), sum(found, Counter())),
        "found": float(bool(found)),
        "recall": sum((Counter(set(gold)) & Counter(set(words(doc.text)))).values()) / max(len(set(gold)), 1),
    }


def forms(item, backend):
    """Question and answer pairs: in one chunk, next to each other, and as fields."""
    doc = parse_image(item["image"], backend)
    by_id = {b["id"]: b for b in item["form"]}
    pairs = [
        ("".join(words(by_id[q]["text"])), "".join(words(by_id[a]["text"])))
        for b in item["form"] for q, a in b["linking"]
        if q == b["id"] and by_id[q]["label"] == "question" and by_id[a]["label"] == "answer"
    ]
    pairs = [(q, a) for q, a in pairs if q and a]
    if not pairs:
        return {}
    gold = [w for b in item["form"] for w in words(b["text"])]
    chunks = ["".join(words(c.content)) for c in doc.chunks]
    fields = [("".join(words(f["name"])), "".join(words(f["value"]))) for f in getattr(doc, "fields", [])]

    def matches(pair, found):
        return all(similarity(a, b) >= 0.75 for a, b in zip(pair, found))

    hits = sum(any(matches(p, f) for f in fields) for p in pairs)
    return {
        "recall": sum((Counter(gold) & Counter(words(doc.text))).values()) / len(gold),
        "same_chunk": statistics.fmean(any(q in c and a in c for c in chunks) for q, a in pairs),
        "adjacent": statistics.fmean(any(q + a in c for c in chunks) for q, a in pairs),
        "fields_recall": hits / len(pairs),
        "fields_precision": statistics.fmean(any(matches(p, f) for p in pairs) for f in fields) if fields else None,
    }


def indic(item, backend):
    code = LANGUAGES.get(item["group"])
    if code is None:
        return {}
    doc = parse_image(item["image"], backend, (code,) if code == "en" else (code, "en"))
    gold, got = words(item["text"]), words(doc.text)
    return {
        "characters": similarity(" ".join(gold), " ".join(got)),
        "words": f1(Counter(gold), Counter(got)),
    }


SUITES = {
    "pages": (pages, ["omnidocbench"]),
    "layout": (layout, ["doclaynet"]),
    "tables": (tables, ["fintabnet", "pubtabnet"]),
    "forms": (forms, ["funsd"]),
    "indic": (indic, ["indic_ocr_bench"]),
}


def _run(job):
    suite, item, backend = job
    start = time.perf_counter()
    try:
        scores = SUITES[suite][0](item, backend)
    except docstruct.DocStructError as exc:
        scores = {"error": str(exc)}
    return {"id": item["id"], "group": item["group"], "seconds": time.perf_counter() - start, **scores}


def _mean(rows, key):
    values = [r[key] for r in rows if isinstance(r.get(key), float)]
    return statistics.fmean(values) if values else None


def summary(rows) -> str:
    keys = [k for k in dict.fromkeys(k for r in rows for k in r) if k not in ("id", "group", "error")]
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    lines = ["| group | n | " + " | ".join(keys) + " |", "|---" * (len(keys) + 2) + "|"]
    for name, found in [*sorted(groups.items()), ("**all**", rows)]:
        cells = [_mean(found, k) for k in keys]
        lines.append(f"| {name} | {len(found)} | " + " | ".join("" if v is None else f"{v:.3f}" for v in cells) + " |")
    if errors := [r for r in rows if r.get("error")]:
        lines.append(f"\n{len(errors)} failed, first: {errors[0]['id']}: {errors[0]['error'][:200]}")
    return "\n".join(lines)


def compare(before, after) -> str:
    """Difference per measure with a 95% bootstrap interval over the same samples."""
    old = {r["id"]: r for r in before}
    lines = ["| measure | n | before | after | difference |", "|---|---|---|---|---|"]
    for key in dict.fromkeys(k for r in after for k in r):
        pairs = [(old[r["id"]][key], r[key]) for r in after
                 if r["id"] in old and isinstance(r.get(key), float) and isinstance(old[r["id"]].get(key), float)]
        if not pairs:
            continue
        rng = random.Random(0)
        gaps = [b - a for a, b in pairs]
        means = sorted(statistics.fmean(rng.choices(gaps, k=len(gaps))) for _ in range(1000))
        a, b = (statistics.fmean(p[i] for p in pairs) for i in (0, 1))
        lines.append(f"| {key} | {len(pairs)} | {a:.3f} | {b:.3f} | {b - a:+.3f} [{means[25]:+.3f}, {means[974]:+.3f}] |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", nargs="?", choices=sorted(SUITES))
    ap.add_argument("--limit", type=int, default=3, help="samples per group")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", default="paddleocr")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = ap.parse_args()
    if args.compare:
        print(compare(*(json.loads(Path(p).read_text(encoding="utf-8")) for p in args.compare)))
        return
    items = [i for name in SUITES[args.suite][1] for i in load(name, args.limit, args.seed)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_run, [(args.suite, i, args.backend) for i in items]))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(summary(rows))


if __name__ == "__main__":
    main()
