"""How much of a digital PDF survives being printed and scanned.

The digital parse is the reference, so no annotation is needed: every page is drawn as a
picture, turned, blurred and given noise and JPEG artefacts, then parsed through an OCR
backend and compared.

    python scripts/score_scans.py --backend paddleocr --pages 2 data/ohrbench/a.pdf ...

word_recall / word_precision   multiset of the words of the page
order                          share of neighbouring 3-word runs kept as neighbours
headings                       F1 over heading text
tables                         F1 over the words inside table blocks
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
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pypdfium2
from PIL import Image, ImageFilter

import docstruct
from ocr_cache import cached


def scan(image: Image.Image, seed: int, skew: float, noise: float) -> Image.Image:
    rng = np.random.default_rng(seed)
    angle = random.Random(seed).uniform(-skew, skew)
    image = image.convert("L").rotate(angle, Image.BICUBIC, fillcolor=255)
    image = image.filter(ImageFilter.GaussianBlur(0.6))
    pixels = np.asarray(image, dtype=float) * 0.92 + rng.normal(0, noise, (image.height, image.width))
    out = io.BytesIO()
    Image.fromarray(pixels.clip(0, 255).astype("uint8")).save(out, "JPEG", quality=60)
    return Image.open(out)


def make_scan(pdf: str, pages: list[int], out: str, dpi=200, skew=2.0, noise=8.0) -> None:
    with pypdfium2.PdfDocument(pdf) as doc:
        images = [scan(doc[n].render(scale=dpi / 72).to_pil(), n, skew, noise) for n in pages]
    images[0].save(out, "PDF", save_all=True, append_images=images[1:], resolution=dpi)


def keep_pages(pdf: str, pages: list[int], out: str) -> None:
    with pypdfium2.PdfDocument(pdf) as doc, pypdfium2.PdfDocument.new() as new:
        new.import_pages(doc, pages)
        new.save(out)


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.lower())


def f1(a: Counter, b: Counter) -> float:
    total = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / total if total else 1.0


def of_label(doc, label) -> Counter:
    return Counter(w for b in doc.blocks if b.label == label for w in words(b.text or ""))


def compare(gold, got) -> dict:
    a, b = words(gold.text), words(got.text)
    ca, cb = Counter(a), Counter(b)
    hit = sum((ca & cb).values())
    runs = [set(zip(x, x[1:], x[2:])) for x in (a, b)]
    return {
        "word_recall": hit / max(len(a), 1),
        "word_precision": hit / max(len(b), 1),
        "order": len(runs[0] & runs[1]) / max(len(runs[0]), 1),
        "headings": f1(of_label(gold, "header"), of_label(got, "header")),
        "tables": f1(of_label(gold, "table"), of_label(got, "table")),
    }


def one(job) -> dict:
    pdf, backend, languages, n_pages, skew, noise, seed = job
    with pypdfium2.PdfDocument(pdf) as doc:
        total = len(doc)
    pages = sorted(random.Random(f"{seed}{Path(pdf).name}").sample(range(total), min(n_pages, total)))
    with tempfile.TemporaryDirectory() as tmp:
        native, scanned = f"{tmp}/native.pdf", f"{tmp}/scan.pdf"
        keep_pages(pdf, pages, native)
        make_scan(pdf, pages, scanned, skew=skew, noise=noise)
        gold = docstruct.parse(native)
        start = time.perf_counter()
        got = docstruct.parse(scanned, extraction_backend=cached(backend), languages=languages)
        seconds = (time.perf_counter() - start) / len(pages)
    return {"pdf": Path(pdf).name, "pages": pages, "seconds_per_page": seconds, **compare(gold, got),
            "ocr": got.diagnostics.get("ocr")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdfs", nargs="+")
    ap.add_argument("--backend", default="paddleocr")
    ap.add_argument("--languages", default="en")
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--skew", type=float, default=2.0)
    ap.add_argument("--noise", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out")
    args = ap.parse_args()
    jobs = [(p, args.backend, tuple(args.languages.split(",")), args.pages, args.skew, args.noise, args.seed)
            for p in args.pdfs]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one, jobs))
    keys = ("word_recall", "word_precision", "order", "headings", "tables", "seconds_per_page")
    for row in rows:
        print(row["pdf"][:44].ljust(45), *(f"{row[k]:.3f}" for k in keys))
    print("mean".ljust(45), *(f"{statistics.fmean(r[k] for r in rows):.3f}" for k in keys), "|", *keys)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
