"""Held-out pages for scripts/compare.py. None was used while DocStruct was tuned.

Every page that scripts/score_types.py could have drawn is left out, and where a dataset
names the source document, so is every other page of that document.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import random
import re
import tempfile
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import corpora

SEED = "heldout-1"
PAGES_PER_DOCUMENT = 6
OLMOCR = "54a96a6fb6a2bd3b297e59869491db4d3625b711"
INDIC = {
    "Hindi": "hi", "Tamil": "ta", "Telugu": "te", "English": "en", "Marathi": "mr", "Nepali": "ne",
    "Sanskrit": "sa", "Bengali": "bn", "Gujarati": "gu", "Kannada": "kn", "Malayalam": "ml",
    "Odia": "or", "Punjabi": "pa", "Assamese": "as", "Urdu": "ur",
}


def rank(name: str) -> str:
    return hashlib.sha256(f"{SEED}{name}".encode()).hexdigest()


def first(items, n, key):
    return sorted(items, key=lambda i: rank(key(i)))[:n]


def pdf_of(images, dpi=None) -> bytes:
    images = [i.convert("RGB") for i in images]
    out = io.BytesIO()
    images[0].save(out, "PDF", resolution=dpi or max(images[0].size) / 11.7, quality=95,
                   save_all=True, append_images=images[1:])
    return out.getvalue()


def picture(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def degrade(image: Image.Image, seed: str) -> Image.Image:
    """A photocopy: up to two degrees askew, soft, noisy, JPEG."""
    n = int(rank(seed)[:8], 16)
    rng = np.random.default_rng(n)
    image = image.convert("L").rotate(random.Random(n).uniform(-2, 2), Image.BICUBIC, fillcolor=255)
    image = image.filter(ImageFilter.GaussianBlur(0.6))
    pixels = np.asarray(image, dtype=float) * 0.92 + rng.normal(0, 8, (image.height, image.width))
    out = io.BytesIO()
    Image.fromarray(pixels.clip(0, 255).astype("uint8")).save(out, "JPEG", quality=60)
    return Image.open(out).convert("RGB")


# --- OmniDocBench: scans, magazines, slides, mixed ----------------------------

FURNITURE = {"header", "footer", "page_number"}
SKIP = {"figure", "equation_caption", "abandon"}


def _omni(groups: dict[str, int], suite: str, spoil=False, after: dict[str, int] | None = None):
    from huggingface_hub import hf_hub_download

    entry = corpora.REGISTRY["omnidocbench"]

    def fetch(name):
        return Path(hf_hub_download(entry["repo"], name, repo_type="dataset", revision=entry["revision"])).read_bytes()

    def doc_of(name):
        return re.sub(r"(\.pdf|_page)?_\d+$", "", Path(name).stem)

    pages = json.loads(fetch("OmniDocBench.json"))
    by_group = defaultdict(dict)
    for page in pages:
        info = page["page_info"]
        # Some pages called English hold Chinese text.
        chinese = any(re.search("[\u3400-\u9fff]", b.get("text") or "") for b in page["layout_dets"])
        if info["page_attribute"]["language"] == "english" and not chinese:
            by_group[info["page_attribute"]["data_source"]][info["image_path"]] = page
    chosen = []
    for group, n in groups.items():
        names = sorted(by_group[group])
        seen = {doc_of(names[i]) for i in corpora.pick([(group, x) for x in names], 20, 0)}
        start = (after or {}).get(group, 0)
        chosen += [(group, x) for x in first([x for x in names if doc_of(x) not in seen], start + n, str)[start:]]
    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(lambda c: fetch("images/" + c[1]), chosen))
    for (group, name), data in zip(chosen, images):
        blocks = []
        for b in by_group[group][name]["layout_dets"]:
            kind = b["category_type"]
            if b.get("ignore") or "mask" in kind or kind in SKIP:
                continue
            blocks.append({
                "kind": {"title": "heading", "table": "table", "figure_caption": "caption",
                         "table_caption": "caption", "equation_isolated": "formula",
                         "equation_semantic": "formula"}.get(kind, "furniture" if kind in FURNITURE else "text"),
                "order": b.get("order"), "html": b.get("html") or "",
                "text": re.sub(r"\$[^$]*\$", " ", b.get("text") or ""),
            })
        image = picture(data)
        yield {"suite": suite, "id": f"{suite}/{name}", "group": group, "doc": doc_of(name),
               "pdf": pdf_of([degrade(image, name) if spoil else image]), "blocks": blocks}


def scans_made(limit):
    return _omni({"academic_literature": limit, "book": limit}, "scans_made", spoil=True)


def magazines(limit):
    return _omni({"magazine": limit, "newspaper": limit}, "magazines")


def slides(limit):
    return _omni({"PPT2PDF": limit * 2}, "slides")


def mixed(limit):
    used = SUITES["scans_made"][1]  # those pages are the first of the same ranking
    n = limit // 2
    return _omni({"academic_literature": n, "book": n, "colorful_textbook": n, "exam_paper": n}, "mixed",
                 after={"academic_literature": used, "book": used})


# --- olmOCR-bench: real scans and tables, tests checked by people -------------

def _olmocr(name, suite, kinds, limit):
    base = f"https://huggingface.co/datasets/allenai/olmOCR-bench/resolve/{OLMOCR}/bench_data"

    def get(path):
        with urllib.request.urlopen(f"{base}/{path}", timeout=120) as reply:
            return reply.read()

    tests = defaultdict(list)
    for line in get(f"{name}.jsonl").decode("utf-8").splitlines():
        if line.strip() and (test := json.loads(line))["type"] in kinds:
            tests[test["pdf"]].append(test)
    names = first(sorted(tests), limit, str)
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(lambda n: get("pdfs/" + urllib.parse.quote(n)), names))
    for path, data in zip(names, files):
        yield {"suite": suite, "id": f"{suite}/{path}", "group": name, "pdf": data, "tests": tests[path],
               "doc": re.sub(r"(_pg?\d+|_page_\d+.*)$", "", Path(path).stem)}


def scans_real(limit):
    return _olmocr("old_scans", "scans_real", {"present", "order"}, limit * 4)


def tables_real(limit):
    return _olmocr("table_tests", "tables_real", {"table"}, limit * 4)


# --- Table crops --------------------------------------------------------------

def _table_html(tags, cells) -> str:
    texts = iter(re.sub(r"<[^>]*>", "", "".join(c["tokens"])).strip() for c in cells)
    # Tags come as "<td>", "</td>" or in pieces: "<td", ' colspan="2"', ">", "</td>".
    return "<table>" + re.sub(
        r"(<t[dh]\b[^>]*>)", lambda m: m.group(1) + html.escape(html.unescape(next(texts, ""))), "".join(tags)
    ) + "</table>"


def tables_crops(limit):
    for name in ("fintabnet", "pubtabnet"):
        entry = corpora.REGISTRY[name]

        def key(row):
            spans = any("span=" in tag for tag in row["html"])
            return ("merged cells" if spans else "plain grid", row["filename"])

        for group, ident, row in _rows(entry, ["filename", "html"], key, ["html", "cells", "image"], 40, limit):
            crop = picture(row["image"]["bytes"])
            scale = 3
            page = Image.new("RGB", (crop.width * scale + 200, max(crop.height * scale + 200, 1100)), "white")
            page.paste(crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS), (100, 100))
            yield {"suite": "tables_crops", "id": f"tables_crops/{name}/{ident}", "group": group,
                   "doc": re.split(r"_\d+(_\d+)?\.png|_page_", ident)[0], "pdf": pdf_of([page], 72 * scale),
                   "html": _table_html(row["html"], [c for line in row["cells"] for c in line])}


def _rows(entry, key_columns, key, columns, used, limit, keep=lambda row: True, doc=None):
    """Like corpora._parquet_rows, over the rows it never drew."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{entry['repo']}@{entry['revision']}/{entry['files']}"))

    def look(name):
        table = pq.ParquetFile(fs.open(name, block_size=2**22))
        return [(key(row), keep(row), (name, g, n), doc and doc(row)) for g in range(table.num_row_groups)
                for n, row in enumerate(table.read_row_group(g, columns=key_columns).to_pylist())]

    with ThreadPoolExecutor(8) as pool:
        rows = [r for part in pool.map(look, files) for r in part]
    old = set(corpora.pick([r[0] for r in rows], used, 0)) if used else set()
    groups = defaultdict(list)
    for i, ((group, ident), ok, where, source) in enumerate(rows):
        if ok and i not in old:
            groups[group].append((ident, where, source))
    wanted = defaultdict(list)
    for group, found in groups.items():
        per_doc = Counter()
        chosen = 0
        for ident, (name, g, n), source in first(found, None, lambda f: f[0]):
            per_doc[source] += 1
            if chosen < limit and (source is None or per_doc[source] <= PAGES_PER_DOCUMENT):
                wanted[name, g].append((group, ident, n))
                chosen += 1

    def read(place):
        name, g = place
        data = pq.ParquetFile(fs.open(name, block_size=2**22)).read_row_group(g, columns=columns)
        return [(group, ident, data.slice(n, 1).to_pylist()[0]) for group, ident, n in wanted[place]]

    with ThreadPoolExecutor(4) as pool:
        for part in pool.map(read, sorted(wanted)):
            yield from part


# --- DocLayNet: manuals and pages with figures, digital ------------------------

def _doclaynet(suite, categories, limit, keep, files):
    import pypdfium2

    # Tuning used the test split; no document is in two splits.
    entry = {**corpora.REGISTRY["doclaynet"], "files": files}
    rows = _rows(
        entry, ["metadata", "category_id"],
        lambda r: (r["metadata"]["doc_category"], r["metadata"]["page_hash"]),
        ["metadata", "pdf", "bboxes", "category_id"], 0, limit,
        lambda r: r["metadata"]["doc_category"] in categories and keep(r),
        lambda r: r["metadata"]["original_filename"],
    )
    for group, ident, row in rows:
        meta = row["metadata"]
        sx = meta["original_width"] / meta["coco_width"]
        sy = meta["original_height"] / meta["coco_height"]
        blocks = []
        with pypdfium2.PdfDocument(row["pdf"]) as pdf:
            page = pdf[0]
            text = page.get_textpage()
            height = page.get_height()
            for c, (x, y, w, h) in zip(row["category_id"], row["bboxes"]):
                label = corpora.DOCLAYNET_LABELS[c - 1]
                blocks.append({
                    "kind": {"title": "heading", "header": "heading", "page_header": "furniture",
                             "page_footer": "furniture", "list": "text", "footnote": "text"}.get(label, label),
                    "text": text.get_text_bounded(x * sx - 1, height - (y + h) * sy - 1, (x + w) * sx + 1, height - y * sy + 1),
                    "order": None, "html": "",
                })
        yield {"suite": suite, "id": f"{suite}/{ident}", "group": group, "doc": meta["original_filename"],
               "pdf": row["pdf"], "blocks": blocks}


def manuals(limit):
    heading = {corpora.DOCLAYNET_LABELS.index(k) + 1 for k in ("header", "title")}
    # Two manuals are in the validation split. The training split has more, but the layout models
    # of Docling and unstructured were trained on it.
    return _doclaynet("manuals", {"manuals"}, limit * 3, lambda r: heading & set(r["category_id"]),
                      "data/train-0005*.parquet")


def figures(limit):
    need = {corpora.DOCLAYNET_LABELS.index(k) + 1 for k in ("caption", "figure")}
    return _doclaynet("figures", {"financial_reports", "scientific_articles"}, limit,
                      lambda r: need <= set(r["category_id"]), "data/validation-*.parquet")


# --- Forms and Indian languages -----------------------------------------------

def forms(limit):
    import zipfile

    entry = corpora.REGISTRY["funsd"]
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "python"})
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(request, timeout=120).read()))
    names = sorted(n for n in archive.namelist()
                   if n.startswith("dataset/") and "/annotations/" in n and n.endswith(".json"))
    keys = [("train" if "training" in n else "test", Path(n).stem) for n in names]
    old = set(corpora.pick(keys, 40, 0))
    for i in first([i for i in range(len(names)) if i not in old], limit * 4, lambda i: names[i]):
        image = names[i].replace("/annotations/", "/images/").replace(".json", ".png")
        yield {"suite": "forms", "id": f"forms/{keys[i][1]}", "group": keys[i][0], "doc": keys[i][1],
               "pdf": pdf_of([picture(archive.read(image))]), "form": json.loads(archive.read(names[i]))["form"]}


def indic(limit):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    entry = corpora.REGISTRY["indic_ocr_bench"]
    fs = HfFileSystem()
    seen = set()
    for name in fs.glob(f"datasets/{entry['repo']}@{entry['revision']}/{entry['files']}"):
        seen |= set(pq.ParquetFile(fs.open(name)).read(columns=["image_name"])["image_name"].to_pylist())
    rows = _rows(
        {**entry, "files": "test/*.parquet"}, ["language", "image_name"],
        lambda r: (r["language"], r["image_name"]), ["image", "gt"], 0, limit,
        lambda r: r["language"] in INDIC and r["image_name"] not in seen,
    )
    for group, ident, row in rows:
        crop = picture(row["image"]["bytes"])
        # A block on a white page, so that no tool takes its edge for the edge of the paper.
        page = Image.new("RGB", (crop.width + 200, crop.height + 200), "white")
        page.paste(crop, (100, 100))
        yield {"suite": "indic", "id": f"indic/{ident}", "group": group, "doc": ident,
               "language": INDIC[group], "pdf": pdf_of([page], 200), "text": row["gt"]}


# --- Generated PDFs, for what no labelled dataset covers -------------------------

def _new_pdf():
    import pymupdf

    return pymupdf.open()


def _word(rng):
    return "".join(rng.choice(c) for c in ("bdfgklmnprst", "aeiou", "lmnrst", "aeiou", "dklmnrt"))


def _made(suite, limit, draw):
    for n in range(limit * 4):
        rng = random.Random(f"{SEED}{suite}{n}")
        pdf = _new_pdf()
        gold = draw(pdf, rng, n)
        yield {"suite": suite, "id": f"{suite}/{n:02}", "group": "made", "doc": str(n), "pdf": pdf.tobytes(), "made": gold}


def made_tables(limit):
    """One table over two to four pages, with a two-level head, a caption and a footnote."""
    def draw(pdf, rng, n):
        ruled, repeat = n % 2 == 0, n % 4 < 2
        heads = [_word(rng).title() for _ in range(5)]
        years = ("2023", "2024")
        rows = [[f"{_word(rng).title()} {_word(rng)}"] + [f"{rng.randint(100, 9999):,}" for _ in range(4)]
                for _ in range(rng.randint(60, 130))]
        xs = [72, 230, 310, 390, 470, 540]
        page, y = None, 1e9

        def line(cells, bold=False):
            nonlocal y
            for x, cell in zip(xs, cells):
                page.insert_text((x + 3, y + 11), cell, fontsize=9, fontname="hebo" if bold else "helv")
            if ruled:
                for a, b in zip(xs, xs[1:]):
                    page.draw_rect((a, y, b, y + 15), width=0.5)
            y += 15

        def head():
            nonlocal y
            page.insert_text((xs[1] + 60, y + 11), years[0], fontsize=9, fontname="hebo")
            page.insert_text((xs[3] + 60, y + 11), years[1], fontsize=9, fontname="hebo")
            if ruled:
                for a, b in ((0, 1), (1, 3), (3, 5)):
                    page.draw_rect((xs[a], y, xs[b], y + 15), width=0.5)
            y += 15
            line(heads, True)

        for i, row in enumerate(rows):
            if y > 740:
                page, y = pdf.new_page(), 72
                if i == 0:
                    page.insert_text((72, 60), f"Table 1: {_word(rng).title()} by region and year", fontsize=10)
                if i == 0 or repeat:
                    head()
            line(row)
        page.insert_text((72, y + 12), "* Figures are restated.", fontsize=7)
        return {"heads": heads, "rows": [r[0] for r in rows]}
    return _made("made_tables", limit, draw)


def made_manuals(limit):
    """Numbered steps; some have a warning printed before them."""
    def draw(pdf, rng, n):
        page, y, pairs = pdf.new_page(), 72, []

        def put(text, size=10, font="helv", x=72):
            nonlocal page, y
            if y > 740:
                page, y = pdf.new_page(), 72
            page.insert_text((x, y), text, fontsize=size, fontname=font)
            y += size * 1.5

        for section in range(4):
            put(f"{section + 1}. {_word(rng).title()} the {_word(rng)}", 15, "hebo")
            y += 4
            for step in range(1, 7):
                name = f"{_word(rng)} {_word(rng)}"
                if rng.random() < 0.35:
                    danger = f"{_word(rng)} {_word(rng)}"
                    put(f"{rng.choice(['WARNING', 'CAUTION'])}: Keep the {danger} away from water.", 10, "hebo", 90)
                    pairs.append((danger, name))
                put(f"{step}. Turn the {name} until it stops, then let go of it.", x=90)
                put("The light goes on when the part is in place. Wait for ten seconds.", x=104)
                y += 4
        return {"pairs": pairs}
    return _made("made_manuals", limit, draw)


def made_forms(limit):
    """A fillable form: text fields and boxes to tick."""
    def draw(pdf, rng, n):
        import pymupdf

        page, fields, ticks = pdf.new_page(), [], []
        page.insert_text((72, 60), "Application form", fontsize=16, fontname="hebo")
        for i in range(8):
            y = 100 + i * 30
            label, value = f"{_word(rng).title()} {_word(rng)}", f"{_word(rng).title()} {rng.randint(10, 999)}"
            page.insert_text((72, y), label, fontsize=10)
            widget = pymupdf.Widget()
            widget.field_type, widget.field_name = pymupdf.PDF_WIDGET_TYPE_TEXT, f"f{i}"
            widget.rect, widget.field_value = pymupdf.Rect(200, y - 12, 420, y + 4), value
            page.add_widget(widget)
            fields.append((label, value))
        for i in range(8):
            y = 380 + i * 24
            label, on = f"{_word(rng).title()} {_word(rng)}", rng.random() < 0.5
            widget = pymupdf.Widget()
            widget.field_type, widget.field_name = pymupdf.PDF_WIDGET_TYPE_CHECKBOX, f"c{i}"
            widget.rect, widget.field_value = pymupdf.Rect(72, y - 10, 84, y + 2), on
            page.add_widget(widget)
            page.insert_text((92, y), label, fontsize=10)
            ticks.append((label, on))
        return {"fields": fields, "ticks": ticks}
    return _made("made_forms", limit, draw)


def made_slides(limit):
    def draw(pdf, rng, n):
        decks = []
        for s in range(8):
            page = pdf.new_page(width=960, height=540)
            title = f"{_word(rng).title()} {_word(rng)} {_word(rng)}"
            page.insert_text((60, 80), title, fontsize=32, fontname="hebo")
            points = [" ".join(_word(rng) for _ in range(rng.randint(5, 10))) for _ in range(rng.randint(3, 6))]
            for i, point in enumerate(points):
                page.insert_text((80, 150 + i * 50), "\u2022 " + point, fontsize=18)
            decks.append([title, *points])
        return {"slides": decks}
    return _made("made_slides", limit, draw)


def made_charts(limit):
    """A drawn bar chart between paragraphs, with axis names, a legend and a caption."""
    def draw(pdf, rng, n):
        page = pdf.new_page()
        prose = " ".join(_word(rng) for _ in range(400)).split()
        for i in range(12):
            page.insert_text((72, 72 + i * 14), " ".join(prose[i * 12:i * 12 + 12]), fontsize=10)
        labels = [_word(rng).title() for _ in range(5)]
        legend, axis = [_word(rng).title() for _ in range(2)], f"{_word(rng).title()} in tonnes"
        page.draw_line((120, 270), (120, 470))
        page.draw_line((120, 470), (500, 470))
        for i, label in enumerate(labels):
            for k, colour in enumerate(((0.2, 0.4, 0.8), (0.9, 0.5, 0.1))):
                height = rng.randint(30, 180)
                page.draw_rect((140 + i * 70 + k * 22, 470 - height, 160 + i * 70 + k * 22, 470), color=colour, fill=colour)
            page.insert_text((142 + i * 70, 484), label, fontsize=8)
        for k, name in enumerate(legend):
            page.draw_rect((420, 262 + k * 14, 428, 270 + k * 14), fill=((0.2, 0.4, 0.8), (0.9, 0.5, 0.1))[k])
            page.insert_text((434, 270 + k * 14), name, fontsize=8)
        page.insert_text((108, 420), axis, fontsize=8, rotate=90)
        caption = f"{_word(rng).title()} {_word(rng)} by {_word(rng)}"
        page.insert_text((120, 506), f"Figure 1: {caption}", fontsize=9)
        for i in range(12, 24):
            page.insert_text((72, 370 + i * 14), " ".join(prose[i * 12:i * 12 + 12]), fontsize=10)
        return {"labels": labels + legend, "axis": axis, "caption": caption}
    return _made("made_charts", limit, draw)


# Samples per group; the loaders multiply it where a suite has one group.
SUITES = {
    "scans_real": (scans_real, 25), "scans_made": (scans_made, 50), "tables_crops": (tables_crops, 40),
    "tables_real": (tables_real, 40), "manuals": (manuals, 34), "forms": (forms, 30), "figures": (figures, 60),
    "magazines": (magazines, 60), "slides": (slides, 50), "mixed": (mixed, 50), "indic": (indic, 40),
    "made_tables": (made_tables, 6), "made_manuals": (made_manuals, 6), "made_forms": (made_forms, 6),
    "made_slides": (made_slides, 6), "made_charts": (made_charts, 6),
}


def load(suite: str, limit: int | None = None) -> list[dict]:
    loader, usual = SUITES[suite]
    return sorted(loader(limit or usual), key=lambda i: rank(i["id"]))


def write(item: dict, folder: str) -> str:
    path = Path(folder, "page.pdf")
    path.write_bytes(item["pdf"])
    return str(path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    items = load(args.suite, args.limit)
    print(args.suite, len(items), "pages,", len({i["doc"] for i in items}), "documents", dict(Counter(i["group"] for i in items)))
    with tempfile.TemporaryDirectory() as tmp:
        write(items[0], tmp)
    print({k: (v if not isinstance(v, bytes) else len(v)) for k, v in items[0].items() if k not in ("blocks", "tests", "form", "html")})
    print(str(items[0].get("blocks") or items[0].get("tests") or items[0].get("form") or items[0].get("html"))[:700])
