"""More labelled pages: letters and memos, English magazines and newspapers, receipts, charts, forms.

    python scripts/more_data.py receipts_cord --limit 4      # look at a few
    python scripts/more_data.py --out FOLDER                 # all, with OCR words

Items look like those of scripts/compare_data.py and have a "split": "tune" pages may be looked
at, "hidden" pages only score a finished change. The split is by document, or by page where the
dataset names no document. M6Doc allows no derivatives and ChartQA is under the GPL: keep the
pages out of the repository and of public artifacts.
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import re
import tempfile
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from compare_data import pdf_of, picture, rank

REPOS = {
    "d4la": ("juliozhao/D4LA", "67028e6dece481761a6070b3f78e66f2c858bea1"),
    "m6doc": ("juliozhao/M6Doc", "56a9cf71ce19b658eae9c800d2cc54aab173de91"),
    "cord": ("naver-clova-ix/cord-v2", "7f0115a4b758"),
    "sroie": ("jsdnrs/ICDAR2019-SROIE", None),
    "chartqa": ("ahmed-masry/ChartQA", None),
    "plotqa": ("achang/plot_qa", "e9da2cdb45c6"),
}
XFUND = "https://github.com/doc-analysis/XFUND/releases/download/v1.0/"
D4LA = ("DocTitle ParaTitle ParaText ListText RegionTitle Date LetterHead LetterDear LetterSign Question OtherText "
        "RegionKV Regionlist Abstract Author TableName Table Figure FigureName Equation Reference Footer PageHeader "
        "PageFooter Number Catalog PageNumber").split()
D4LA_TYPES = ("budget email form invoice letter memo news_article presentation resume scientific_publication "
              "scientific_report specification").split()
KIND = {
    "DocTitle": "heading", "ParaTitle": "heading", "RegionTitle": "heading", "TableName": "caption",
    "FigureName": "caption", "Table": "table", "Figure": "figure", "Equation": "formula",
    "PageHeader": "furniture", "PageFooter": "furniture", "Number": "furniture", "PageNumber": "furniture",
    # M6Doc
    "headline": "heading", "subhead": "heading", "title": "heading", "section title": "heading", "caption": "caption",
    "table caption": "caption", "table": "table", "figure": "figure", "mugshot": "figure", "advertisement": "figure",
    "page number": "furniture", "footer": "furniture", "header": "furniture", "folio": "furniture", "section": "furniture",
}


def files_of(name):
    from huggingface_hub import HfApi, HfFileSystem

    repo, revision = REPOS[name]
    info = HfApi().dataset_info(repo)
    revision = next(c.commit_id for c in HfApi().list_repo_commits(repo, repo_type="dataset")
                    if c.commit_id.startswith(revision)) if revision else info.sha
    fs, base = HfFileSystem(), f"datasets/{repo}@{revision}/"
    return base, fs, (lambda path: fs.open(base + path, block_size=2**21)), \
        (lambda: HfApi().list_repo_files(repo, repo_type="dataset", revision=revision))


def single(name, path):
    """One small file. HfFileSystem lists the whole folder first, which takes minutes in D4LA."""
    from huggingface_hub import hf_hub_download

    repo, revision = REPOS[name]
    return Path(hf_hub_download(repo, path, repo_type="dataset", revision=revision)).read_bytes()


def chosen(names, limit):
    return sorted(names, key=rank)[:limit]


def item(suite, name, group, images, doc=None, **gold):
    doc = doc or name
    return {"suite": suite, "id": f"{suite}/{name}", "group": group, "doc": doc, "pdf": pdf_of(images),
            "split": "tune" if int(rank(doc)[:8], 16) % 2 else "hidden", **gold}


def parallel(work, names):
    with ThreadPoolExecutor(8) as pool:
        yield from pool.map(work, names)


def d4la(limit):
    _, _, _, listed = files_of("d4la")
    groups = defaultdict(list)
    for f in listed():
        if f.startswith("images/") and f.endswith(".png"):
            groups[next(t for t in D4LA_TYPES if Path(f).stem.startswith(t + "_"))].append(f)

    def one(job):
        group, f = job
        regions = []
        for line in single("d4la", "labels/" + f.removeprefix("images/")[:-4] + ".txt").decode().splitlines():
            label, *v = line.split()
            v = [float(x) for x in v]
            regions.append((KIND.get(D4LA[int(label)], "text"), [min(v[::2]), min(v[1::2]), max(v[::2]), max(v[1::2])]))
        return item("d4la", Path(f).stem, group, [picture(single("d4la", f))], regions=regions)
    yield from parallel(one, [(g, f) for g in D4LA_TYPES for f in chosen(groups[g], limit)])


def m6doc(limit):
    _, _, opened, listed = files_of("m6doc")
    archive = zipfile.ZipFile(opened("M6Doc_annotations.zip"))
    at = {Path(f).name: f for f in listed() if f.endswith(".jpg")}
    for part, prefix, group in (("test_magazine_600", "0301", "magazine"), ("test_newspaper_300", "0202", "newspaper")):
        data = json.loads(archive.read(f"share/zhaozhiyuan/M6Doc/annotations/{part}.json"))
        names = {c["id"]: c["name"] for c in data["categories"]}
        boxes = defaultdict(list)
        for a in data["annotations"]:
            boxes[a["image_id"]].append(a)
        images = {i["file_name"]: i for i in data["images"] if i["file_name"].startswith(prefix)}

        def one(f):
            w, h = images[f]["width"], images[f]["height"]
            regions = [(KIND.get(names[a["category_id"]], "text"),
                        [a["bbox"][0] / w, a["bbox"][1] / h, (a["bbox"][0] + a["bbox"][2]) / w, (a["bbox"][1] + a["bbox"][3]) / h])
                       for a in boxes[images[f]["id"]]]
            stem = Path(f).stem  # prefix_issue_page
            return item("m6doc", stem, group, [picture(single("m6doc", at[f]))],
                        stem.rsplit("_", 1)[0] if group == "magazine" else stem[:-2], regions=regions)
        yield from parallel(one, chosen(images, limit * (2 if group == "magazine" else 1)))


def _rows(name, path, columns, limit):
    import pyarrow.parquet as pq

    _, _, opened, _ = files_of(name)
    table = pq.ParquetFile(opened(path))
    batch = table.read_row_group(0, columns=columns)
    for n in chosen([str(i) for i in range(batch.num_rows)], limit):
        yield n, batch.slice(int(n), 1).to_pylist()[0]


def receipts_cord(limit):
    for n, row in _rows("cord", "data/test-00000-of-00001-9c204eb3f4e11791.parquet", ["image", "ground_truth"], limit):
        gold = json.loads(row["ground_truth"])
        parse = gold["gt_parse"]
        menu = parse.get("menu") or []
        text = lambda v: " ".join(v) if isinstance(v, list) else str(v or "")
        pairs = [(text(m.get("nm")), text(m.get("price"))) for m in (menu if isinstance(menu, list) else [menu]) if isinstance(m, dict)]
        total = parse.get("total")
        fields = {"total": text(total.get("total_price"))} if isinstance(total, dict) else {}
        yield item("receipts_cord", n, "receipt", [picture(row["image"]["bytes"])], pairs=[p for p in pairs if all(p)],
                   fields={k: v for k, v in fields.items() if v},
                   text=" ".join(w["text"] for line in gold["valid_line"] for w in line["words"]))


def receipts_sroie(limit):
    for _, row in _rows("sroie", "data/test-00000-of-00001.parquet", None, limit):
        yield item("receipts_sroie", row["key"], "receipt", [picture(row["image"]["bytes"])], pairs=[],
                   fields={k: v for k, v in row["entities"].items() if v}, text=" ".join(row["words"]))


def charts_chartqa(limit):
    import csv

    _, _, opened, _ = files_of("chartqa")
    archive = zipfile.ZipFile(opened("ChartQA Dataset.zip"))
    base = "ChartQA Dataset/test/"
    names = [Path(n).stem for n in archive.namelist() if n.startswith(base + "annotations/") and n.endswith(".json")]
    made = 0
    for name in chosen(names, None):  # a zip is read by one thread
        if made == limit:
            break
        info = json.loads(archive.read(f"{base}annotations/{name}.json")).get("general_figure_info")
        if not info:  # some charts have no labels
            continue
        made += 1
        # x_axis is the axis of the categories, also where the bars lie flat. Years come as 1965.0.
        labels = [int(v) if isinstance(v, float) and v.is_integer() else v
                  for v in (info.get("x_axis") or {}).get("major_labels", {}).get("values", [])]
        labels += [(i.get("label") or {}).get("text", "") for i in (info.get("legend") or {}).get("items", [])]
        rows = list(csv.reader(io.StringIO(archive.read(f"{base}tables/{name}.csv").decode("utf-8", "replace"))))
        yield item("charts_chartqa", name, "chart", [picture(archive.read(f"{base}png/{name}.png"))],
                   title=(info.get("title") or {}).get("text") or "", labels=[str(v) for v in labels if str(v).strip()], rows=rows)


def plotqa_labels(text):
    """The categories, and the series where a legend names them. Bars that lie flat have the values on x."""
    def values(tag):
        return [part.split("<sep/>") for part in re.findall(rf"<{tag}>(.*?)</{tag}>", text)]
    axes = [values("s_x"), values("s_y")]
    categories = min(axes, key=lambda axis: sum("." in v for part in axis for v in part))
    series = values("s_labels")
    found = [v for part in categories + (series if len(series) > 1 else []) for v in part]
    return list(dict.fromkeys(v for v in found if v.strip()))


def charts_plotqa(limit):
    for n, row in _rows("plotqa", "data/test-00000-of-00003-bce20d6f9e9401f1.parquet", ["image", "text"], limit):
        yield item("charts_plotqa", n, "chart", [picture(row["image"]["bytes"])], title="", labels=plotqa_labels(row["text"]), rows=[])


def forms_xfund(limit):
    for language in ("de", "es", "fr", "it", "pt", "zh"):
        def get(name):
            request = urllib.request.Request(XFUND + name, headers={"User-Agent": "python"})
            return urllib.request.urlopen(request, timeout=300).read()
        documents = {d["id"]: d for d in json.loads(get(f"{language}.val.json"))["documents"]}
        archive = zipfile.ZipFile(io.BytesIO(get(f"{language}.val.zip")))
        images = {Path(n).name: n for n in archive.namelist()}
        for name in chosen(documents, limit):
            d = documents[name]
            yield item("forms_xfund", name, language, [picture(archive.read(images[Path(d["img"]["fname"]).name]))],
                       form=d["document"], language=language)


SUITES = {"d4la": (d4la, 20), "m6doc": (m6doc, 60), "receipts_cord": (receipts_cord, 100), "receipts_sroie": (receipts_sroie, 100),
          "charts_chartqa": (charts_chartqa, 160), "charts_plotqa": (charts_plotqa, 80), "forms_xfund": (forms_xfund, 20)}


def read(entry):
    """The item with its OCR words, and the text of its labelled regions made of those words."""
    import docstruct
    from docstruct.ocr import get_backend
    from docstruct.utils.geometry import turn_back

    calls = []

    def backend(image, languages):
        calls.append((image.size, get_backend("paddleocr")(image, languages)))
        return calls[-1][1]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp, "p.pdf")
        path.write_bytes(entry["pdf"])
        try:
            doc = docstruct.parse(str(path), extraction_backend=backend, languages=[entry.get("language", "en")])
        except Exception as exc:
            return {**entry, "words": [], "error": f"{type(exc).__name__}: {exc}"[:300]}
    entry = {**entry, "words": [[asdict(w) for w in words] for _, words in calls]}
    if "regions" in entry and calls:
        (width, height), words = calls[0]
        skew = (doc.diagnostics.get("ocr") or {}).get("0", {}).get("skew", 0.0)
        page = type("Page", (), {"page_width": width, "page_height": height})
        texts = [[] for _ in entry["regions"]]
        for w in words:
            x0, y0, x1, y1 = turn_back([w.x0, w.top, w.x1, w.bottom], skew, page)
            x, y = (x0 + x1) / 2 / width, (y0 + y1) / 2 / height
            inside = [n for n, (_, b) in enumerate(entry["regions"]) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
            if inside:
                area = lambda n: (entry["regions"][n][1][2] - entry["regions"][n][1][0]) * (entry["regions"][n][1][3] - entry["regions"][n][1][1])
                texts[min(inside, key=area)].append(w.text)
        entry["blocks"] = [{"kind": kind, "text": " ".join(t), "order": None, "html": ""} for (kind, _), t in zip(entry["regions"], texts)]
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suites", nargs="*", default=[], choices=[*SUITES, []])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    from multiprocessing import get_context

    for suite in args.suites or SUITES:
        loader, usual = SUITES[suite]
        try:
            items = list(loader(args.limit or usual))
        except Exception as exc:
            print(suite, "FAILED", type(exc).__name__, str(exc)[:300], flush=True)
            continue
        print(suite, len(items), "pages", sum(i["split"] == "hidden" for i in items), "hidden",
              {k: str(v)[:160] for k, v in items[0].items() if k != "pdf"}, flush=True)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            with get_context("spawn").Pool(args.workers) as pool:  # the readers above leave threads behind
                items = pool.map(read, items, chunksize=1)
            print(suite, "read,", sum("error" in i for i in items), "errors", [i["error"] for i in items if "error" in i][:1], flush=True)
            for split in ("tune", "hidden"):
                (args.out / f"{suite}_{split}.pickle").write_bytes(pickle.dumps([i for i in items if i["split"] == split]))


if __name__ == "__main__":
    main()
