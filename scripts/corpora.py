"""Labelled document samples, read from where they are published.

``datasets/registry.json`` names each dataset, its pinned revision and what it covers.
Nothing is downloaded whole: Parquet files are read over HTTP, first the small columns to
choose the sample, then only the row groups that hold it. The sample is kept in
``.cache/corpora``, so a second run needs no network.

    python scripts/corpora.py                          # what there is
    python scripts/corpora.py doclaynet --limit 20     # fetch a sample

    for item in load("omnidocbench", limit=5): ...

``limit`` counts samples per group (document type, language...). An item is a dict with
``id``, ``group``, one of ``image`` / ``pdf`` (bytes), and the gold of its dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pickle
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REGISTRY = json.loads((ROOT / "datasets" / "registry.json").read_text(encoding="utf-8"))
CACHE = ROOT / ".cache" / "corpora"


def pick(keys: list[tuple[str, str]], limit: int, seed: int) -> list[int]:
    """Indices of ``limit`` samples per group. ``keys`` are (group, id) pairs."""
    groups = defaultdict(list)
    for i, (group, name) in enumerate(keys):
        # Ordered by a hash of the id: raising the limit only ever adds samples.
        groups[group].append((hashlib.sha256(f"{seed}{name}".encode()).hexdigest(), i))
    return sorted(i for found in groups.values() for _, i in sorted(found)[:limit])


def _parquet_rows(entry, key_columns, key, columns, limit, seed):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{entry['repo']}@{entry['revision']}/{entry['files']}"))
    where, keys = [], []
    opened = {name: pq.ParquetFile(fs.open(name, block_size=2**22)) for name in files}
    for name, table in opened.items():
        for g in range(table.num_row_groups):
            for n, row in enumerate(table.read_row_group(g, columns=key_columns).to_pylist()):
                keys.append(key(row))
                where.append((name, g, n))
    wanted = defaultdict(list)
    for i in pick(keys, limit, seed):
        if keys[i][0] is not None:
            wanted[where[i][:2]].append((where[i][2], keys[i]))
    for (name, g), rows in wanted.items():
        data = opened[name].read_row_group(g, columns=columns)
        for n, (group, ident) in rows:
            yield group, ident, data.slice(n, 1).to_pylist()[0]


def omnidocbench(entry, limit, seed):
    from concurrent.futures import ThreadPoolExecutor

    from huggingface_hub import hf_hub_download

    def fetch(name):
        return hf_hub_download(entry["repo"], name, repo_type="dataset", revision=entry["revision"])

    pages = json.loads(Path(fetch("OmniDocBench.json")).read_text(encoding="utf-8"))
    keys = [(p["page_info"]["page_attribute"]["data_source"], p["page_info"]["image_path"]) for p in pages]
    english = [p["page_info"]["page_attribute"]["language"] == "english" for p in pages]
    # Two English pages are not a sample of their type.
    rare = {"research_report", "note", "historical_document"}
    keys = [k if ok and k[0] not in rare else ("skip", k[1]) for k, ok in zip(keys, english)]
    chosen = [i for i in pick(keys, limit, seed) if keys[i][0] != "skip"]
    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(lambda i: Path(fetch("images/" + keys[i][1])).read_bytes(), chosen))
    for i, image in zip(chosen, images):
        blocks = [b for b in pages[i]["layout_dets"] if not b.get("ignore")]
        yield {"id": keys[i][1], "group": keys[i][0], "image": image, "blocks": blocks,
               "relations": pages[i]["extra"]["relation"]}


DOCLAYNET_LABELS = ("caption", "footnote", "formula", "list", "page_footer", "page_header",
                    "figure", "header", "table", "text", "title")


def doclaynet(entry, limit, seed):
    rows = _parquet_rows(
        entry, ["metadata"], lambda r: (r["metadata"]["doc_category"], r["metadata"]["page_hash"]),
        ["metadata", "pdf", "bboxes", "category_id"], limit, seed,
    )
    for group, ident, row in rows:
        meta = row["metadata"]
        sx = meta["original_width"] / meta["coco_width"]
        sy = meta["original_height"] / meta["coco_height"]
        yield {
            "id": ident, "group": group, "pdf": row["pdf"],
            "blocks": [
                {"label": DOCLAYNET_LABELS[c - 1], "box": [x * sx, y * sy, (x + w) * sx, (y + h) * sy]}
                for c, (x, y, w, h) in zip(row["category_id"], row["bboxes"])
            ],
        }


def funsd(entry, limit, seed):
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "python"})
    archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(request, timeout=120).read()))
    names = sorted(
        n for n in archive.namelist()
        if n.startswith("dataset/") and "/annotations/" in n and n.endswith(".json")
    )
    keys = [("train" if "training" in n else "test", Path(n).stem) for n in names]
    for i in pick(keys, limit, seed):
        image = names[i].replace("/annotations/", "/images/").replace(".json", ".png")
        yield {"id": keys[i][1], "group": keys[i][0], "image": archive.read(image),
               "form": json.loads(archive.read(names[i]))["form"]}


def _grid(tags: list[str], cells: list) -> list[list[str]]:
    """Rows of cell texts; a cell that spans several places stands in each of them."""
    import re

    texts = iter(re.sub(r"<[^>]*>", "", "".join(c["tokens"])).strip() for c in cells)
    taken: dict[tuple[int, int], str] = {}
    row = -1
    column = 0
    markup = "".join(tags)
    for tag in re.finditer(r"<tr>|<td([^>]*)>|<th([^>]*)>", markup):
        if tag.group(0) == "<tr>":
            row, column = row + 1, 0
            continue
        spans = {k: int(v) for k, v in re.findall(r'(rowspan|colspan)="?(\d+)', tag.group(0))}
        while (row, column) in taken:
            column += 1
        text = next(texts, "")
        for r in range(spans.get("rowspan", 1)):
            for c in range(spans.get("colspan", 1)):
                taken[row + r, column + c] = text
        column += spans.get("colspan", 1)
    width = 1 + max((c for _, c in taken), default=-1)
    return [[taken.get((r, c), "") for c in range(width)] for r in range(row + 1)]


def table_images(entry, limit, seed):
    def key(row):
        spans = any("span=" in tag for tag in row["html"])
        return ("merged cells" if spans else "plain grid", row["filename"])

    for group, ident, row in _parquet_rows(
        entry, ["filename", "html"], key, ["html", "cells", "image"], limit, seed
    ):
        cells = [c for line in row["cells"] for c in line]
        yield {"id": ident, "group": group, "image": row["image"]["bytes"],
               "grid": _grid(row["html"], cells)}


def indic_pages(entry, limit, seed):
    for group, ident, row in _parquet_rows(
        entry, ["language", "image_name"], lambda r: (r["language"], r["image_name"]),
        ["image", "gt"], limit, seed,
    ):
        yield {"id": ident, "group": group, "image": row["image"]["bytes"], "text": row["gt"]}


def load(name: str, limit: int, seed: int = 0) -> list[dict]:
    entry = REGISTRY[name]
    key = hashlib.sha256(json.dumps([entry, limit, seed], sort_keys=True).encode()).hexdigest()[:12]
    path = CACHE / f"{name}-{limit}-{key}.pickle"
    if not path.exists():
        items = sorted(globals()[entry["loader"]](entry, limit, seed), key=lambda i: (i["group"], i["id"]))
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(items))
    return pickle.loads(path.read_bytes())  # written by the line above, never downloaded


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", choices=sorted(REGISTRY))
    ap.add_argument("--limit", type=int, default=5)
    args = ap.parse_args()
    if args.name is None:
        for name, entry in REGISTRY.items():
            print(f"{name:16} {', '.join(entry['covers']):58} {entry['gold']}")
    else:
        items = load(args.name, args.limit)
        counts = defaultdict(int)
        for item in items:
            counts[item["group"]] += 1
        print(len(items), dict(counts))
