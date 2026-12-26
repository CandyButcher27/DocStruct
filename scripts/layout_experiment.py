"""What layout models would add: DocStruct's parse with stored model boxes, scored on labelled pages.

    python scripts/layout_experiment.py BOXES PAGES --items man sci --variants geo relabel:heron:0.5 boxes:pp3:0.5

BOXES is the output folder of scripts/layout_predict.py, PAGES a folder of <name>.pickle items with
their gold. No model runs here. Variants:
- geo              the package as it is
- relabel:M:T      its blocks and order, with the kind that model M gives (boxes of score T or more)
- boxes:M:T        a block for each box of M; words outside every box keep their block.
                   The PP models also give the order.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import statistics
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

KINDS = {
    "header": ["title", "section_header", "doc_title", "paragraph_title", "Title", "Section-header"],
    "caption": ["caption", "figure_title", "Caption"],
    "table": ["table", "document_index", "Table"],
    "figure": ["picture", "image", "chart", "Picture"],
    "furniture": ["page_header", "page_footer", "header", "footer", "number", "Page-header", "Page-footer"],
}
KIND = {name: kind for kind, names in KINDS.items() for name in names}
GIVES_ORDER = ("pp2", "pp3")


def share(a, b):
    """Share of box a that lies in box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def regions(boxes, score, width, height):
    """(kind, box in points) in the model's order; of two boxes on one place the surer stays."""
    found = [(KIND.get(b[0], "text"), b[1], [b[2] * width, b[3] * height, b[4] * width, b[5] * height], n)
             for n, b in enumerate(boxes) if b[1] >= score]
    kept = []
    for f in sorted(found, key=lambda f: -f[1]):
        if not any(share(f[2], k[2]) > 0.8 and share(k[2], f[2]) > 0.8 for k in kept):
            kept.append(f)
    return [(kind, box) for kind, _, box, _ in sorted(kept, key=lambda f: f[3])]


def install(variant, boxes_of_page):
    """Put the variant in place of the detector, in this process."""
    from docstruct import pipeline
    from docstruct.geometry import detector
    from docstruct.schema import BoundingBox, Proposal
    from docstruct.utils.geometry import turn_back

    how, model, score = variant.split(":")
    geometry, mark = pipeline.geometry_detector.detect_page, pipeline.mark_page_furniture
    furniture, skews, read = set(), {}, pipeline.read_page

    def read_page(page, page_num, images):
        done = read(page, page_num, images)
        skews[page_num] = (done or {}).get("skew", 0.0)
        return done

    def key(page_num, box):
        return page_num, round(box.x0, 1), round(box.y0, 1), round(box.x1, 1), round(box.y1, 1)

    def detect(page, page_num):
        found = geometry(page, page_num)
        found_regions = regions(boxes_of_page.get(page_num, []), float(score), page.width, page.height)
        # OCR levels a crooked page; the model saw it as it was.
        sheet = BoundingBox(0, 0, page.width, page.height, page.width, page.height)
        found_regions = [(kind, turn_back(r, -skews.get(page_num, 0.0), sheet)) for kind, r in found_regions]
        flat = [[p.bbox.x0, p.bbox.y0, p.bbox.x1, p.bbox.y1] for p in found]
        if how == "relabel":
            for p, box in zip(found, flat):
                if p.label in ("table", "figure"):
                    continue
                kind, over = max(((k, share(box, r)) for k, r in found_regions if k not in ("figure", "table")),
                                 key=lambda x: x[1], default=("text", 0))
                if over >= 0.5:
                    p.label = "text" if kind == "furniture" else kind
                    if kind == "furniture":
                        furniture.add(key(page_num, p.bbox))
            return found

        words = page.filter(lambda o: o.get("upright", True)).extract_words()
        inside, left = defaultdict(list), defaultdict(list)
        flow = sorted((n for n, p in enumerate(found) if p.reading_order >= 0), key=lambda n: found[n].reading_order)
        place = {}
        area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
        for w in words:
            x, y = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
            hold = lambda b: b[0] <= x <= b[2] and b[1] <= y <= b[3]
            block = min((n for n in range(len(found)) if hold(flat[n])), key=lambda n: area(flat[n]), default=None)
            mine = [n for n, (_, r) in enumerate(found_regions) if hold(r)]
            # All words in a table are the table's; elsewhere the smallest box wins.
            tables = [n for n in mine if found_regions[n][0] == "table"]
            region = min(tables or mine, key=lambda n: area(found_regions[n][1]), default=None)
            w["at"] = flow.index(block) if block in flow else len(flow)
            (left[block] if region is None else inside[region]).append(w)
            if region is not None:
                place.setdefault(block, region)

        out = []

        def add(kind, box, order):
            box = BoundingBox(*box, page.width, page.height)
            if kind == "furniture":
                furniture.add(key(page_num, box))
                kind = "text"
            out.append((order, Proposal(kind, 0.9, box, page_num, f"model_{page_num}_{len(out)}")))

        def around(ws):
            return (min(w["x0"] for w in ws), min(w["top"] for w in ws), max(w["x1"] for w in ws), max(w["bottom"] for w in ws))

        ordered = model in GIVES_ORDER
        for n, (kind, r) in enumerate(found_regions):
            ws = inside.get(n)
            at = statistics.median_low([w["at"] for w in ws]) if ws else 0
            clipped = (max(r[0], 0), max(r[1], 0), min(r[2], page.width), min(r[3], page.height))
            if kind == "figure":
                add("figure", clipped, None)
            elif kind == "table" and ws:
                t = around(ws)
                add("table", (min(t[0], clipped[0]), min(t[1], clipped[1]), max(t[2], clipped[2]), max(t[3], clipped[3])),
                    (n, 0, 0) if ordered else (at, r[1], r[0]))
            elif ws:
                add(kind, around(ws), (n, 0, 0) if ordered else (at, r[1], r[0]))
        for block, ws in left.items():
            box = around(ws)
            if ordered:  # after the box that the geometry reads last before it
                before = [n for n, i in inside.items() if statistics.median_low([w["at"] for w in i]) <= ws[0]["at"]]
                order = (max(before, default=-1), 1 + ws[0]["at"], box[1])
            else:
                order = (ws[0]["at"], box[1], box[0])
            kind = found[block].label if block is not None else "text"
            add(kind if kind in ("header", "caption", "text") else "text", box, order)
        for order, (_, p) in enumerate(sorted((o for o in out if o[0] is not None), key=lambda o: o[0])):
            p.reading_order = order
        return [p for _, p in out]

    def mark_all(blocks, **kwargs):
        for b in (blocks := mark(blocks, **kwargs)):
            if key(b.page_num, b.bbox) in furniture:
                b.label = "furniture"
        return blocks

    pipeline.geometry_detector = type("Detector", (), {"detect_page": staticmethod(detect)})
    pipeline.mark_page_furniture, pipeline.read_page = mark_all, read_page

    def undo():
        pipeline.geometry_detector, pipeline.mark_page_furniture, pipeline.read_page = detector, mark, read
    return undo


def one(job):
    item, variant, boxes = job
    import compare_metrics
    import docstruct
    from compare_tools import element, grid_html
    from docstruct.ocr import Word

    # "onnx" runs the model of the library itself. "lib:heron:0.5" is the library's own way to use a layout model, fed with the stored boxes.
    how = variant.split(":")[0]
    more = {"layout": lambda image, page_num: [b for b in boxes.get(page_num, []) if b[1] >= float(variant.split(":")[2])]} \
        if how == "lib" else {"layout": "heron"} if how == "onnx" else {}
    undo = install(variant, boxes) if how not in ("geo", "lib", "onnx") else lambda: None
    calls = iter(item.get("words") or [])
    kinds = {"header": "heading", "caption": "caption", "table": "table", "furniture": "furniture"}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "p.pdf")
            path.write_bytes(item["pdf"])
            backend = (lambda image, languages: [Word(**w) for w in next(calls, [])]) if "words" in item else None
            doc = docstruct.parse(str(path), extraction_backend=backend, **more)
        elements = [element(kinds.get(b.label, "text"), b.text,
                            grid_html(b.table_data, b.table_spans, b.header_rows) if b.table_data else None)
                    for b in sorted(doc.blocks, key=lambda b: b.reading_order)]
        out = {"elements": elements, "chunks": [c["text"] for c in doc.records()]}
        # Every word of the page, for the check that no variant loses any.
        count = sum(len(compare_metrics.words(e["text"])) for e in elements)
        return {"scores": compare_metrics.score(item, out), "words": count}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}
    finally:
        undo()


def stored(folder, name, model):
    found = defaultdict(dict)
    whole = folder / f"{name}.{model}.jsonl.gz"
    files = [whole] if whole.exists() else sorted(folder.glob(f"{name}-*of*.{model}.jsonl.gz"))
    if not files or (files[0] != whole and len(files) != int(files[0].name.split(".")[0].rsplit("of", 1)[1])):
        raise SystemExit(f"boxes of {model} for {name} are missing or incomplete in {folder}")
    for file in files:
        with gzip.open(file, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    page = json.loads(line)
                    found[page["id"]][page["page"]] = page["boxes"]
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("boxes", type=Path)
    ap.add_argument("pages", type=Path)
    ap.add_argument("--items", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.items:
            items = pickle.loads((args.pages / f"{name}.pickle").read_bytes())  # our own files
            for variant in args.variants:
                boxes = {} if variant in ("geo", "onnx") else stored(args.boxes, name, variant.split(":")[1])
                assert variant in ("geo", "onnx") or all(i["id"] in boxes for i in items), f"{name}: pages without boxes"
                results = list(pool.map(one, [(i, variant, boxes.get(i["id"])) for i in items], chunksize=2))
                scores = defaultdict(list)
                for item, r in zip(items, results):
                    rows.append({"items": name, "variant": variant, "id": item["id"], "doc": item.get("doc", item["id"]), **r})
                    for k, v in r.get("scores", {}).items():
                        scores[k].append(v)
                total = sum(r.get("words", 0) for r in results)
                errors = [r["error"] for r in results if "error" in r]
                print(f"{name:12} {variant:18}", "  ".join(f"{k} {statistics.fmean(v):.3f}" for k, v in scores.items()), f"words {total}",
                      f"ERRORS {len(errors)} {errors[0]}" if errors else "", flush=True)
    if args.out:
        args.out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
