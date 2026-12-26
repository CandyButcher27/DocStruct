"""Boxes of layout models for a set of pages, stored once so that no experiment runs a model twice.

    python scripts/layout_predict.py OUT --items a.pickle b.pickle --pdfs data/ohrbench --models pp3 heron

Writes OUT/<source>.<model>.jsonl.gz, one page a line: {"id", "page", "size", "boxes"}. "id" is the
item's id or the PDF's name, "size" the page in points, a box is [label, score, x0, y0, x1, y1] as
shares of the page. The PP models give their boxes in reading order. A finished file is skipped.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = {  # name: (repository, revision)
    "pp3": ("PaddlePaddle/PP-DocLayoutV3_safetensors", "e4f489dc53"),
    "pp2": ("PaddlePaddle/PP-DocLayoutV2_safetensors", "880e8971b8"),
    "heron": ("docling-project/docling-layout-heron-101", "2e4993cf6b"),
    "yolo": ("hantian/yolo-doclaynet", None),  # the detector that DocStruct had until 0.5.0
}
MIN_SCORE = 0.1  # low on purpose: an experiment can raise it, but not lower it
LONG_SIDE = 1600
BATCH = 8


def pages(source: Path, shard=0, shards=1):
    """(id, page number, size in points, image) for a pickle of items or a folder of PDFs."""
    import pypdfium2

    if source.is_dir():
        entries = ((p.stem, p.read_bytes()) for p in sorted(source.glob("*.pdf"))[shard::shards])
    else:
        entries = ((i["id"], i["pdf"]) for i in pickle.loads(source.read_bytes())[shard::shards])  # our own files
    for ident, data in entries:
        document = pypdfium2.PdfDocument(data)
        for n in range(len(document)):
            page = document[n]
            size = page.get_size()
            image = page.render(scale=LONG_SIDE / max(size)).to_pil().convert("RGB")
            yield ident, n, [round(v, 2) for v in size], image
        document.close()


def load(name, device):
    repository, revision = MODELS[name]
    if name == "yolo":
        from huggingface_hub import hf_hub_download
        from ultralytics import YOLO

        model = YOLO(hf_hub_download(repository, "yolov8m-doclaynet.pt"))

        def predict(images):
            for r in model.predict(images, conf=MIN_SCORE, imgsz=1024, device=device, verbose=False):
                yield [[r.names[int(c)], s, *b] for c, s, b in
                       zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist())]
        return predict

    import torch
    from huggingface_hub import HfApi
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    revision = next(c.commit_id for c in HfApi().list_repo_commits(repository) if c.commit_id.startswith(revision))
    processor = AutoImageProcessor.from_pretrained(repository, revision=revision)
    model = AutoModelForObjectDetection.from_pretrained(repository, revision=revision).to(device).eval()
    if hasattr(processor, "_extract_polygon_points_by_masks"):
        processor._extract_polygon_points_by_masks = lambda boxes, *_: [None] * len(boxes)  # slow, not used

    @torch.inference_mode()
    def predict(images):
        inputs = processor(images=images, return_tensors="pt").to(device)
        found = processor.post_process_object_detection(
            model(**inputs), threshold=MIN_SCORE, target_sizes=[(1, 1)] * len(images))
        for r in found:
            yield [[model.config.id2label[int(c)], s, *b] for c, s, b in
                   zip(r["labels"].tolist(), r["scores"].tolist(), r["boxes"].tolist())]
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--items", type=Path, nargs="*", default=[])
    ap.add_argument("--pdfs", type=Path, nargs="*", default=[])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, help="pages of each source, for a test")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    predictors = {}
    for source in [*args.items, *args.pdfs]:
        part_of = f"-{args.shard}of{args.shards}" if args.shards > 1 else ""
        paths = {m: args.out / f"{source.stem}{part_of}.{m}.jsonl.gz" for m in args.models}
        todo = [m for m in args.models if not paths[m].exists()]
        if not todo:
            continue
        for m in todo:
            predictors[m] = predictors.get(m) or load(m, args.device)
        lines, spent, count, batch = {m: [] for m in todo}, dict.fromkeys(todo, 0.0), 0, []

        def flush():
            for m in todo:
                start = time.perf_counter()
                for (ident, n, size, _), boxes in zip(batch, predictors[m]([b[3] for b in batch])):
                    rounded = [[b[0], *(round(v, 4) for v in b[1:])] for b in boxes]
                    lines[m].append(json.dumps({"id": ident, "page": n, "size": size, "boxes": rounded}))
                spent[m] += time.perf_counter() - start
            batch.clear()

        with ThreadPoolExecutor(1) as pool:  # draws the next page while the models read this batch
            stream = pages(source, args.shard, args.shards)
            ahead = [pool.submit(next, stream, None) for _ in range(2 * BATCH)]
            while (page := ahead.pop(0).result()) is not None and count != args.limit:
                ahead.append(pool.submit(next, stream, None))
                batch.append(page)
                count += 1
                if len(batch) == BATCH:
                    flush()
            if batch:
                flush()
        for m in todo:
            part = paths[m].with_suffix(".part")
            with gzip.open(part, "wt", encoding="utf-8") as f:
                f.write("\n".join(lines[m]) + "\n")
            part.rename(paths[m])
        print(source.stem, count, "pages", {m: f"{spent[m] / max(count, 1):.3f} s" for m in todo}, flush=True)


if __name__ == "__main__":
    main()
