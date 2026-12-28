import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import fmean
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode = True
TOOLS = ("pdf_text_layer", "docling", "docstruct", "docstruct_heron")
PUBLISHED = Path(__file__).with_name("prajnya_round5.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")


def parse(args):
    i, n = map(int, args.shard.split("/"))
    if not 0 <= i < n:
        raise ValueError("Expected zero-based shard i/n")
    if args.manifest:
        with args.manifest.open(encoding="utf-8") as f:
            files = [args.pdfs / (r["version"] + ".pdf") for r in csv.DictReader(f, delimiter="\t")
                     if r["role"] == args.role]
    else:
        files = sorted(args.pdfs.glob("*.pdf"))
    if not files[i::n]:
        raise ValueError("Empty shard")
    if args.docling:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        option = PdfFormatOption(pipeline_options=PdfPipelineOptions(do_ocr=False))
        converter = DocumentConverter(format_options={InputFormat.PDF: option})
    else:
        import docstruct

    args.out.mkdir(parents=True, exist_ok=True)
    failed = False
    for pdf in files[i::n]:
        target = args.out / (pdf.stem + ".json")
        start = perf_counter()
        try:
            if args.docling:
                doc = converter.convert(pdf).document
                data = doc.export_to_dict()
                pages = len(doc.pages)
            else:
                structure = docstruct.parse(pdf, layout=args.layout).structure()
                pages = len(structure["pages"])
                data = {"structure": structure, "version": docstruct.__version__}
            json.dumps(data, allow_nan=False)
        except Exception as exc:
            failed = True
            pages = 0
            data = {"error": repr(exc)}
            print(pdf, data["error"], file=sys.stderr)
        timing = {"seconds": perf_counter() - start, "pages": pages}
        if args.docling:
            write(target.with_suffix(".time.json"), timing)
        else:
            data.update(timing)
        write(target, data)
    return int(failed)


def adapt(structure, paper_id, tool="docstruct", version=""):
    from adapters import common
    from docstruct.chunking.assembler import _REFERENCES_RE
    from docstruct.chunking.references import find_mentions
    from docstruct.document import table_to_html

    doc = common.empty_document(paper_id, tool, version, "offline")
    doc.update(body_paragraphs=[], figures=[], tables=[], figure_links=[], table_links=[],
               formulas=[], unlabelled_figure_objects=[])
    elements = {e["id"]: e for e in structure["elements"]}
    captions = defaultdict(list)
    for r in structure["relations"]:
        if r["type"] == "caption_of":
            captions[r["to"]].append(elements[r["from"]]["text"])

    headings, positions, labels = [], {}, {}
    references = None
    for eid, e in elements.items():
        kind, text = e["type"], e["text"]
        if kind == "heading":
            level = e["level"]
            headings.append((level, text))
            if references is None or level <= references:
                references = level if _REFERENCES_RE.match(text) else None
        elif kind in ("text", "list", "warning") and references is None:
            positions[eid] = len(doc["body_paragraphs"])
            doc["body_paragraphs"].append(text)
        elif kind in ("figure", "table"):
            caption = " ".join(captions[eid])
            if kind == "figure":
                crop = common.crop(e["page"] - 1, e["bbox"])
                entry = common.figure_entry(eid, caption, crops=[crop])
                if entry is None:
                    doc["unlabelled_figure_objects"].append(caption)
                    continue
            else:
                html = table_to_html(e["rows"], e.get("spans")) if e.get("rows") else None
                entry = common.table_entry(eid, caption, html)
            doc[kind + "s"].append(entry)
            if entry["label_number"]:
                labels[eid] = kind, entry["label_number"]
    doc["figures"] = common.collapse_figures(doc["figures"])
    doc["lone_top_heading"] = common.lone_top_heading(headings)
    for r in structure["relations"]:
        source, target = r["from"], r["to"]
        if r["type"] != "refers_to" or source not in positions or target not in labels:
            continue
        kind, number = labels[target]
        text = elements[source]["text"]
        # structure() names a link once per element; the same words again are the same link.
        for offset, _, _, word in find_mentions(text):
            if word == r["text"]:
                doc[kind + "_links"].append({"paragraph_index": positions[source], "offset": offset,
                                            kind + "_ids": [number]})
    return doc


def worker(paper, args):
    if str(args.harness) not in sys.path:
        sys.path.insert(0, str(args.harness))
    from harness import a11_measures, run_scoring as scoring

    scoring.BENCH = args.work
    original = scoring.convert
    a11_measures.CROPPING_TOOLS.update(TOOLS[2:])
    for name in TOOLS[2:]:
        scoring.SUPPORTED_FIELDS[name] = ["body_paragraphs", "figures", "tables", "figure_links", "table_links", "formulas"]
    timing = {}

    def convert(tool, paper, run_dir):
        start = perf_counter()
        if tool == "pdf_text_layer":
            doc = original(tool, paper, run_dir)
            timing[tool] = {"seconds": perf_counter() - start, "pages": len(doc["body_paragraphs"])}
            return doc
        path = run_dir / tool / (paper["version"] + ".json")
        data = read(path)
        timing[tool] = read(path.with_suffix(".time.json")) if tool == "docling" else {
            k: data[k] for k in ("seconds", "pages")}
        if "error" in data:
            return None
        if tool == "docling":
            doc = original(tool, paper, run_dir)
            doc["tool_version"] = "2.159.2"
            return doc
        return adapt(data["structure"], paper["pmcid"], tool, data["version"])

    scoring.convert = convert
    try:
        rows = scoring.score_paper(paper, TOOLS, args.run_dir, args)
    finally:
        scoring.convert = original
    for row in rows.values():
        for key, value in row.items():
            if isinstance(value, float) and not math.isfinite(value):
                row[key] = None
    return rows, timing


def score(args):
    from harness import run_scoring as scoring

    papers = scoring.load_papers(args.role, args.manifest)
    if not papers:
        raise ValueError("No matching papers")
    for p in papers:
        paths = [args.work / "outputs" / folder / (p["pmcid"] + ".json")
                 for folder in ("key", "key_boxes")]
        paths.extend(args.run_dir / t / (p["version"] + ".json") for t in TOOLS[1:])
        paths.append(args.run_dir / "docling" / (p["version"] + ".time.json"))
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
    args.a11 = args.a14 = True
    args.key = "key"
    by_paper, timings = {}, {}
    with ProcessPoolExecutor(max_workers=min(len(papers), scoring.performance_slots())) as pool:
        jobs = {p["pmcid"]: pool.submit(worker, p, args) for p in papers}
        for pid, job in jobs.items():
            by_paper[pid], timings[pid] = job.result()
    scoring.count_missing_as_zero(by_paper)
    rows = [r for group in by_paper.values() for r in group.values()]
    for row in rows:
        del row["absent"]
    out = args.run_dir / "scores"
    out.mkdir(exist_ok=True)
    scoring.write_rows(out / "per_paper.jsonl", rows)
    write(out / "summary.json", scoring.summarise(rows))
    write(out / "timing.json", timings)


def eligibility(key):
    return {"figures": bool(key["figures"]), "tables": bool(key["tables"]),
            "abstract_counted": bool(key["abstract"]),
            **{f"formula_{kind}": any(f["kind"] == kind and f.get("mathml")
                                     for f in key.get("formulas") or [])
               for kind in ("display", "inline")}}


def overall_tables(papers, items):
    from harness import overall

    tables = {}
    for group, measures in overall.WITH_TITLE.items():
        for m in measures:
            field = {"body_caption_leak": "figures", "body_table_leak": "tables"}.get(m, m)
            if group in ("figures", "tables"):
                field = group
            tables[m] = {
                pid: {t: 0.0 if rows[t]["failed"] else overall.number(rows[t], m) or 0.0
                      for t in TOOLS[1:]}
                for pid, rows in papers.items() if items[pid].get(field, True)}
    return tables


def published_scores(groups):
    return [groups[5], groups[6], fmean(groups[:3])]


def estimates(tables, ids):
    from harness import overall

    scores = overall.scores(tables, overall.WITH_TITLE, TOOLS[1:], ids)
    result = {}
    for t, row in scores.items():
        result[t] = [fmean(row[g] for g in groups if g in row)
                     for groups in (overall.GROUPS, overall.WITH_TITLE, list(overall.GROUPS)[:3])]
    for a, b in combinations(("docstruct", "docstruct_heron", "docling"), 2):
        result[f"{a} − {b}"] = [x - y for x, y in zip(result[a], result[b])]
    return result


def cell(value):
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def line(*values):
    print("| " + " | ".join(map(cell, values)) + " |")


def header(*names):
    print()
    line(*names)
    line(*(["---"] * len(names)))


def report(args):
    from harness import overall, run_scoring as scoring

    published = read(PUBLISHED)
    folder = args.run_dir / "scores"
    rows = [json.loads(s) for s in (folder / "per_paper.jsonl").read_text(encoding="utf-8").splitlines()]
    papers = overall.by_paper(rows)
    ids = sorted(papers)
    expected = scoring.load_papers(args.role, args.manifest)
    if ids != sorted(p["pmcid"] for p in expected) or len(rows) != len(ids) * len(TOOLS):
        raise ValueError("Scores do not match manifest")
    items = {pid: eligibility(read(args.work / "outputs/key" / f"{pid}.json")) for pid in ids}
    counts = [len(ids)] + [sum(item[k] for item in items.values())
                          for k in ("figures", "tables", "formula_display", "formula_inline")]
    if Path(args.manifest).name == "MANIFEST_S3.tsv":
        assert counts == [90, 87, 31, 44, 38], counts
    print(f"## {args.run} · {args.role} · {len(ids)} papers\n")
    print("Key counts in order of papers, figures, tables, display and inline math", *counts)
    print("\nPublished round 5 values are independent reference means from", published["source"])
    print("\n### Measures and calibration\n")
    print("Reruns show mean (papers scored). Dashes indicate unavailable values. "
          "Furniture and leaks are lower-is-better. Docling rerun disables OCR and formula enrichment.")
    header("Measure", "Text rerun", "Text R5", "Docling rerun", "Docling formulas R5",
           *TOOLS[2:], "R5 n", "Prajnya online R5", "MinerU R5", "Marker R5", "GROBID consolidated R5")
    for m, (n, text, prajnya, miner, marker, docling, grobid) in published["measures"].items():
        cells = []
        for t in TOOLS:
            values = [p[t][m] for p in papers.values() if p[t].get(m) is not None]
            cells.append(f"{fmean(values):.3f} ({len(values)})" if values else None)
        line(m, cells[0], text, cells[1], docling, *cells[2:], n, prajnya, miner, marker, grobid)

    print("\n### Overall scores and paired differences\n")
    print("Missing output scores zero where the key has the item. Abstract text left in the body "
          "can also reduce body similarity. Ranges use 2,000 shared paper resamples (95%). "
          "The three-group R5 column uses rounded published groups.")
    tables = overall_tables(papers, items)
    rng = random.Random(overall.SEED)
    draws = [estimates(tables, rng.choices(ids, k=len(ids))) for _ in range(overall.DRAWS)]
    header("Tool or paired difference", "Four (A23)", "Five (A24)", "Body, figures, tables")
    for tool, values in estimates(tables, ids).items():
        cells = []
        for j, value in enumerate(values):
            sample = sorted(d[tool][j] for d in draws)
            cells.append(f"{value:.3f} [{sample[int(.025*len(sample))]:.3f}, {sample[int(.975*len(sample))-1]:.3f}]")
        line(tool, *cells)
    for tool, groups in published["groups"].items():
        line(tool + " R5", *published_scores(groups))

    print("\n### Timing\n\nSuccessful pages only. Published hardware and settings differ.")
    timing = read(folder / "timing.json")
    header("Tool", "Failures", "Seconds/page")
    for t in TOOLS:
        runs = [timing[p][t] for p in ids if not papers[p][t]["failed"]]
        pages = sum(r["pages"] for r in runs)
        line(t, len(ids) - len(runs), sum(r["seconds"] for r in runs) / pages if pages else None)
    for t, seconds in published["seconds_per_page"].items():
        line(t + " R5", None, seconds)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("parse")
    p.set_defaults(func=parse)
    p.add_argument("--pdfs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--layout", choices=["heron"])
    mode.add_argument("--docling", action="store_true")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--role", default="pilot")
    for func in (score, report):
        p = commands.add_parser(func.__name__)
        p.set_defaults(func=func)
        p.add_argument("--harness", type=Path, required=True, help="Prajnya checkout or benchmark folder")
        p.add_argument("--work", type=Path, default=Path.cwd(), help="Contains corpus/cache and outputs/runNAME")
        p.add_argument("--run", required=True)
        p.add_argument("--manifest", default="MANIFEST.tsv")
        p.add_argument("--role", default="pilot")
    args = parser.parse_args()
    if args.func != parse:
        if (args.harness / "benchmark").is_dir():
            args.harness /= "benchmark"
        args.harness = args.harness.resolve()
        sys.path.insert(0, str(args.harness))
        args.run_dir = args.work / "outputs" / f"run{args.run}"
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
