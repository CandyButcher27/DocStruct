"""Precision and recall of Document.structure()'s relations, against labels that people or publishers made.

    python scripts/score_relations.py pmc --pdfs data/pmc            # section_of, caption_of, refers_to
    python scripts/score_relations.py ifixit --fetch 60              # next_step, warns

pmc: the publisher's JATS XML names the section of each paragraph, the captions and the target of
each "Fig. 3". ifixit: the guide API gives steps in order, and which lines are a caution. Their
text is matched to our elements by its first characters. Guides are CC BY-NC-SA and not for
training models: they stay in data/ifixit, outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

HEAD = 40  # squashed characters that identify a passage
GUIDES = "https://www.ifixit.com/api/2.0/guides"
_NAME = re.compile(r"\s*(fig|tab)\w*\.?\s*(\d+)", re.IGNORECASE)


def split_of(name):
    return "tune" if int(hashlib.sha256(f"relations{name}".encode()).hexdigest()[:8], 16) % 2 else "hidden"


def named(text):
    found = _NAME.match(text or "")
    return (found[1].lower(), int(found[2])) if found else None


def pmc_gold(path):
    from compare_metrics import words
    from defusedxml.ElementTree import parse

    root = parse(path).getroot()
    body = root.find(".//body")
    if body is None:
        return None
    objects, captions, tables = {}, [], []
    for tag, kind in (("fig", "figure"), ("table-wrap", "table")):
        for o in root.iter(tag):
            index = len(tables)
            if kind == "table":
                cells = ["".join(c.itertext()) for c in o.iter() if c.tag in ("td", "th")]
                image = not cells and o.find(".//graphic") is not None
                tables.append(None if image else set(words(" ".join(cells))))
            label = "".join(o.find("label").itertext()) if o.find("label") is not None else ""
            caption = " ".join("".join(o.find("caption").itertext()).split()) if o.find("caption") is not None else ""
            if o.get("id") and named(label):
                objects[o.get("id")] = named(label)
            if named(label) and caption:
                captions.append((named(label), kind, caption, index))
    paragraphs = []

    def walk(node, title):
        if node.tag in ("fig", "table-wrap", "supplementary-material", "boxed-text", "fig-group"):
            return
        if node.tag == "sec" and node.find("title") is not None:
            title = "".join(node.find("title").itertext())
        if node.tag == "p":
            text = "".join(t for t in node.itertext())
            targets = {objects[r] for x in node.iter("xref") for r in (x.get("rid") or "").split() if r in objects}
            paragraphs.append((title, text, sorted(targets)))
            return
        for child in node:
            walk(child, title)
    walk(body, None)
    return {"paragraphs": paragraphs, "captions": captions, "tables": tables}


@cache
def converter():
    from docling.document_converter import DocumentConverter

    return DocumentConverter()  # Keep default OCR and table recognition enabled.


def docling_structure(doc, layers):
    labels = {"picture": "figure", "section_header": "heading", "title": "heading",
              "page_header": "header_footer", "page_footer": "header_footer"}
    elements, relations, stack = [], [], []
    # Include furniture and picture children so nested captions remain available.
    for item, _ in doc.iterate_items(included_content_layers=layers, traverse_pictures=True):
        label = item.label.value
        kind = labels.get(label, label)
        key = item.self_ref
        text = getattr(item, "text", "")
        if kind == "table":
            text = " ".join(cell.text for cell in item.data.table_cells)
        page = bbox = None
        if item.prov:
            prov = item.prov[0]
            page = prov.page_no
            box = prov.bbox.to_top_left_origin(page_height=doc.pages[page].size.height)
            bbox = [box.l, box.t, box.r, box.b]
        elements.append(dict(id=key, type=kind, text=text, page=page, bbox=bbox))
        for ref in getattr(item, "captions", ()):
            relations.append({"type": "caption_of", "from": ref.cref, "to": key})
        # A title can cover introductory prose before the first numbered section.
        if kind == "heading":
            level = 0 if label == "title" else item.level
            while stack and stack[-1][0] >= level:
                stack.pop()
        if stack and kind != "header_footer":
            relations.append({"type": "section_of", "from": stack[-1][1], "to": key})
        if kind == "heading":
            stack.append((level, key))
    return {"elements": elements, "relations": relations}


def structure(pdf, tool):
    try:
        if tool == "docling":
            from docling_core.types.doc import ContentLayer

            doc = converter().convert(pdf).document
            return docling_structure(doc, {ContentLayer.BODY, ContentLayer.FURNITURE})
        import docstruct

        s = docstruct.parse(pdf, layout="heron" if tool == "docstruct-heron" else None).structure()
        for e in s["elements"]:
            if e.get("rows"):
                e["text"] = " ".join(cell for row in e["rows"] for cell in row)
        return {"elements": [{k: e[k] for k in ("id", "type", "text", "page", "bbox")} for e in s["elements"]],
                "relations": [{k: r[k] for k in ("type", "from", "to")} for r in s["relations"]]}
    except Exception as exc:
        return {"error": str(exc)}


def write_structure(pdf, tool, out):
    s = structure(pdf, tool)
    if tool == "docling":
        s["tool"] = tool
    (out / (pdf.stem + ".json")).write_text(json.dumps(s), encoding="utf-8")
    return "error" in s


def pmc(pdf, structures=None):
    gold = pmc_gold(pdf.with_suffix(".xml"))
    if gold is None:
        return None
    if structures:
        path = structures / (pdf.stem + ".json")
        s = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"error": "missing"}
    else:
        s = structure(pdf, "docstruct")
    return score(s, gold)


def score(s, gold):
    from compare_metrics import squash, words

    if "error" in s:
        s = {"elements": [], "relations": [], "tool": s.get("tool")}
    elements = {e["id"]: e for e in s["elements"]}
    flat = {i: squash(e.get("text") or "") for i, e in elements.items()}
    by = defaultdict(list)
    for r in s["relations"]:
        by[r["type"]].append(r)
    parent = {r["to"]: r["from"] for r in by["section_of"]}
    of = {r["from"]: r["to"] for r in by["caption_of"]}
    names = {}
    for i, e in elements.items():
        if e["type"] == "caption" and named(e["text"]):
            names[i] = named(e["text"])
            if i in of:
                names[of[i]] = names[i]
    count = Counter()
    variants = {"refers_to": by["refers_to"]}
    if s.get("tool") == "docling":
        from docstruct.structure import _references

        # Keep inferred mentions separate from native links, including unlinked captions.
        variants["refers_to + rule"] = _references([e for e in elements.values() if e["type"] != "header_footer"], of)
    for key, links in variants.items():
        count[key + " gold"] = 0
        refers = defaultdict(set)
        for r in links:
            if r["to"] in names:
                refers[r["from"]].add(names[r["to"]])
        wanted = defaultdict(set)
        for title, text, targets in gold["paragraphs"]:
            whole = squash(text)
            if len(whole) < HEAD:
                continue
            home = next((i for i, t in flat.items() if elements[i]["type"] != "header_footer" and whole[:HEAD] in t), None)
            if key == "refers_to" and title and squash(title):
                count["section_of gold"] += 1
                if home in parent:
                    count["section_of found"] += 1
                    count["section_of right"] += squash(title) in flat[parent[home]]
            # A paragraph can go on in another block: those whose text is inside it are parts of it.
            parts = {i for i, t in flat.items() if len(t) >= HEAD and (t[:HEAD] in whole or i == home) and elements[i]["type"] not in ("caption", "heading")}
            got = set().union(*(refers[i] for i in parts)) if parts else set()
            count[key + " gold"] += len(targets)
            count[key + " right"] += len(got & set(targets))
            for i in parts:
                wanted[i] |= set(targets)
        for i, right in wanted.items():
            count[key + " found"] += len(refers[i])
            count[key + " found right"] += len(refers[i] & right)
    owners = defaultdict(set)
    for r in by["caption_of"]:
        owners[r["to"]].add(r["from"])
    for name, kind, text, table in gold["captions"]:
        head = squash(text)[:HEAD]
        matches = [i for i, t in flat.items() if elements[i]["type"] == "caption" and head in t]
        loose = matches[0] if matches else None
        count["caption_of loose gold"] += 1
        if loose in of:
            count["caption_of loose found"] += 1
            count["caption_of loose right"] += elements.get(of[loose], {}).get("type") == kind
        i = next((i for i in matches if names.get(i) == name), loose)
        target = elements.get(of.get(i), {})
        page = elements[i]["page"] if matches else None
        right = (bool(head) and names.get(i) == name and target.get("type") == kind
                 and page is not None and target["page"] in (page, page + 1)
                 # A caption split into two blocks is one caption; another numbered one is a wrong link.
                 and not any(named(elements.get(j, {}).get("text")) not in (None, name) for j in owners[of[i]]))
        if right and kind == "table":
            tables = gold["tables"]
            if tables[table] is None:
                count["image skips"] += 1
            else:
                cells = set(words(target["text"]))
                overlaps = [len(cells & (t or set())) for t in tables]
                right = overlaps[table] > max(overlaps[:table] + overlaps[table+1:], default=0)
        for key in ("caption_of", "caption_of " + kind):
            count[key + " gold"] += 1
            count[key + " found"] += i in of
            count[key + " right"] += right
    return count


def ifixit(job):
    pdf, guide = job
    import docstruct
    from compare_metrics import squash

    s = docstruct.parse(str(pdf)).structure()
    flat = {e["id"]: squash(e.get("text") or "") for e in s["elements"] if e["type"] != "header_footer"}
    plain = lambda line: squash(html.unescape(re.sub(r"<[^>]+>", " ", line["text_rendered"])))
    homes, cautions = [], []
    for step in json.loads(Path(guide).read_text(encoding="utf-8"))["steps"]:
        lines = [(line["bullet"], plain(line)[:HEAD]) for line in step["lines"]]
        found = lambda t: {i for i, f in flat.items() if len(t) >= 15 and t in f}
        mine = set().union(*(found(t) for _, t in lines)) if lines else set()
        homes.append(mine | {i for i, f in flat.items() if re.match(rf"step{step['orderby']}(?!\d)", f)})
        cautions += [(found(t), len(homes) - 1) for b, t in lines if b == "icon_caution" and len(t) >= 15]
    pairs = {t: {(r["from"], r["to"]) for r in s["relations"] if r["type"] == t} for t in ("next_step", "warns")}
    count = Counter()
    count["next_step gold"] = max(len(homes) - 1, 0)
    count["next_step right"] = sum(any(a in x and b in y for a, b in pairs["next_step"]) for x, y in zip(homes, homes[1:]))
    count["next_step found"] = len(pairs["next_step"])
    count["next_step found right"] = sum(any(a in x and b in y for x, y in zip(homes, homes[1:])) for a, b in pairs["next_step"])
    count["warns gold"] = len(cautions)
    count["warns right"] = sum(any(a in w and b in homes[n] for a, b in pairs["warns"]) for w, n in cautions)
    count["warns found"] = len(pairs["warns"])
    count["warns found right"] = sum(any(a in w and b in homes[n] for w, n in cautions) for a, b in pairs["warns"])
    return count


def fetch(folder, wanted):
    """Guides with at least five steps, every one with a caution, at one request a second."""
    folder.mkdir(parents=True, exist_ok=True)

    def get(url):
        time.sleep(1)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "docstruct-fetch/1.0"}), timeout=60) as r:
            return r.read()
    have, offset = len(list(folder.glob("*.pdf"))), 0
    while have < wanted and offset < 20_000:
        for g in json.loads(get(f"{GUIDES}?limit=20&offset={offset}")):
            if have >= wanted:
                break
            name = folder / str(g["guideid"])
            if g["locale"] != "en" or name.with_suffix(".pdf").exists():
                continue
            data = get(f"{GUIDES}/{g['guideid']}")
            steps = json.loads(data)["steps"]
            if len(steps) < 5 or not any(line["bullet"] == "icon_caution" for step in steps for line in step["lines"]):
                continue
            pdf = get(f"https://www.ifixit.com/GuidePDF/link/{g['guideid']}/en")
            if pdf.startswith(b"%PDF"):
                name.with_suffix(".json").write_bytes(data)
                name.with_suffix(".pdf").write_bytes(pdf)
                have += 1
        offset += 400  # spread over kinds of devices
    print(have, "guides")


KINDS = ("section_of", "caption_of", "refers_to")


def compare(a, b):
    import numpy as np

    left, right = [json.loads(path.read_text(encoding="utf-8")) for path in (a, b)]
    if not left or left.keys() != right.keys():
        raise ValueError("paired comparison requires the same nonempty paper set")
    ids = sorted(left)
    draws = np.random.default_rng(42).integers(len(ids), size=(4000, len(ids)))

    def scores(rows):
        values = []
        for kind in KINDS:
            counts = np.array([[rows[i].get(kind + " " + k, 0)
                                for k in ("found right" if kind == "refers_to" else "right", "found", "right", "gold")]
                               for i in ids])
            tp, found, hit, gold = np.vstack((counts.sum(axis=0), counts[draws].sum(axis=1))).T
            p, r = tp / found.clip(min=1), hit / gold.clip(min=1)
            values.append(2 * p * r / (p + r).clip(min=1e-12))
        return np.vstack([*values, np.mean(values, axis=0)])

    for kind, x, y in zip((*KINDS, "average"), scores(left), scores(right)):
        lo, hi = np.percentile(y[1:] - x[1:], [2.5, 97.5])
        print(f"{kind:11} A {x[0]:.3f} B {y[0]:.3f} B-A {y[0]-x[0]:+.3f} 95% [{lo:+.3f}, {hi:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    commands = ap.add_subparsers(required=True, dest="source")
    pair = commands.add_parser("compare")
    pair.add_argument("files", type=Path, nargs=2)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--pdfs", type=Path)
    common.add_argument("--split", choices=("tune", "hidden"))
    common.add_argument("--limit", type=int)
    common.add_argument("--workers", type=int, default=2)
    commands.add_parser("ifixit", parents=[common]).add_argument("--fetch", type=int)
    parse = commands.add_parser("structures", parents=[common])
    parse.add_argument("--tool", required=True, choices=("docstruct", "docstruct-heron", "docling"))
    parse.add_argument("--out", required=True, type=Path)
    measure = commands.add_parser("pmc", parents=[common])
    measure.add_argument("--structures", type=Path)
    measure.add_argument("--rows", type=Path)
    args = ap.parse_args()
    if args.source == "compare":
        return compare(*args.files)
    guides = args.source == "ifixit"
    folder = args.pdfs or ROOT / "data" / ("ifixit" if guides else "pmc")
    if guides and args.fetch:
        fetch(folder, args.fetch)
    suffix = ".json" if guides else ".xml"
    pdfs = [p for p in sorted(folder.glob("*.pdf")) if args.split in (None, split_of(p.stem))
            and (args.source == "structures" or p.with_suffix(suffix).exists())][:args.limit]
    with ProcessPoolExecutor(args.workers) as pool:
        if args.source == "structures":
            args.out.mkdir(parents=True, exist_ok=True)
            write = partial(write_structure, tool=args.tool, out=args.out)
            print(len(pdfs), "documents,", sum(pool.map(write, pdfs)), "failed")
            return
        counts = (pool.map(ifixit, [(p, p.with_suffix(suffix)) for p in pdfs]) if guides
                  else pool.map(partial(pmc, structures=args.structures), pdfs))
        rows = {p.stem: c for p, c in zip(pdfs, counts) if c is not None}
    if not guides and args.rows:
        args.rows.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    total = Counter()
    for row in rows.values():
        total.update(row)
    print(len(rows), "documents", args.split or "both splits")
    kinds = ["next_step", "warns"] if guides else [*KINDS, "caption_of figure", "caption_of table", "caption_of loose"]
    if not guides:
        print(total["image skips"], "image-only table checks skipped")
    if "refers_to + rule gold" in total:
        kinds.append("refers_to + rule")
    for kind in kinds:
        right, found, wanted = total[f"{kind} right"], total[f"{kind} found"], total[f"{kind} gold"]
        precise = total[f"{kind} found right"] if f"{kind} found right" in total else right
        p, r = precise / max(found, 1), right / max(wanted, 1)
        print(f"{kind:11} precision {p:.3f} ({precise}/{found})  recall {r:.3f} ({right}/{wanted})  F1 {2 * p * r / max(p + r, 1e-9):.3f}")


if __name__ == "__main__":
    main()
