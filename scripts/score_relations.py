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
    from defusedxml.ElementTree import parse

    root = parse(path).getroot()
    body = root.find(".//body")
    if body is None:
        return None
    objects, captions = {}, []
    for tag, kind in (("fig", "figure"), ("table-wrap", "table")):
        for o in root.iter(tag):
            label = "".join(o.find("label").itertext()) if o.find("label") is not None else ""
            caption = " ".join("".join(o.find("caption").itertext()).split()) if o.find("caption") is not None else ""
            if o.get("id") and named(label):
                objects[o.get("id")] = named(label)
            if named(label) and caption:
                captions.append((named(label), kind, caption))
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
    return {"paragraphs": paragraphs, "captions": captions}


def pmc(job):
    pdf, xml = job
    import docstruct
    from compare_metrics import squash

    gold = pmc_gold(xml)
    if gold is None:
        return None
    s = docstruct.parse(str(pdf)).structure()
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
    refers = defaultdict(set)
    for r in by["refers_to"]:
        if r["to"] in names:
            refers[r["from"]].add(names[r["to"]])
    wanted = defaultdict(set)
    for title, text, targets in gold["paragraphs"]:
        whole = squash(text)
        if len(whole) < HEAD:
            continue
        home = next((i for i, t in flat.items() if elements[i]["type"] != "header_footer" and whole[:HEAD] in t), None)
        if title and squash(title):
            count["section_of gold"] += 1
            if home in parent:
                count["section_of found"] += 1
                count["section_of right"] += squash(title) in flat[parent[home]]
        # A paragraph can go on in another block: those whose text is inside it are parts of it.
        parts = {i for i, t in flat.items() if len(t) >= HEAD and (t[:HEAD] in whole or i == home) and elements[i]["type"] not in ("caption", "heading")}
        got = set().union(*(refers[i] for i in parts)) if parts else set()
        count["refers_to gold"] += len(targets)
        count["refers_to right"] += len(got & set(targets))
        for i in parts:
            wanted[i] |= set(targets)
    for i, right in wanted.items():
        count["refers_to found"] += len(refers[i])
        count["refers_to found right"] += len(refers[i] & right)
    for name, kind, text in gold["captions"]:
        count["caption_of gold"] += 1
        head = squash(text)[:HEAD]
        i = next((i for i, t in flat.items() if elements[i]["type"] == "caption" and head in t), None)
        if i in of:
            count["caption_of found"] += 1
            count["caption_of right"] += elements[of[i]]["type"] == kind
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=("pmc", "ifixit"))
    ap.add_argument("--pdfs", type=Path)
    ap.add_argument("--fetch", type=int)
    ap.add_argument("--split", choices=("tune", "hidden"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    folder = args.pdfs or ROOT / "data" / args.source
    if args.fetch:
        fetch(folder, args.fetch)
    gold = ".xml" if args.source == "pmc" else ".json"
    jobs = [(p, p.with_suffix(gold)) for p in sorted(folder.glob("*.pdf"))
            if p.with_suffix(gold).exists() and args.split in (None, split_of(p.stem))][:args.limit]
    total = Counter()
    with ProcessPoolExecutor(args.workers) as pool:
        for count in pool.map(globals()[args.source], jobs):
            total += count or Counter()
    print(len(jobs), "documents", args.split or "both splits")
    for kind in ("section_of", "caption_of", "refers_to") if args.source == "pmc" else ("next_step", "warns"):
        right, found, wanted = total[f"{kind} right"], total[f"{kind} found"], total[f"{kind} gold"]
        precise = total[f"{kind} found right"] if f"{kind} found right" in total else right
        p, r = precise / max(found, 1), right / max(wanted, 1)
        print(f"{kind:11} precision {p:.3f} ({precise}/{found})  recall {r:.3f} ({right}/{wanted})  F1 {2 * p * r / max(p + r, 1e-9):.3f}")


if __name__ == "__main__":
    main()
