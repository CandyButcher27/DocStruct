import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

if sys.platform == "linux":
    import ctypes
    import errno
    import resource

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://digitalcorpora.s3.amazonaws.com/corpora/files/CC-MAIN-2021-31-PDF-UNTRUNCATED/zipfiles"
LIMIT = 300


def restrict():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    ctx = ctypes.c_void_p(lib.seccomp_init(0x7FFF0000))
    if not ctx:
        raise RuntimeError("seccomp init failed")
    for name in (b"socket", b"socketpair", b"io_uring_setup"):
        nr = lib.seccomp_syscall_resolve_name(name)
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
            raise RuntimeError("seccomp rule failed")
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp load failed")


def words(text):
    return re.findall(r"\w+", text.casefold())


def reference(path, row):
    import pypdfium2 as pdf

    counts = Counter()
    row["opens"] = False
    try:
        with pdf.PdfDocument(path) as doc:
            row.update(opens=True, pages=len(doc))
            images = bool(len(doc))
            has_text = False
            for page in doc:
                text = page.get_textpage().get_text_bounded()
                counts.update(words(text))
                has_text |= bool(text.strip())
                types = {obj.type for obj in page.get_objects()}
                types.discard(pdf.raw.FPDF_PAGEOBJ_FORM)
                images &= types == {pdf.raw.FPDF_PAGEOBJ_IMAGE}
                page.close()
            row.update(has_text=has_text, images_only=images, pdfium_words=counts.total())
            row["rtl"] = sum(n for w, n in counts.items() if re.search("[\u0590-\u08ff\ufb1d-\ufefc]", w))
            return counts
    except MemoryError:
        raise
    except Exception:
        return Counter()


def failure(exc):
    frames = []
    arg = exc.args[0] if len(exc.args) == 1 and type(exc.args[0]) is str else ""
    safe = arg in {"division by zero", "list index out of range", "tuple index out of range",
                   "maximum recursion depth exceeded", "math range error"}
    for frame, line in traceback.walk_tb(exc.__traceback__):
        code = frame.f_code
        module = frame.f_globals.get("__name__", "")
        if module.startswith("docstruct."):
            frames.append(f"{module}.{code.co_name}:{line}")
        safe |= arg in code.co_consts
    return dict(error=type(exc).__name__, message=arg[:150] if safe else "[redacted]", frames=frames[-3:])


def share(found, expected):
    return (found & expected).total() / expected.total() if expected else None


def text_stats(text, counts):
    import unicodedata

    scripts = dict.fromkeys(("Latin", "Arabic", "Hebrew", "Indic", "CJK", "Cyrillic", "other"), 0)
    private = 0
    n = len(text) or 1
    for char, count in Counter(text).items():
        name = unicodedata.name(char, "").split(" ")[0]
        if name in {"DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL",
                    "TELUGU", "KANNADA", "MALAYALAM", "SINHALA"}:
            script = "Indic"
        elif name in {"CJK", "HIRAGANA", "KATAKANA", "HANGUL", "BOPOMOFO"}:
            script = "CJK"
        else:
            script = name.title()
        scripts[script if script in scripts else "other"] += count
        if unicodedata.category(char) == "Co":
            private += count
    return dict(chars=len(text), words=counts.total(), scripts={k: v/n for k, v in scripts.items()},
                cid=sum(len(m[0]) for m in re.finditer(r"\(cid:\d+\)", text)) / n,
                private=private/n, replacement=text.count("\ufffd")/n,
                single=sum(v for w, v in counts.items() if len(w) == 1) / (counts.total() or 1))


def compare(row, ours, theirs, plumber, extras):
    found, baseline = Counter(words(ours)), Counter(words(theirs))
    ours, theirs = "".join(ours.split()), "".join(theirs.split())
    a, b = (Counter(s[i:i+5] for i in range(len(s)-4)) for s in (ours, theirs))
    backwards = Counter({w[::-1]: v for w, v in (baseline - found).items() if w != w[::-1]})
    row.update(ours=text_stats(ours, found), pdfium=text_stats(theirs, baseline),
               word_share=share(found, baseline), plumber_share=share(plumber, baseline),
               char_share=share(a, b), reverse_char_share=share(b, a),
               reversed_share=((found - baseline) & backwards).total() / (baseline.total() or 1),
               word_ratio=found.total()/baseline.total() if baseline else None,
               char_ratio=len(ours)/len(theirs) if theirs else None,
               duplicate_share=sum(max(0, found[w]-v) for w, v in baseline.items()) / (baseline.total() or 1))
    for key, counts in extras.items():
        row[key] = dict(ours_only=(counts & (found-baseline)).total(),
                        pdfium_only=(counts & (baseline-found)).total())


def pdfium_text(path, row):
    import pypdfium2 as pdf

    texts = []
    invisible = total = 0
    with pdf.PdfDocument(path) as doc:
        row.update(opens=True, pages=len(doc))
        producer = doc.get_metadata_value("Producer")
        match = re.search(r"Adobe PDF Library|Acrobat Distiller|Microsoft\u00ae? (?:Word|Excel|PowerPoint)|"
                          r"Ghostscript|iText|PDFCreator|Skia/PDF|Quartz PDFContext|LibreOffice|"
                          r"pdfTeX|LuaTeX|ReportLab|cairo|PDFium|MuPDF|Apache FOP|Prawn|Qt|PDFBox",
                          producer or "", re.I)
        row["producer"] = match[0] if match else "other" if producer else "unknown"
        for page in doc:
            tp = page.get_textpage()
            texts.append(tp.get_text_bounded())
            for i in range(tp.count_chars()):
                obj = pdf.raw.FPDFText_GetTextObject(tp, i)
                if obj:
                    total += 1
                    invisible += pdf.raw.FPDFTextObj_GetTextRenderMode(obj) == 3
            page.close()
    row["invisible"] = invisible / (total or 1)
    return "\n".join(texts)


def plumber_stats(path, row, slow_page):
    import pdfplumber
    from pdfminer.pdftypes import resolve1
    from docstruct.extraction.forms import _annotations, _field_value, _string

    counts = Counter()
    extras = {"form": Counter(), "annotation": Counter()}
    missing = set()
    rotations = Counter()
    outside = rotated = total = 0
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            counts.update(words(page.extract_text()))
            rotations[page.rotation] += 1
            left, top, right, bottom = page.bbox
            for c in page.chars:
                total += 1
                outside += c["x0"] < left or c["x1"] > right or c["top"] < top or c["bottom"] > bottom
                a, b, _, _, _, _ = c["matrix"]
                rotated += abs(b) > 1e-6 or a < 0
            fonts = resolve1(page.page_obj.resources.get("Font", {}))
            for ref in fonts.values():
                font = resolve1(ref)
                if isinstance(font, dict) and not resolve1(font.get("ToUnicode")):
                    missing.add(getattr(ref, "objid", id(font)))
            for data, _ in _annotations(page):
                if _string(data.get("Subtype")) == "Widget":
                    extras["form"].update(words(_field_value(data) or ""))
                else:
                    extras["annotation"].update(words(_string(data.get("Contents"))))
            if page.page_number == slow_page:
                row["objects"] = {k: len(getattr(page, k)) for k in ("chars", "lines", "rects", "curves", "images")}
            page.close()
    row.update(rotations=dict(rotations), outside=outside/(total or 1), rotated=rotated/(total or 1),
               fonts_without_tounicode=len(missing))
    return counts, extras


def profile_parse(path, row):
    import cProfile
    from unittest.mock import patch
    import docstruct
    from pdfplumber.page import Page

    starts = {}
    times = {}
    close = Page.close

    def begin(index, total):
        starts[index+1] = time.perf_counter()

    def finish(page):
        number = page.page_number
        if number in starts:
            times[number] = time.perf_counter() - starts.pop(number)
        close(page)

    profiler = cProfile.Profile()
    with patch.object(Page, "close", finish):
        doc = profiler.runcall(docstruct.parse, path, on_page=begin)
    costs = Counter()
    for entry in profiler.getstats():
        code = entry.code
        if isinstance(code, str):
            continue
        parts = Path(code.co_filename).with_suffix("").parts
        for package in ("docstruct", "pdfplumber", "pdfminer"):
            if package in parts:
                name = ".".join((*parts[parts.index(package):], code.co_qualname))
                costs[name] += entry.inlinetime
                break
    row.update(profile=dict(costs.most_common(12)), page_seconds=times,
               slow_page=max(times, key=times.get, default=None))
    return doc


def diagnostic_worker(path, output, slow):
    import docstruct

    row = dict(opens=False)
    try:
        theirs = pdfium_text(path, row)
    except MemoryError:
        raise
    except Exception as exc:
        row["pdfium_error"] = type(exc).__name__
        theirs = ""
    output.write_text(json.dumps(row))
    try:
        start = time.monotonic()
        doc = profile_parse(path, row) if slow else docstruct.parse(path)
        elapsed = time.monotonic() - start
        row.update(parse_seconds=elapsed, seconds_per_page=elapsed/(row.get("pages") or 1))
        output.write_text(json.dumps(row))
        plumber, extras = plumber_stats(path, row, row.get("slow_page"))
        compare(row, "\n".join(c.content for c in doc.chunks), theirs, plumber, extras)
        row["outcome"] = "ok" if doc.chunks else "empty"
    except Exception as exc:
        chain = []
        cause = exc
        seen = set()
        while cause and id(cause) not in seen:
            if isinstance(cause, MemoryError):
                os._exit(42)
            seen.add(id(cause))
            chain.append(dict(error=type(cause).__name__,
                              functions=[f.f_code.co_name for f, _ in traceback.walk_tb(cause.__traceback__)]))
            cause = cause.__cause__ or cause.__context__
        row.update(outcome="typed" if isinstance(exc, docstruct.DocStructError) else "exception", chain=chain)
    output.write_text(json.dumps(row))


def worker(path, output, repeat, diagnostic=None):
    if sys.platform == "linux":
        restrict()
    if diagnostic:
        return diagnostic_worker(path, output, diagnostic == "slow")
    import docstruct

    row = {}
    try:
        baseline = reference(path, row)
        output.write_text(json.dumps(row))
        start = time.monotonic()
        doc = docstruct.parse(path)
        doc.structure()
        _ = doc.markdown
        row["parse_seconds"] = time.monotonic() - start
        found = Counter(w for c in doc.chunks for w in words(c.content))
        share = (found & baseline).total() / baseline.total() if baseline else None
        row.update(outcome="ok" if doc.chunks else "empty", chunks=len(doc.chunks),
                   words=found.total(), word_share=share)
        row["cid"] = sum(c.content.count("(cid:") for c in doc.chunks)
        if repeat:
            row["same_chunks"] = doc.chunks == docstruct.parse(path).chunks
    except Exception as exc:
        cause = exc
        while cause:
            if isinstance(cause, MemoryError):
                os._exit(42)
            cause = cause.__cause__ or cause.__context__
        row.update(outcome="typed" if isinstance(exc, docstruct.DocStructError) else "exception",
                   **failure(exc))
    output.write_text(json.dumps(row))


def measure(path, repeat=False, diagnostic=None):
    output = path.with_suffix(".json")
    cmd = [sys.executable, str(Path(__file__).resolve()), "_worker", str(path), str(output), str(int(repeat))]
    if diagnostic:
        cmd.append(diagnostic)
    env = {k: os.environ[k] for k in ("SystemRoot", "PATH", "LD_LIBRARY_PATH") if k in os.environ}
    env.update(PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS="1")
    start = time.monotonic()
    peak = None
    timeout = False
    with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL) as proc:
        if sys.platform == "linux":
            while True:
                pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                if pid:
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    peak = usage.ru_maxrss / 1024
                    break
                if time.monotonic() - start >= LIMIT:
                    timeout = True
                    os.kill(proc.pid, 9)
                time.sleep(0.01)
        else:
            try:
                proc.wait(LIMIT)
            except subprocess.TimeoutExpired:
                timeout = True
                proc.kill()
    seconds = time.monotonic() - start
    try:
        row = json.loads(output.read_text()) if output.exists() else {}
    except json.JSONDecodeError:
        row = {}
    if timeout:
        row.update(outcome="timeout")
    elif proc.returncode == 42:
        row.update(outcome="oom")
    elif proc.returncode < 0:
        row.update(outcome="signal", signal=-proc.returncode)
    elif proc.returncode or "outcome" not in row:
        row.update(outcome="exception", error=f"exit code {proc.returncode}")
    return dict(row, seconds=seconds, peak_mb=peak)


def run(shard, shards, count, out):
    if sys.platform != "linux" or os.getenv("GITHUB_ACTIONS") != "true":
        raise SystemExit("Dataset runs require GitHub Actions on Linux")
    number = random.Random(json.loads((ROOT / ".github/robust.json").read_text()).get("seed", 202131) + shard).randrange(shard * 7933 // shards, (shard + 1) * 7933 // shards)
    process_zip(number, shard, [], out, count=count)


def process_zip(number, shard, rows, out, count=None, targets=None):
    block = number // 1000 * 1000
    url = f"{SOURCE}/{block:04d}-{block + 999:04d}/{number:04d}.zip"
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "sample.zip"
        with urllib.request.urlopen(url, timeout=120) as src, archive.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        with zipfile.ZipFile(archive) as z:
            files = sorted((hashlib.sha256(f.filename.encode()).hexdigest(), i)
                           for i, f in enumerate(z.infolist()) if f.filename.lower().endswith(".pdf"))
            if targets is not None:
                files = [(digest, i) for digest, i in files if digest[:20] in targets]
                if Counter(d[:20] for d, _ in files) != Counter(targets.keys()):
                    raise RuntimeError("Missing or ambiguous PDF id")
            for index, (digest, i) in enumerate(files[:count], 1):
                with tempfile.TemporaryDirectory(dir=tmp) as folder:
                    path = Path(folder) / "input.pdf"
                    with z.open(z.infolist()[i]) as src, path.open("wb") as dest:
                        shutil.copyfileobj(src, dest)
                    if targets is None:
                        row = measure(path, index % 10 == 0)
                    else:
                        groups = targets[digest[:20]]
                        row = measure(path, diagnostic="slow" if "slow" in groups else "normal")
                        row["groups"] = groups
                rows.append(dict(id=f"{number:04d}-{digest[:20]}", **row))
                stage = out.with_suffix(".tmp")
                stage.write_text(json.dumps(dict(shard=shard, rows=rows)))
                stage.replace(out)
            if count is not None and len(rows) != count:
                raise RuntimeError("Too few PDFs in archive")


def rate(label, k, n):
    z = 1.96
    p = k / n
    center = k + z*z / 2
    radius = z * math.sqrt(k * (1 - p) + z*z / 4)
    low = max(0, (center - radius) / (n + z*z))
    high = min(1, (center + radius) / (n + z*z))
    return f"| {label} | {k}/{n} | {p:.2%} | {low:.2%} to {high:.2%} |"


def summary(directory, out, shards, count):
    data = {}
    for file in directory.glob("*.json"):
        result = json.loads(file.read_text())
        data[result["shard"]] = result["rows"]
    lines = [f"Lost shard {i} ({len(data.get(i, []))}/{count} files)\n"
             for i in range(shards) if len(data.get(i, [])) != count]
    rows = [row for i in range(shards) for row in data.get(i, [])]
    n = len(rows)
    lines += [f"# Robustness ({n}/{shards * count} files)", ""]
    if n:
        outcomes = Counter(r["outcome"] for r in rows)
        scans = sum(1 for r in rows if r["outcome"] == "empty" and r.get("images_only")
                    and r.get("has_text") is False)
        lines += ["| Outcome | Files | Share | Wilson 95% |", "|---|---:|---:|---:|"]
        for key in ("ok", "empty", "typed", "exception", "timeout", "oom", "signal"):
            lines.append(rate(key, outcomes[key], n))
        lines.append(rate("Image-only empty without text", scans, n))
        lines.append(rate("OK, scan or typed error", outcomes["ok"] + scans + outcomes["typed"], n))
        for key, label in [("opens", "PDFium opened"), ("same_chunks", "Identical repeat")]:
            values = [r[key] for r in rows if key in r]
            if values:
                lines.append(rate(label, sum(values), len(values)))
        lines += ["", "## Seconds", "", "| Measurement | Median | p95 |", "|---|---:|---:|"]
        for label, values in [
            ("File including worker and checks", [r["seconds"] for r in rows]),
            ("Page including worker and checks", [r["seconds"]/r["pages"] for r in rows if r.get("pages")]),
            ("First parse and rendering per file", [r["parse_seconds"] for r in rows if "parse_seconds" in r]),
            ("First parse and rendering per page", [r["parse_seconds"]/r["pages"] for r in rows
                                                     if "parse_seconds" in r and r.get("pages")]),
        ]:
            if values:
                p95 = sorted(values)[math.ceil(.95 * len(values)) - 1]
                lines.append(f"| {label} | {statistics.median(values):.4f} | {p95:.4f} |")
        lines += ["", "## Slowest ten", ""]
        for r in sorted(rows, key=lambda r: -r["seconds"])[:10]:
            lines.append(f"- {r['id']} ({r['seconds']:.3f} s)")
        lines += ["", "## Word share under 0.5", ""]
        for r in rows:
            if r.get("word_share") is not None and r["word_share"] < .5:
                lines.append(f"- {r['id']} ({r['word_share']:.4f})")
        lines += ["", "## Exceptions", ""]
        errors = Counter((r["error"], (r.get("frames") or ["outside docstruct"])[-1])
                         for r in rows if "error" in r)
        for (kind, frame), total in errors.most_common():
            lines.append(f"- {total} {kind} at {frame}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def diagnose(ids, shard, shards, out):
    if sys.platform != "linux" or os.getenv("GITHUB_ACTIONS") != "true":
        raise SystemExit("Dataset runs require GitHub Actions on Linux")
    groups = json.loads(ids.read_text())
    targets = {}
    for group, items in groups.items():
        for item in items:
            number, prefix = item.split("-")
            targets.setdefault(int(number), {}).setdefault(prefix, []).append(group)
    rows = []
    for number in sorted(targets)[shard::shards]:
        process_zip(number, shard, rows, out, targets=targets[number])


def likely_cause(row):
    if row.get("chain"):
        return " -> ".join(c["error"] for c in row["chain"])
    if row.get("pdfium_error"):
        return "PDFium extraction failed"
    if row["outcome"] not in ("ok", "empty"):
        return row["outcome"]
    ours, ref = row["ours"], row["pdfium"]
    bad = lambda side: side["cid"] + side["private"] + side["replacement"]
    if bad(ref) > bad(ours) + .05:
        return "broken PDFium text"
    if bad(ours) > bad(ref) + .05:
        return "broken font on our side"
    if row["duplicate_share"] > .4 and (row["word_ratio"] or 0) > 1.4:
        return "duplicated"
    if row["word_share"] is None:
        return "no reference words"
    if row["word_share"] >= .8:
        return "normal"
    if min(row["char_share"] or 0, row["reverse_char_share"] or 0) >= .85:
        return "spacing only"
    if row["reversed_share"] > .1 or (
        sum(ref["scripts"][k] for k in ("Arabic", "Hebrew", "Indic", "CJK")) > .4
        and .75 < (row["char_ratio"] or 0) < 1.3
    ):
        return "script order"
    if (row["char_ratio"] or 0) < .75 or (row["plumber_share"] or 0) > row["word_share"] + .25:
        return "text left out by us"
    if ref["single"] > ours["single"] + .4 and (row["plumber_share"] or 0) < .5:
        return "broken PDFium text"
    return "uncertain"


def diagnose_summary(directory, out):
    causes, costs = Counter(), Counter()
    lines = ["# Likely causes", ""]
    for file in sorted(directory.glob("*.json")):
        for row in json.loads(file.read_text())["rows"]:
            cause = likely_cause(row)
            causes[cause] += 1
            detail = []
            for key in ("word_share", "char_share", "reverse_char_share", "plumber_share", "word_ratio"):
                if row.get(key) is not None:
                    detail.append(f"{key}={row[key]:.3f}")
            for step in row.get("chain", []):
                detail.append(" -> ".join(step["functions"]))
            if profile := row.get("profile"):
                costs.update(profile)
                hot = max(profile, key=profile.get)
                page = row["slow_page"]
                detail += [f"{hot} {profile[hot]:.3f}s own", f"{row['pages']} pages",
                           f"{row['seconds_per_page']:.3f}s/page",
                           f"page {page} {row['page_seconds'][str(page)]:.3f}s"]
                detail.extend(f"{k}={v}" for k, v in row.get("objects", {}).items())
            lines.append(f"- {row['id']} ({', '.join(row['groups'])}) -> {cause} -> {', '.join(detail)}")
    lines += ["", "## Counts", ""] + [f"- {k} {v}" for k, v in causes.most_common()]
    lines += ["", "## Summed own seconds from top 12 per file", ""]
    lines.extend(f"- {name} {seconds:.6f}" for name, seconds in costs.most_common())
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    config = json.loads((ROOT / ".github/robust.json").read_text())
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    sample = commands.add_parser("run")
    sample.add_argument("--shard", type=int, required=True)
    for key in ("shards", "count"):
        sample.add_argument(f"--{key}", type=int, default=config[key])
    report = commands.add_parser("summary")
    report.add_argument("directory", type=Path)
    diag = commands.add_parser("diagnose")
    diag.add_argument("--ids", type=Path, required=True)
    for key in ("shard", "shards"):
        diag.add_argument(f"--{key}", type=int, required=True)
    diag_report = commands.add_parser("diagnose-summary")
    diag_report.add_argument("directory", type=Path)
    for cmd in (sample, report, diag, diag_report):
        cmd.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "matrix":
        print("mode=" + config.get("mode", "sample"))
        print("matrix=" + json.dumps({"include": [dict(config, shard=i) for i in range(config["shards"])]}))
    elif args.command == "run":
        run(args.shard, args.shards, args.count, args.out)
    elif args.command == "diagnose":
        diagnose(args.ids, args.shard, args.shards, args.out)
    elif args.command == "diagnose-summary":
        diagnose_summary(args.directory, args.out)
    else:
        summary(args.directory, args.out, config["shards"], config["count"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        try:
            worker(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), *sys.argv[5:])
        except MemoryError:
            os._exit(42)
    else:
        main()
