"""Shared by the fetch scripts whose PDFs may not be redistributed.

Their gold and manifest are committed; each machine downloads its own PDFs and checks
them against the manifest. Text is read with pdfium, which no benchmarked tool uses here.
"""

from __future__ import annotations

import bisect
import hashlib
import io
import json
import time
import unicodedata
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIN_CHARS_PER_PAGE = 100     # same scanned-document rule as fetch_ohrbench.py
SAME_DOCUMENT = 0.5          # share of the smaller document's shingles found in the other


def get(url, headers=None, retries=6):
    req = urllib.request.Request(url, headers={"User-Agent": "docstruct-fetch/1.0", **(headers or {})})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except OSError as err:
            if attempt == retries - 1:
                raise
            print(f"  {type(err).__name__}: {err} -- retry {attempt + 1}")
            time.sleep(2**attempt)
    raise AssertionError("unreachable")


class RemoteFile(io.RawIOBase):
    """Seekable HTTP file, so zipfile can read a few members of a multi-GB archive."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "docstruct-fetch/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        buf[:n] = get(self.url, {"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        self.pos += n
        return n


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def fetch_from_manifest(corpus, download, docs=None):
    """Download the PDFs a committed manifest lists; a changed file stops the run."""
    manifest = json.loads((ROOT / "reports" / f"{corpus}_manifest.json").read_text(encoding="utf-8"))
    out = ROOT / "data" / corpus
    out.mkdir(parents=True, exist_ok=True)
    wanted = [m for m in manifest if docs is None or m["file"] in docs]
    if docs is not None and len(wanted) != len(docs):
        raise SystemExit(f"not in the {corpus} manifest: {sorted(set(docs) - {m['file'] for m in wanted})}")
    for m in wanted:
        dest = out / m["file"]
        if not dest.exists():
            dest.write_bytes(download(m))
        if sha256(dest) != m["sha256"]:
            raise SystemExit(f"{dest} does not match the manifest")
    print(f"{len(wanted)} pdfs -> {out}")


def despace(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def page_texts(path):
    import pypdfium2

    pdf = pypdfium2.PdfDocument(str(path))
    try:
        return [page.get_textpage().get_text_range() for page in pdf]
    finally:
        pdf.close()


def has_text_layer(pages):
    """Most pages must carry text: a born-digital cover on a scan is still a scan."""
    return sum(len(p) >= MIN_CHARS_PER_PAGE for p in pages) >= 0.8 * len(pages)


def shingles(pages):
    words = " ".join(pages).lower().split()
    grams = (" ".join(words[i:i + 8]).encode() for i in range(len(words) - 7))
    return {h for h in map(zlib.crc32, grams) if h % 8 == 0}


def overlap(a, b):
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


class Locator:
    """Finds which page a quoted passage is on.

    Votes with exact 16-character pieces, so a citation the gold dropped, a formula or a
    hyphen break costs a few votes instead of the match.
    """

    K, STEP, MIN_VOTES = 16, 8, 0.6

    def __init__(self, pages):
        texts = [despace(p) for p in pages]
        self.starts = []
        pos = 0
        for t in texts:
            self.starts.append(pos)
            pos += len(t)
        self.text = "".join(texts)

    def window(self, passage, lo=0, hi=None):
        """(share of pieces found, median position, start, end) of the densest match."""
        needle = despace(passage)
        pieces = [needle[i:i + self.K] for i in range(0, len(needle) - self.K + 1, self.STEP)]
        if not pieces:
            return None
        hits = []
        for k, piece in enumerate(pieces):
            at = self.text.find(piece, lo, hi)
            while at >= 0:
                hits.append((at, k))
                at = self.text.find(piece, at + 1, hi)
        hits.sort()
        width, best = int(1.3 * len(needle)) + 60, (0, [])
        left = 0
        for right in range(len(hits)):
            while hits[right][0] - hits[left][0] > width:
                left += 1
            found = len({k for _, k in hits[left:right + 1]})
            if found > best[0]:
                best = (found, hits[left:right + 1])
        if not best[0]:
            return None
        inside = [p for p, _ in best[1]]
        return best[0] / len(pieces), inside[len(inside) // 2], inside[0], inside[-1]

    def page(self, passage, context=None):
        """0-based page of `passage`, or None. `context` is the paragraph it came from,
        which settles which copy is meant when a sentence is repeated in the paper."""
        lo, hi = 0, None
        around = self.window(context) if context else None
        if around and around[0] >= self.MIN_VOTES:
            lo, hi = max(0, around[2] - 200), around[3] + 200
        hit = self.window(passage, lo, hi)
        if hit is None or hit[0] < self.MIN_VOTES:
            return None
        return bisect.bisect_right(self.starts, hit[1]) - 1
