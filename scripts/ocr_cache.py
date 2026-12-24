"""OCR backends that remember what they read, so only the code after OCR is run again.

The answer is stored under the pixels, the backend and the languages, in .cache/ocr.
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from docstruct.ocr import Word, get_backend

CACHE = Path(__file__).resolve().parent.parent / ".cache" / "ocr"


def _read(name, image, languages):
    key = hashlib.sha256(repr((name, languages, image.size)).encode() + image.tobytes()).hexdigest()
    path = CACHE / f"{key[:32]}.json"
    if path.exists():
        return [Word(**w) for w in json.loads(path.read_text(encoding="utf-8"))]
    words = get_backend(name)(image, languages)
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(w) for w in words]), encoding="utf-8")
    return words


def cached(name: str):
    return functools.partial(_read, name)
