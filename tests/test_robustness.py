import hashlib
import json
import zipfile
from collections import Counter

import pymupdf
import pytest

from scripts import robustness
from scripts.robustness import compare, diagnose_summary, likely_cause, measure


def test_robustness(tmp_path):
    good = tmp_path / "good.pdf"
    bad = tmp_path / "bad.pdf"
    encrypted = tmp_path / "encrypted.pdf"
    bad.write_bytes(b"Not a PDF")
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox((72, 72, 500, 700), "Canary text for a readable document. " * 20)
        doc.save(str(good))
        doc.save(str(encrypted), encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")

    row = measure(good, repeat=True)
    assert row["outcome"] == "ok" and row["same_chunks"]
    assert row["opens"] and row["pages"] == 1 and row["has_text"] and not row["images_only"]
    assert row["chunks"] and row["words"] and row["word_share"] == 1
    assert row["seconds"] >= row["parse_seconds"] > 0
    assert "Canary" not in json.dumps(row)
    for path, error in [(bad, "InvalidPDFError"), (encrypted, "EncryptedPDFError")]:
        row = measure(path)
        assert row["outcome"] == "typed" and row["error"] == error
        assert not row["opens"] and 1 <= len(row["frames"]) <= 3
        assert "Canary" not in json.dumps(row)


def test_diagnostics(tmp_path):
    good = tmp_path / "good.pdf"
    bad = tmp_path / "bad.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 50), "Canary words here")
        page.insert_text((50, 100), "Invisible", render_mode=3)
        page.add_text_annot((70, 70), "SecretNote")
        doc.save(good)
        doc.xref_set_key(page.xref, "MediaBox", "[0 0 /Canary 800]")
        doc.save(bad)

    row = measure(good, diagnostic="slow")
    assert row["word_share"] == row["plumber_share"] == row["char_share"] == 1
    assert 0 < row["reverse_char_share"] < 1
    assert row["invisible"] == 9/26 and row["annotation"]["ours_only"] == 1
    assert row["fonts_without_tounicode"] == 1 and row["rotations"] == {"0": 1}
    assert len(row["profile"]) == 12 and row["objects"]["chars"] == 26
    assert row["slow_page"] == 1 and row["page_seconds"]["1"] > 0
    error = measure(bad, diagnostic="slow")
    assert error["opens"] and error["chain"][0]["error"] == "InvalidPDFError"
    assert "open_pdf" in error["chain"][0]["functions"] and len(error["chain"]) > 1
    rows = [dict(row, id="good", groups=["slow"]), dict(error, id="bad", groups=["invalid"])]
    results = tmp_path / "results"
    results.mkdir()
    (results / "shard.json").write_text(json.dumps(dict(rows=rows)))
    report = tmp_path / "summary.md"
    diagnose_summary(results, report)
    summary = report.read_text(encoding="utf8")
    assert "InvalidPDFError" in summary and next(iter(row["profile"])) in summary
    for token in ("Canary", "SecretNote", "message"):
        assert token not in summary + json.dumps(rows)


def test_comparisons():
    row = {"outcome": "ok"}
    compare(row, "abcdef ghijkl", "abc def ghi jkl", Counter(), {})
    assert likely_cause(row) == "spacing only"
    compare(row, "fedcba", "abcdef", Counter(), {})
    assert row["reversed_share"] == 1 and likely_cause(row) == "script order"
    compare(row, "abcdef abcdef", "abcdef", Counter(), {})
    assert row["reverse_char_share"] == 2/8 and likely_cause(row) == "duplicated"


def test_diagnose_archives(tmp_path, monkeypatch):
    archive = tmp_path / "sample.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for name in ("a.pdf", "b.pdf", "skip.pdf"):
            z.writestr(name, name)
    a, b = (hashlib.sha256(name).hexdigest()[:20] for name in (b"a.pdf", b"b.pdf"))
    ids = tmp_path / "ids.json"
    ids.write_text(json.dumps(dict(low=[f"0001-{a}", f"0002-{b}"], slow=[f"0001-{b}"])))
    downloads = []

    def fetch(url, timeout):
        downloads.append(url)
        return archive.open("rb")

    def inspect_file(path, diagnostic):
        assert path.read_bytes() in (b"a.pdf", b"b.pdf")
        return dict(profiled=diagnostic == "slow")

    monkeypatch.setattr(robustness.urllib.request, "urlopen", fetch)
    monkeypatch.setattr(robustness, "measure", inspect_file)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    out = tmp_path / "out.json"
    with pytest.raises(SystemExit):
        robustness.diagnose(ids, 0, 2, out)
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setattr(robustness.sys, "platform", "linux")
    rows = []
    for shard in range(2):
        robustness.diagnose(ids, shard, 2, out)
        rows.extend(json.loads(out.read_text())["rows"])
    assert len(downloads) == len(set(downloads)) == 2
    assert len(rows) == 3 and [r["id"] for r in rows if r["profiled"]] == [f"0001-{b}"]
