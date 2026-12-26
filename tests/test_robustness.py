import json

import pymupdf

from scripts.robustness import measure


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
