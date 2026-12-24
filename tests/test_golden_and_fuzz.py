"""Fast determinism tripwire (golden) and malformed-input robustness (fuzz).

The no-LLM/same-in-same-out contract makes exact-equality golden tests uniquely
cheap here: any unintended change to chunk output flips the hash in seconds,
without the ~10-minute retrieval benchmark.
"""

import hashlib

import pytest

import docstruct
from docstruct.errors import DocStructError

# Recompute deliberately, in the commit that changes the output.
_GOLDEN_N_CHUNKS = 4
_GOLDEN_SHA = "749b50eff42f0897256f97d1e55bde6c30149cb27a5ad0d7fc2d81b481f4a243"


def _golden_pdf_bytes() -> bytes:
    """Two pages with headings, prose and a ruled table, written by hand.

    Built here because the corpora are gitignored: a golden test pinned to one of
    their files is silently skipped as soon as the corpus is rebuilt.
    """
    def text(x, y, size, s):
        return f"BT /F1 {size} Tf {x} {y} Td ({s}) Tj ET"

    def prose(y, topic, n):
        return [text(72, y - 14 * i, 11, f"Sentence {i} of the {topic} text reports the value {i * 37 % 101} exactly.")
                for i in range(n)]

    page1 = [text(72, 740, 18, "1 Introduction"), *prose(712, "introduction", 20),
             text(72, 400, 18, "2 Results"), *prose(372, "results", 20)]
    rows = [("Model", "Score"), ("alpha", "0.71"), ("beta", "0.65"), ("gamma", "0.80")]
    page2 = [text(72, 740, 18, "3 Tables")]
    for r, cells in enumerate(rows):
        page2 += [text(80 + 150 * c, 690 - 20 * r, 11, s) for c, s in enumerate(cells)]
    page2 += [f"72 {705 - 20 * r} m 372 {705 - 20 * r} l S" for r in range(5)]
    page2 += [f"{x} 705 m {x} 625 l S" for x in (72, 222, 372)]
    page2 += prose(590, "closing", 12)

    objects = ["<< /Type /Catalog /Pages 2 0 R >>",
               "<< /Type /Pages /Kids [4 0 R 6 0 R] /Count 2 >>",
               "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    for n, ops in enumerate((page1, page2)):
        stream = "\n".join(ops)
        objects.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources "
                       f"<< /Font << /F1 3 0 R >> >> /Contents {5 + 2 * n} 0 R >>")
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    out, offsets = "%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("latin-1")


def _chunk_hash(doc) -> str:
    blob = "\x1e".join(f"{c.chunk_type}|{c.page_num}|{c.content}" for c in doc.chunks)
    return hashlib.sha256(blob.encode()).hexdigest()


def test_golden_chunks_are_stable():
    doc = docstruct.parse_bytes(_golden_pdf_bytes())
    assert len(doc.chunks) == _GOLDEN_N_CHUNKS
    assert _chunk_hash(doc) == _GOLDEN_SHA


def test_parse_is_deterministic():
    assert _chunk_hash(docstruct.parse_bytes(_golden_pdf_bytes())) == _chunk_hash(
        docstruct.parse_bytes(_golden_pdf_bytes())
    )


def _write(tmp_path, name, data: bytes):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_zero_byte_pdf_raises_docstruct_error(tmp_path):
    with pytest.raises(DocStructError):
        docstruct.parse(_write(tmp_path, "empty.pdf", b""))


def test_corrupt_pdf_raises_docstruct_error(tmp_path):
    with pytest.raises(DocStructError):
        docstruct.parse(_write(tmp_path, "corrupt.pdf", b"%PDF-1.4\ngarbage\n%%EOF"))


def test_truncated_pdf_never_hangs_or_crashes_uncaught(tmp_path):
    raw = _golden_pdf_bytes()
    truncated = _write(tmp_path, "truncated.pdf", raw[: len(raw) // 2])
    try:
        doc = docstruct.parse(truncated)
        assert isinstance(doc.chunks, list)  # empty Document is acceptable
    except DocStructError:
        pass  # a typed error is also acceptable; an uncaught crash is not
