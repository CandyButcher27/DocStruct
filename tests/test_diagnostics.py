import docstruct
from tests.raw_pdf import text, write_pdf

LETTER = b"/MediaBox[0 0 612 792]"
WORDS = (LETTER, text(72, 700, "some words on a page"))
BLANK = (LETTER, b"")


def _diagnostics(tmp_path, pages, **kwargs):
    return docstruct.parse(write_pdf(tmp_path / "d.pdf", pages), **kwargs).diagnostics


def test_pages_counts_blank_pages(tmp_path):
    diag = _diagnostics(tmp_path, [WORDS, BLANK, BLANK])
    assert diag["pages"] == 3
    assert diag["likely_scanned"]
    assert not _diagnostics(tmp_path, [WORDS, WORDS, BLANK])["likely_scanned"]


def test_document_without_text_parses_and_is_flagged(tmp_path):
    for _ in ("cold", "cached"):
        diag = _diagnostics(tmp_path, [BLANK], cache_dir=str(tmp_path / "cache"))
        assert (diag["pages"], diag["likely_scanned"], diag["n_chunks"]) == (1, True, 0)


def test_mostly_sideways_pages_are_reported(tmp_path):
    sideways = (LETTER + b"/Rotate 90", WORDS[1])
    stamp = b"BT /F1 9 Tf 0 1 -1 0 20 300 Tm (stamp) Tj ET\n"
    diag = _diagnostics(tmp_path, [WORDS, sideways, (LETTER, WORDS[1] + stamp), BLANK])
    assert diag["rotated_pages"] == [1]
    assert not diag["likely_scanned"]
    assert "rotated_pages" not in _diagnostics(tmp_path, [WORDS, BLANK])
