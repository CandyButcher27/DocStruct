import pytest

import docstruct
from tests.raw_pdf import text, write_pdf


def _blocks(tmp_path, content, rotate=False):
    attrs = b"/MediaBox[0 0 600 800]"
    if rotate:
        attrs = b"/MediaBox[0 0 800 600]/Rotate 90"
        content = b"0 1 -1 0 800 0 cm\n" + content
    return docstruct.parse(write_pdf(tmp_path / "sample.pdf", [(attrs, content)])).blocks


def _rows():
    return b"".join(
        text(60, y, left) + text(260, y, right)
        for y, left, right in [(680, "Item", "Cost"), (650, "Oak", "12"), (620, "Ash", "19")]
    )


@pytest.mark.parametrize("above", [True, False])
def test_ruled_caption(tmp_path, above):
    y = 730 if above else 570
    content = b"50 600 400 100 re S 250 600 m 250 700 l S 50 666 m 450 666 l S 50 636 m 450 636 l S\n"
    content += b"50 %d m 50 %d l 450 %d l 450 %d l S\n" % (700 if above else 600, y, y, 700 if above else 600)
    blocks = _blocks(tmp_path, content + text(60, y - 20 if above else y + 10, "Table 4 Costs") + _rows())
    table, = [b for b in blocks if b.label == "table"]
    caption, = [b for b in blocks if b.label == "caption"]
    assert caption.caption_target_id == table.block_id
    assert caption.text == "Table 4 Costs"
    assert "Table" not in table.text
    assert table.table_data == [["Item", "Cost"], ["Oak", "12"], ["Ash", "19"]]


def _bands():
    return b"".join(
        b"%d %d m %d %d l %d %d l %d %d.1 l h f\n" % (a, y, b, y, b, y + 1, a, y + 1)
        for y in (700, 666, 600) for a, b in ((50, 249), (251, 450))
    )


@pytest.mark.parametrize("rotate", [False, True])
def test_captioned_bands(tmp_path, rotate):
    content = text(55, 760, "Running head") + text(55, 717, "Table 1. Costs") + _bands() + _rows()
    blocks = _blocks(tmp_path, content + b"1 0 0 1 0 -180 cm\n" + content.replace(b"Table 1", b"Table 2"), rotate)
    tables = sorted((b for b in blocks if b.label == "table"), key=lambda b: b.bbox.y0)
    captions = sorted((b for b in blocks if b.label == "caption"), key=lambda b: b.bbox.y0)
    assert len(tables) == 2
    assert [c.caption_target_id for c in captions] == [t.block_id for t in tables]
    for table in tables:
        assert "Running" not in table.text and "Table" not in table.text
        assert table.text.count("Oak") == table.text.count("Ash") == 1


@pytest.mark.parametrize("content", [
    text(60, 680, "Chart") + text(60, 650, "10") + text(60, 620, "0") + text(250, 620, "20"),
    b"".join(text(x, y, "The passage continues here.") for x in (60, 260) for y in (680, 650, 620)),
])
def test_decorated_text_is_not_a_table(tmp_path, content):
    assert all(b.label != "table" for b in _blocks(tmp_path, _bands() + content))



def test_running_header_above_text_table(tmp_path):
    content = text(60, 750, "Running head") + text(300, 750, "Issue 10") + text(60, 730, "Table 3. Prices")
    content += text(60, 710, "Product") + text(180, 710, "Low") + text(300, 710, "High")
    for i, item in enumerate(("Maple", "Birch", "Beech", "Elm")):
        y = 690 - i * 20
        content += text(60, y, item) + text(180, y, str(i + 12)) + text(300, y, str(i + 24))
    blocks = _blocks(tmp_path, content)
    table, = [b for b in blocks if b.label == "table"]
    caption, = [b for b in blocks if b.label == "caption"]
    assert caption.caption_target_id == table.block_id
    assert caption.text == "Table 3. Prices"
    assert table.text.startswith("Product")
    for word in ("Running", "Issue", "Prices", "Maple", "Elm"):
        assert sum((b.text or "").count(word) for b in blocks) == 1
