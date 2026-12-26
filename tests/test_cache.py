import json
import threading

import pytest

from docstruct.cache.block_cache import BlockCache, blocks_from_json, blocks_to_json
from docstruct.schema import Block, ConfidenceBreakdown, Proposal
from docstruct.cache.pdf_cache import (
    ProposalCache,
    file_hash,
    layout_config_fingerprint,
    proposals_from_json,
    proposals_to_json,
)
from tests.conftest import make_bbox


def _props():
    return [
        Proposal("text", 0.7, make_bbox(0, 0, 10, 10), 0, "geo_0_0", reading_order=3),
        Proposal("table", 0.8, make_bbox(20, 20, 40, 40), 1, "geo_1_0"),
    ]


def test_proposal_json_roundtrip():
    props = _props()
    restored = proposals_from_json(proposals_to_json(props))
    assert restored == props


def test_file_hash_stable_and_content_sensitive(tmp_path):
    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    a.write_bytes(b"hello")
    b.write_bytes(b"hello")
    assert file_hash(str(a)) == file_hash(str(b))
    b.write_bytes(b"world")
    assert file_hash(str(a)) != file_hash(str(b))


def test_cache_set_get_roundtrip(tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    cache = ProposalCache(str(tmp_path / "cache"))
    assert cache.get(str(pdf)) is None
    cache.set(str(pdf), _props())
    restored = cache.get(str(pdf))
    assert restored is not None
    assert [p.label for p in restored] == ["text", "table"]


def _block(**kw):
    return Block(make_bbox(0, 0, 10, 10), "header", ConfidenceBreakdown(0.65, 0.39), 0,
                 "block_0000", text="word " * 2000, **kw)


@pytest.mark.parametrize("cls, args", [
    (ProposalCache, (_props() * 500,)),
    (BlockCache, ([_block()] * 100, {})),
])
def test_parallel_writers_share_a_cache_dir(tmp_path, cls, args):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    cache = cls(str(tmp_path / "cache"))
    errors = []

    def work():
        try:
            for _ in range(15):
                cache.set(str(pdf), *args)
                cache.get(str(pdf))
        except Exception as err:
            errors.append(repr(err))

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert cache.get(str(pdf)) is not None
    assert [p.suffix for p in (tmp_path / "cache").iterdir()] == [".json"]


@pytest.mark.parametrize("cls, args", [(ProposalCache, (_props(),)), (BlockCache, ([_block()], {}))])
def test_corrupt_entry_is_a_miss(tmp_path, cls, args):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    cache = cls(str(tmp_path / "cache"))
    cache.set(str(pdf), *args)
    (entry,) = (tmp_path / "cache").iterdir()
    entry.write_bytes(entry.read_bytes()[:40])
    assert cache.get(str(pdf)) is None


def test_block_json_roundtrip_keeps_every_field():
    blocks = [_block(reading_order=3, caption_target_id="block_0001", table_data=[["a", ""]],
                     table_spans=[dict(row=0, column=0, rows=1, columns=2)], header_rows=1,
                     font_size=12.5, is_bold=True)]
    assert blocks_from_json(blocks_to_json(blocks)) == blocks


@pytest.mark.parametrize("module", ["docstruct", "pdfplumber", "pdfminer"])
def test_cache_key_changes_with_the_code_version(monkeypatch, module):
    before = layout_config_fingerprint()
    monkeypatch.setattr(f"{module}.__version__", "9.9.9")
    assert layout_config_fingerprint() != before
