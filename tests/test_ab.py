import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("ab", Path(__file__).parent.parent / "scripts" / "ab.py")
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)


def test_shards_balance_pages_and_keep_every_document():
    pages = {"huge": 500, "a": 100, "b": 100, "c": 100, "d": 100, "e": 100}
    shards = ab.assign_shards(pages, 2)
    assert set(shards) == set(pages)
    assert [s for d, s in shards.items() if d != "huge"] == [1 - shards["huge"]] * 5


def _setup(tmp_path, monkeypatch, candidate_error=None, lose_shard=False):
    gold = [{"source_doc": d, "source_chunk_id": d, "question": "q", "page_num": p,
             "question_type": "t"} for d in ("a.pdf", "b.pdf") for p in (1, 2)]
    monkeypatch.setattr(ab, "gold_path", lambda c: tmp_path / "gold.json")
    ab.write(tmp_path / "gold.json", gold)
    plan = {"base": "x", "candidate": "x" if candidate_error is None else "y",
            "config": {"base": "main", "candidate": "c"},
            "corpora": {"fb": {d: {"pages": 9, "shard": i} for i, d in enumerate(("a.pdf", "b.pdf"))}}}
    ab.write(tmp_path / "plan.json", plan)
    for i, doc in enumerate(("a.pdf", "b.pdf")):
        if lose_shard and i:
            continue
        ok = {"seconds": 2.0, "error": None, "sha": "s", "n_chunks": 3, "coverage": 1.0, "duplication": 1.0}
        failed = i == 1 and candidate_error
        rows = [{"doc": doc, "source_id": doc, "question": "q", "page_num": p,
                 "hyb_rr": 1.0, "hyb_recall": 1.0, "context_words": 10,
                 "hyb_recall_1000w": 1.0, "hyb_recall_2000w": 1.0} for p in (1, 2)]
        ab.write(tmp_path / f"shards/shard-fb-{i}.json", {
            "corpus": "fb", "shard": i,
            "docs": {doc: {"pages": 9, "base": ok,
                           "candidate": {"seconds": 60, "error": candidate_error} if failed else ok}},
            "rows": {"base": {m: rows for m in ab.MODES},
                     "candidate": {m: [] if failed else rows for m in ab.MODES}}})

    class Args:
        plan = tmp_path / "plan.json"
        shards = tmp_path / "shards"
        out_dir = tmp_path / "out"
    code = ab.summary(Args)
    return code, json.loads((tmp_path / "out/summary.json").read_text(encoding="utf-8"))["corpora"]["fb"]


def test_a_timed_out_document_scores_zero_and_is_listed(tmp_path, monkeypatch):
    _, res = _setup(tmp_path, monkeypatch, "timeout after 60s")
    assert res["metrics"]["span/candidate"]["mrr"] == 0.5
    assert res["metrics"]["span/candidate"]["all_evidence_multipage"] == 0.5
    assert res["metrics"]["span/base"]["mrr"] == 1.0
    assert [(f["doc"], f["ref"]) for f in res["failures"]] == [("b.pdf", "candidate")]
    assert all(p["diff"] == 0 and p["n"] == 1 for p in res["paired_common_docs"])


def test_a_lost_shard_fails_its_documents_on_both_refs(tmp_path, monkeypatch):
    _, res = _setup(tmp_path, monkeypatch, lose_shard=True)
    assert {(f["doc"], f["ref"]) for f in res["failures"]} == {("b.pdf", "base"), ("b.pdf", "candidate")}
    assert res["metrics"]["span/base"]["rows"] == 4


def test_a_clean_a_a_run_passes(tmp_path, monkeypatch):
    code, res = _setup(tmp_path, monkeypatch)
    assert code == 0 and res["changed_docs"] == []
