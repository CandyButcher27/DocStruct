import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import ab  # noqa: E402
import fetch_mmlongbench as mml  # noqa: E402
import fetch_uda as uda  # noqa: E402
import score_order  # noqa: E402
from corpus_tools import Locator, has_text_layer  # noqa: E402

FILLER = "nothing of interest happens in this sentence number {} at all. "
QUOTE = "The encoder was trained on two million sentence pairs collected from the web."


def pages(*bodies):
    return ["".join(FILLER.format(f"{n}{i}") for i in range(20)) + b for n, b in enumerate(bodies)]


def test_a_quote_is_found_despite_a_hyphen_break_and_a_dropped_citation():
    find = Locator(pages("", QUOTE.replace("sentence", "sen-\ntence").replace("collected", "[12] collected"), ""))
    assert find.page(QUOTE) == 1
    assert find.page("The decoder was never evaluated on any of the held out languages.") is None


def test_the_paragraph_settles_which_copy_of_a_repeated_sentence_is_meant():
    paragraph = "Section four describes how the corpus was built and cleaned by hand. " + QUOTE
    find = Locator(pages(QUOTE, "", paragraph))
    assert find.page(QUOTE, paragraph) == 2


def test_text_layer_rule_rejects_a_scan_with_a_born_digital_cover():
    assert has_text_layer(["x" * 500] * 9 + [""])
    assert not has_text_layer(["x" * 500] + [""] * 9)


def paper_question(*annotators):
    return {"q_uid": "u", "question": "q?", "evidence": [
        {"raw_evidence": raw, "highlighted_evidence": marked} for raw, marked in annotators]}


def test_paper_evidence_uses_the_first_annotator_and_refuses_figures():
    good = ([QUOTE + " BIBREF3"], [QUOTE + " BIBREF3"])
    assert uda.paper_evidence(paper_question(([], []), good, (["other"], ["other"]))) == [(QUOTE, QUOTE)]
    floats = (["FLOAT SELECTED: Table 2"], ["FLOAT SELECTED: Table 2"])
    assert uda.paper_evidence(paper_question(floats, good)) is None
    assert uda.paper_evidence(paper_question(([], []))) is None


def test_report_evidence_is_text_only_and_undoes_the_tokenizer():
    q = {"evidence": {"text_1": "the company 2019s margin rose 2.05% ( 2.05 % ) to $ 3.8 million ."}}
    assert uda.report_evidence(q) == [("the company's margin rose 2.05% to $3.8 million.", "")]
    assert uda.report_evidence({"evidence": {"text_1": "a", "table_2": "b"}}) is None


def test_uda_rows_keep_a_question_whole_or_drop_it():
    other = "A second experiment removed the pretraining stage and accuracy fell by nine points."
    found = paper_question(([QUOTE, other], [QUOTE, other]))
    lost = {**paper_question(([QUOTE, "x"], [QUOTE, "This sentence was cut from the published version."])), "q_uid": "v"}
    rows, dropped = uda.rows_for("d", [found, lost], uda.paper_evidence, pages(QUOTE, other), "papers")
    assert [(r["source_chunk_id"], r["page_num"]) for r in rows] == [("u", 0), ("u", 1)]
    assert dropped["not found in the PDF"] == 1 and uda.multipage(rows) == 1


def test_mmlongbench_rows_are_zero_based_and_drop_unusable_questions():
    def q(pages, sources="['Table']", answer="5"):
        return {"question": "q", "answer": answer, "evidence_pages": pages, "evidence_sources": sources}
    qs = [q("[3, 1]"), q("[1]", answer="Not answerable"), q("[]"), q("[9]"), q("[2]", "['Table', 'Chart']")]
    rows = mml.rows_for("d.pdf", list(enumerate(qs)), 5)
    assert [(r["source_chunk_id"][-1], r["page_num"], r["domain"]) for r in rows] == [
        ("0", 0, "text or table"), ("0", 2, "text or table"), ("4", 1, "chart or figure")]
    assert mml.kind_of(["Pure-text (Plain-text)", "Generalized-text (Layout)"]) == "layout"


@pytest.mark.parametrize("corpus", ["uda", "mmlongbench"])
def test_committed_gold_matches_its_manifest(corpus):
    gold = json.loads((ROOT / "data" / "qa" / f"{corpus}.json").read_text(encoding="utf-8"))
    size = {m["file"]: m["pages"] for m in json.loads((ROOT / "reports" / f"{corpus}_manifest.json").read_text(encoding="utf-8"))}
    assert {g["source_doc"] for g in gold} == set(size)
    assert all(0 <= g["page_num"] < size[g["source_doc"]] for g in gold)


def plan(tmp_path, monkeypatch, corpora):
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    ab.write(tmp_path / "ab.json", {"base": "main", "candidate": "HEAD", "limit": 2, "corpora": corpora,
                                    "shards": {"uda": 2, "mmlongbench": 1, "financebench": 3}})

    class Args:
        config, data, out = tmp_path / "ab.json", tmp_path, tmp_path / "plan.json"
        base_sha = candidate_sha = "x"
    ab.plan(Args)
    return ab.read(Args.out)


def test_a_run_can_use_only_some_corpora_and_plans_without_their_pdfs(tmp_path, monkeypatch):
    p = plan(tmp_path, monkeypatch, ["uda"])
    assert list(p["corpora"]) == ["uda"]

    class Args:
        plan, corpus, shard, out = tmp_path / "plan.json", "uda", 1, tmp_path / "docs.json"
    ab.shard_docs(Args)
    assert ab.read(Args.out) == [d for d, v in p["corpora"]["uda"].items() if v["shard"] == 1] != []
    with pytest.raises(SystemExit, match="nope"):
        plan(tmp_path, monkeypatch, ["nope"])


def test_page_only_corpus_reports_page_mode_and_the_slices_by_evidence(tmp_path, monkeypatch):
    gold = [{"source_doc": "a.pdf", "source_chunk_id": q, "question": q, "page_num": p, "domain": d}
            for q, p, d in (("q1", 0, "text or table"), ("q1", 1, "text or table"), ("q2", 0, "chart or figure"))]
    monkeypatch.setattr(ab, "gold_path", lambda c: tmp_path / "gold.json")
    ab.write(tmp_path / "gold.json", gold)
    ab.write(tmp_path / "plan.json", {"base": "x", "candidate": "x", "config": {"base": "m", "candidate": "m"},
                                      "corpora": {"mmlongbench": {"a.pdf": {"pages": 2, "shard": 0}}}})
    rows = [{"doc": "a.pdf", "source_id": g["source_chunk_id"], "question": g["question"], "page_num": g["page_num"],
             "hyb_rr": 1.0, "hyb_recall": float(g["page_num"] == 0),
             "hyb_recall_1000w": 0.0, "hyb_recall_2000w": 0.0} for g in gold]
    ok = {"seconds": 1.0, "error": None, "sha": "s"}
    ab.write(tmp_path / "shards/shard-mmlongbench-0.json", {
        "corpus": "mmlongbench", "shard": 0, "docs": {"a.pdf": {"pages": 2, "base": ok, "candidate": ok}},
        "rows": {r: {"page": rows} for r in ab.REFS}})

    class Args:
        plan, shards, out_dir = tmp_path / "plan.json", tmp_path / "shards", tmp_path / "out"
    assert ab.summary(Args) == 0
    res = ab.read(tmp_path / "out/summary.json")["corpora"]["mmlongbench"]
    assert set(res["metrics"]) == {"page/base", "page/candidate"}
    n = {p["slice"]: (p["n"], p["base"]) for p in res["paired"] if p["metric"] == "All-evidence@5"}
    assert n["text or table, 2+ pages"] == (1, 0.0) and n["chart or figure"] == (1, 1.0)
    assert "chart or figure, 2+ pages" not in n
    assert "not applicable" in (tmp_path / "out/summary.md").read_text(encoding="utf-8")


def test_order_tests_tell_wrong_order_from_missing_text():
    test = {"before": "alpha beta gamma delta", "after": "one two three four", "max_diffs": 2}
    page = score_order.squash("Alpha beta gam-\nma delxa and then One, two three four.")
    assert score_order.outcome(test, page) == "pass"
    assert score_order.outcome({**test, "before": test["after"], "after": test["before"]}, page) == "wrong order"
    assert score_order.outcome(test, "alphabetagammadelta") == "lost"
    assert score_order.fuzzy_start("abcdefgh", "xxabcxefghxx", 1) == 2
    assert score_order.fuzzy_start("abcdefgh", "xxabxxxxghxx", 1) is None
