import json
from types import SimpleNamespace

from scripts.score_relations import compare, docling_structure, pmc_gold, score


def test_caption_targets(tmp_path):
    xml = tmp_path / "paper.xml"
    xml.write_text("""<article><body>
      <fig><label>Figure 3</label><caption>Cold front</caption></fig>
      <fig><label>Figure 4</label><caption>Pressure</caption></fig>
      <fig><label>Figure 5</label><caption>Wind</caption></fig>
      <table-wrap><label>Table 1</label><caption>Forecast</caption>
        <table><tr><td>rain</td></tr></table></table-wrap>
      <table-wrap><label>Table 2</label><caption>Observed</caption>
        <table><tr><td>snow</td></tr></table></table-wrap>
      <table-wrap><label>Table 3</label><caption>Map</caption><graphic/></table-wrap>
    </body></article>""")
    gold = pmc_gold(xml)
    elements = [
        ("c3", "caption", "Fig. 3 Cold front", 1),
        ("c4", "caption", "Figure 4 Pressure", 3),
        ("c5", "caption", "Figure 5 Wind", 3),
        ("f3", "figure", "", 2),
        ("f4", "figure", "", 3),
        ("f5", "figure", "", 3),
        ("a", "caption", "Table 1 Forecast", 4),
        ("b", "caption", "Table 3 Map", 4),
        ("t1", "table", "rain", 4),
        ("t2", "table", "snow", 4),
        ("t3", "table", "", 4),
    ]
    s = {"elements": [dict(id=i, type=k, text=t, page=p, bbox=[]) for i, k, t, p in elements]}

    def links(**pairs):
        s["relations"] = [{"type": "caption_of", "from": i, "to": j} for i, j in pairs.items()]
        return score(s, gold)

    wrong = links(c3="f4", c4="f5", c5="f5", a="t2")
    assert wrong["caption_of loose right"] == wrong["caption_of found"] == 4
    assert wrong["caption_of right"] == 0
    good = links(c3="f3", c4="f4", c5="f5", a="t1", b="t3")
    assert good["caption_of right"] == 5
    assert good["image skips"] == 1
    s["elements"][0]["text"] = "Figure 4 Cold front"
    assert links(c3="f3")["caption_of right"] == 0
    missed = score({"error": "failed"}, gold)
    assert missed["caption_of gold"] == 6
    assert missed["caption_of found"] == 0


def test_docling(tmp_path):
    def item(key, label, text="", **kwargs):
        return SimpleNamespace(self_ref=key, label=SimpleNamespace(value=label), text=text, prov=[], **kwargs)

    paragraph = "The increase across the entire study period is shown in Fig. 3."
    items = [
        item("h", "section_header", "Results", level=1),
        item("p", "text", paragraph),
        item("f", "picture", captions=[SimpleNamespace(cref="c")]),
        item("c", "caption", "Figure 3 Trend"),
        item("h2", "section_header", "Details", level=2),
        item("t", "table", data=SimpleNamespace(table_cells=[SimpleNamespace(text="rain")])),
    ]
    doc = SimpleNamespace(iterate_items=lambda **kwargs: zip(items, range(len(items))))
    s = docling_structure(doc, set())
    assert s["elements"][-1]["text"] == "rain"
    assert {"type": "caption_of", "from": "c", "to": "f"} in s["relations"]
    assert {"type": "section_of", "from": "h2", "to": "t"} in s["relations"]
    xml = tmp_path / "paper.xml"
    xml.write_text(f"""<article><body><sec><title>Results</title>
      <p>{paragraph[:-7]}<xref rid="fig">Fig. 3</xref>.</p>
      <fig id="fig"><label>Figure 3</label><caption>Trend</caption></fig></sec></body></article>""")
    counts = score(dict(s, tool="docling"), pmc_gold(xml))
    assert counts["section_of right"] == 1
    assert counts["refers_to right"] == 0
    assert counts["refers_to + rule right"] == 1


def test_paired_micro(tmp_path, capsys):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    hit = {"caption_of right": 1, "caption_of found": 1, "caption_of gold": 1}
    miss = {"caption_of gold": 3}
    a.write_text(json.dumps({"one": hit, "two": miss}))
    b.write_text(json.dumps({"two": miss, "one": hit}))
    compare(a, b)
    output = capsys.readouterr().out
    assert "A 0.400 B 0.400 B-A +0.000 95% [+0.000, +0.000]" in output
    assert "A 0.133 B 0.133" in output
