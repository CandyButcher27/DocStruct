import pytest

from docstruct.eval.markup import strip_markup
from docstruct.eval.relevance import is_relevant


@pytest.mark.parametrize("raw, plain", [
    (r"MonoNMT [8] & 67.73 & $65.06^{*}$ \\", "MonoNMT [8] 67.73 65.06"),
    (r"\multicolumn{2}{c}{Net income} & \$ & 14,300", "Net income 14,300"),
    (r"loans & $2.16 \%$", "loans 2.16%"),
    ("| Year | Growth |\n|---|:---:|\n| 2024 | 40% |", "Year Growth 2024 40%"),
    ("<table><tr><td>R&amp;D</td><td>12</td></tr></table>", "R D 12"),
    ("p <0.05 and q> 3", "p <0.05 and q> 3"),
    ("The company grew by 3-4 points (net).", "The company grew by 3-4 points (net)."),
    ("", ""),
])
def test_strip_markup(raw, plain):
    assert strip_markup(raw) == plain


def test_stripping_is_stable():
    once = strip_markup(r"\begin{tabular}{lcc} A & $\mathbf{9.1}$ \\ \hline \end{tabular}")
    assert once == "A 9.1" == strip_markup(once)


def test_row_matches_table_only_after_cleaning():
    gold, chunk = r"MonoNMT & $67.73$ & $64.18^{*}$ \\", "| MonoNMT | 67.73 | 64.18 |"
    assert not is_relevant(chunk, gold)
    assert is_relevant(strip_markup(chunk), strip_markup(gold))
    assert not is_relevant(strip_markup("| BiNMT | 12.1 | 9.4 |"), strip_markup(gold))
