from docstruct.geometry.detector import _group_lines_into_blocks, _Line


def _line(i, size, n_words=10, bold=False):
    top = 100 + 14 * i
    return _Line([{}] * n_words, 72, 300, top, top + 12, size, bold, f"line {i}")


def _kinds(lines):
    return [(b["kind"], len(b["lines"])) for b in _group_lines_into_blocks(lines, 8.0, 12.0)]


def test_paragraph_on_a_page_of_small_print_is_not_a_heading():
    assert _kinds([_line(i, 10) for i in range(7)]) == [("body", 7)]


def test_heading_above_such_a_paragraph_stays_a_heading():
    assert _kinds([_line(0, 12, 1, bold=True)] + [_line(i, 10) for i in range(1, 7)]) == [("header", 1), ("body", 6)]


def test_title_of_several_lines_stays_a_heading():
    assert _kinds([_line(i, 16, 6) for i in range(3)]) == [("header", 3)]
