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


def test_body_size_heading_changes_face_before_prose():
    lines = [_line(i, 8) for i in range(3)]
    lines[0].bottom = 108
    for line, text in zip(lines, ["Plans for Expansion", "We expect the next quarter to", "bring further growth."]):
        line.text = text
        line.words = [{"fontname": "Serif"} for _ in text.split()]
    assert _kinds(lines) == [("body", 3)]
    for face in ("Sans", "Sans-Italic"):
        for word in lines[0].words:
            word["fontname"] = face
        assert _kinds(lines) == [("title", 1), ("body", 2)]
    lines[0].x0 = 130
    assert _kinds(lines) == [("body", 3)]
    lines[0].x0 = 72
    for line in lines[1:]:
        for word in line.words:
            word["fontname"] = "Serif-Italic"
    assert _kinds(lines) == [("body", 3)]


def test_larger_face_above_smaller_text():
    lines = [_line(0, 8, 1), _line(1, 7)]
    lines[0].text = "Syntax:"
    lines[0].words = [{"fontname": "Sans"}]
    lines[0].x1 = 100
    lines[1].words = [{"fontname": "Mono"}] * 10
    assert _kinds(lines) == [("title", 1), ("body", 1)]
    lines[1].size = 8
    assert _kinds(lines) == [("body", 2)]


def test_body_size_italic_term_is_not_a_plain_heading():
    term = _line(0, 8, 1)
    term.text = "Bandwidth"
    term.x1 = 125
    term.words = [{"fontname": "Serif-It"}]
    definition = _line(1, 8)
    definition.x0 += 12
    assert _kinds([term, definition]) == [("body", 2)]
    term.text = "2. Bandwidth"
    assert _kinds([term, definition])[0] == ("title", 1)


def test_wrapped_bold_heading_ends_before_regular_text():
    lines = [_line(0, 8, bold=True), _line(1, 8, bold=True), _line(2, 8)]
    for line, text in zip(lines, ["When a connection to the server", "cannot be established", "Restart the service."]):
        line.text = text
        line.words = [{"fontname": "Sans-Bold" if line.bold else "Sans"} for _ in text.split()]
    assert _kinds(lines) == [("header", 2), ("body", 1)]
    lines[2].x0 -= 20
    assert _kinds(lines) == [("body", 3)]
    lines[2].x0 += 20
    lines[1].x0 += 20
    assert _kinds(lines) == [("body", 3)]


def _scan(*rows):
    return [
        _Line([{"drawn": None}] * len(text.split()), 72, 300, top, top + 10, size, False, text)
        for top, size, text in rows
    ]


def test_wrapped_heading_of_a_scan_is_one_heading():
    lines = _scan(
        (100, 11.5, "Institute of Heart and Lung"), (111, 10.8, "Research; Notice of Meeting"),
        (130, 10, "Pursuant to section 10 of the"), (141, 10, "act, notice is hereby given of"),
        (152, 10, "the following meeting."),
    )
    found = _group_lines_into_blocks(lines, 10.0, 10.0)
    assert [(b["kind"], len(b["lines"])) for b in found] == [("header", 2), ("body", 3)]


def test_large_line_of_a_scan_that_goes_on_below_is_text():
    lines = _scan((100, 14, "Health officials recom-"), (110, 10, "mend frequent washing"), (121, 10, "of the hands."))
    assert [b["kind"] for b in _group_lines_into_blocks(lines, 10.0, 10.0)] == ["body"]


def test_last_line_at_the_page_edge_is_a_block_of_its_own():
    lines = _scan((700, 10, "The last words of the page."), (725, 10, "Lecture notes 12"))
    assert len(_group_lines_into_blocks(lines, 10.0, 12.0, 792)) == 2
    assert len(_group_lines_into_blocks(lines, 10.0, 12.0, 1200)) == 1


def test_title_of_several_lines_stays_a_heading():
    assert _kinds([_line(i, 16, 6) for i in range(3)]) == [("header", 3)]
