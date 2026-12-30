"""SYNTHETIC TEST FIXTURE - not a real text: made-up letters."""
import random

import numpy as np
import pytest

from hebrew_ocr_review import outline, parts, whose
from hebrew_ocr_review.areas import ngrams


def words(seed, n):
    r = random.Random(seed)
    return ["".join(r.choice("אבגדהזחטכלמנסעפצקרשת") for _ in range(4)) for _ in range(n)]


def texts(*ws):
    return [(ngrams(w), ngrams(w, 3)) for w in ws]


def test_a_block_is_told_by_its_words_and_parted_where_they_change():
    a, b, none = words(1, 60), words(2, 60), words(3, 60)
    t = texts(a, b)
    lines = [a[i:i + 8] for i in (0, 8, 16)] + [b[i:i + 8] for i in (0, 8, 16)] + [none[i:i + 8] for i in (0, 8, 16)]
    assert whose.told([whose.share(w, t) for w in lines]) == [0] * 3 + [1] * 3 + [-1] * 3


def test_a_short_quotation_does_not_change_whose_a_block_is():
    a, mine = words(1, 60), words(3, 60)
    lines = [mine[:8], mine[8:11] + a[:5], mine[16:24], mine[24:32]]
    assert whose.told([whose.share(w, texts(a)) for w in lines]) == [-1] * 4


def test_with_no_known_text_on_the_page_nothing_is_told():
    assert whose.told([(np.zeros(0), 7), (np.zeros(0), 7)]) == [-1, -1]


def column(x0, x1, y0, n, h=20):
    return [[x0, y0 + h * i, x1, y0 + h * i + 14] for i in range(n)]


def test_a_column_that_turns_narrower_is_one_shape_with_a_step():
    s, = outline.shapes(column(100, 500, 0, 6) + column(300, 500, 120, 6))
    assert [(r[0], r[2]) for r in s["rows"]] == [(100, 500), (300, 500)]
    assert len(outline.poly(s["rows"])) == 8


def test_a_short_last_line_and_an_indent_make_no_step():
    b = column(100, 500, 0, 8)
    b[0][2], b[-1][0] = 460, 380
    s, = outline.shapes(b)
    assert [(r[0], r[2]) for r in s["rows"]] == [(100, 500)]


def test_two_columns_are_never_joined():
    b = column(100, 290, 0, 5) + column(310, 500, 0, 5)
    assert len(outline.shapes(b, [0] * 5 + [1] * 5)) == 2


@pytest.mark.parametrize("lines", [[], [[0, 0, 50, 14]]])
def test_few_lines(lines):
    assert len(outline.shapes(lines)) == len(lines)


def book(who, words, heading, k):
    b = type("B", (), {})()
    b.who, b.words, b.ch, b.far = map(np.array, (who, words, heading, [0] * len(who)))
    b.v = {"k": np.array(k, float)}
    return b


def test_a_known_text_is_ruled_out_but_not_a_note_of_quotations_under_the_part_s_own_heading():
    #          the example page: ours, another's | the others: another's, a note all quotation, a long text of another's
    b = book([-1, 0, 0, 0, 0], [30, 40, 40, 20, 300], [7, -1, -1, 7, 7], [100, 200, 200, 80, 900])
    on, chosen = np.array([1, 1, 0, 0, 0], bool), np.array([1, 0, 0, 0, 0], bool)
    assert parts.others_words(b, on, chosen).tolist() == [False, True, True, False, True]


def test_the_part_may_itself_be_a_known_text():
    b = book([0, 0], [40, 40], [-1, -1], [100, 100])
    assert not parts.others_words(b, np.array([True, False]), np.array([True, False])).any()


def test_an_outline_has_a_step_and_takes_in_no_neighbour():
    mine, other = column(100, 500, 0, 6) + column(300, 500, 120, 6), column(100, 280, 120, 6)
    p = {"f": 1., "W": 600, "H": 400, "lines": [{"box": b, "k": 20} for b in mine + other],
         "blocks": [[list(range(12))], [list(range(12, 18))]]}
    o, = parts.outlines(p, [0])
    assert len(o["poly"]) == 8
    import cv2
    q = np.array(o["poly"], np.float32)
    inside = [cv2.pointPolygonTest(q, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), False) > 0 for b in mine + other]
    assert inside == [True] * 12 + [False] * 6
