"""A foot set in two columns (rules.foot_columns).  SYNTHETIC TEST FIXTURE - not a real text: blocks of ink."""
import numpy as np

from hebrew_ocr_review import rules
from hebrew_ocr_review.layout import Page
from test_rules import letters


def test_a_foot_in_two_columns_is_read_a_column_at_a_time_after_both_sides():
    g = np.full((3400, 2400), 255, np.uint8)
    for k in range(48):
        y = 200 + k * 54
        letters(g, y, 100, 600, seed=k)
        letters(g, y, 650, 1750, seed=100 + k)
        letters(g, y, 1800, 2300, seed=200 + k)
    for k in range(7):
        letters(g, 2830 + k * 54, 100, 1160, seed=300 + k)
        letters(g, 2830 + k * 54, 1230, 2300, seed=400 + k)
    P = Page(g)
    right, left = {"box": [1790, 190, 2310, 2780]}, {"box": [90, 190, 610, 2780]}
    got = [r["box"] for r in rules.foot_columns(g, [right, {"box": [90, 2815, 2310, 3210]}, left], P)]
    assert got[:2] == [right["box"], left["box"]] and len(got) == 4
    assert got[2][0] > 1150 and got[3][2] < 1240
