"""The layout rules for a Vilna-style page (rules.py, layout.py).
SYNTHETIC TEST FIXTURE - not a real text: blocks of ink stand for letters."""
import numpy as np

from hebrew_ocr_review import rules
from hebrew_ocr_review.layout import Page


def letters(g, top, x0, x1, h=30, seed=0):
    """One line of 'words' from x0 to x1, its top at `top`: each word strokes of ink (about half of it black), the
    gaps between words of random width (so they do not line up down the column); justified."""
    rng = np.random.default_rng(seed * 7 + top)
    x = x0
    while x < x1 - 30:
        e = min(x + int(rng.integers(50, 160)), x1)
        if x1 - e < 70:
            e = x1                                       # (a justified line: its last word ends at the column's edge)
        for sx in range(x, e - 3, 8):
            g[top + int(rng.integers(0, 4)):top + h - int(rng.integers(0, 4)), sx:sx + 4] = 0
        g[top:top + 4, x:e] = 0
        x = e + int(rng.integers(6, 12))


def vilna_page():
    """A side column each side (x 100-600, 1800-2300) and the main text in the middle (650-1750), 50 lines each."""
    g = np.full((3200, 2400), 255, np.uint8)
    for k in range(50):
        y = 200 + k * 54
        letters(g, y, 100, 600, seed=k)
        letters(g, y, 650, 1750, seed=100 + k)
        letters(g, y, 1800, 2300, seed=200 + k)
    return g


def test_the_middle_is_found_between_the_side_columns():
    P = Page(vilna_page())
    assert P.middle
    x0, _, x1, _ = P.middle["box"]
    assert 590 <= x0 <= 680 and 1700 <= x1 <= 1810
    assert P.in_middle([700, 400, 1700, 900]) > 0.9
    assert P.in_middle([1820, 400, 2280, 900]) < 0.05


def test_a_program_box_over_the_middle_keeps_only_the_column():
    g = vilna_page()
    regs, flags, about = rules.check_page(g, [{"box": [1500, 190, 2310, 2900], "note": "found by the program"}])
    assert len(regs) == 1
    x0, y0, x1, y1 = regs[0]["box"]
    assert x0 >= 1760 and x1 <= 2330           # (rule 1: nothing of the main text)
    assert y1 >= 2850                          # (rule 6: whole lines, the column down to the box's end)


def test_a_hand_box_in_the_middle_is_kept_and_flagged():
    g = vilna_page()
    hand = [{"box": [700, 400, 1700, 900], "note": "drawn by hand"}]
    regs, flags, about = rules.check_page(g, hand)
    assert [r["box"] for r in regs] == [[700, 400, 1700, 900]]   # (rule 7: kept as drawn)
    assert any(f["rule"] == 1 for f in flags)


def test_two_hand_boxes_in_one_column_with_text_between_are_flagged():
    g = vilna_page()
    hand = [{"box": [1790, 190, 2310, 700], "note": "drawn by hand"},
            {"box": [1790, 1500, 2310, 2000], "note": "drawn by hand"}]
    regs, flags, about = rules.check_page(g, hand)
    assert len(regs) == 2
    assert any(f["rule"] == 2 for f in flags)


def test_settings_default_from_the_areas():
    class Pr(dict):
        def printing(self, k):
            return next(p for p in self["printings"] if p["key"] == k)
    p = {"key": "a", "areas": {"mode": "heading", "heading_key": "שאנץ", "stop_headings": ["הגהות"]},
         "layout_rules": {"style": "vilna"}}
    s = rules.settings(Pr(printings=[p]), p)
    assert s["heading"] == ["שאנץ"] and s["stops"] == ["הגהות"]
    assert rules.settings(Pr(printings=[{"key": "b", "areas": {}}]), {"key": "b", "areas": {}}) is None


def test_a_box_outside_the_heading_run_is_left_out_and_flagged():
    """The commentary's heading on the right column (a short line, its 11th): a program box on the left column, which
    has no heading of its own and does not go on from the commentary's run, is another text: not read, flagged
    (rule 5)."""
    g = vilna_page()
    y = 200 + 10 * 54
    g[y - 5:y + 40, 1790:2310] = 255
    letters(g, y, 1950, 2040, seed=1)
    letters(g, y, 2060, 2150, seed=2)
    words = [{"t": "שאנץ", "box": [1950, y, 2040, y + 30]}, {"t": "תוספות", "box": [2060, y, 2150, y + 30]}]
    regs, flags, about = rules.check_page(
        g, [{"box": [1790, y - 10, 2310, 2900], "note": "found by the program"},
            {"box": [90, 1500, 610, 2900], "note": "found by the program"}], words, ["תוספותשאנץ"], [])
    assert about["headings"]
    assert any(r["box"][0] >= 1700 for r in regs)                   # (the column under the heading is read)
    left = [f for f in flags if f["rule"] == 5 and f["box"][2] <= 700]
    assert left and not left[0]["used"]                             # (the left box: flagged, not read)
    assert not any(r["box"][2] <= 700 for r in regs)
    assert not any(f["rule"] == 5 and f["box"][0] >= 1700 for f in flags)


def test_heading_words_set_apart_make_one_row():
    g = vilna_page()
    P = Page(g)
    l0 = P.lines[0]["box"]
    words = [{"t": "משפט", "box": [l0[0] + 10, l0[1], l0[0] + 60, l0[3]]},     # (right to left, as printed)
             {"t": "עין", "box": [l0[0] + 80, l0[1], l0[0] + 160, l0[3]]}]
    h = rules.heading_lines(P, words, [], ["עיןמשפט"])
    assert h and set(h.values()) == {"stop"}


def test_footnotes_at_a_column_foot_are_not_read():
    """The printer's notes under a column ("ג) ...", set apart from the text above): not the commentary."""
    g = vilna_page()
    P = Page(g)
    col = sorted([l for l in P.lines if l["box"][0] >= 1700], key=lambda l: l["box"][1])
    g[col[43]["box"][1] - 2:col[43]["box"][3] + 2, 1790:2310] = 255      # (a line's white above the notes)
    P = Page(g)
    col = sorted([l for l in P.lines if l["box"][0] >= 1700], key=lambda l: l["box"][1])
    row = [l for l in col if abs(l["box"][1] - col[43]["box"][1]) < 5]
    n = max(row, key=lambda l: l["box"][2])["box"]                       # (the row's first word, at its right)
    words = [{"t": "ג)", "box": [n[2] - 40, n[1], n[2], n[3]]}]
    blocks = rules.footnote_lines(P, words)
    notes = set().union(*blocks)
    top = col[43]["box"][1]
    assert {l["i"] for l in col if l["box"][1] >= top} <= notes
    assert not notes & {l["i"] for l in col if l["box"][1] < top}


def test_notes_under_a_column_ending_at_the_middle_of_the_page_are_found():
    """A column ending half way down the page, a printed rule under it and the notes under the rule ("א) ...")."""
    g = vilna_page()
    g[200 + 20 * 54 - 10:200 + 22 * 54 - 4, 1790:2310] = 255             # (the column ends after 20 lines ...)
    g[200 + 21 * 54 + 10:200 + 21 * 54 + 13, 2000:2300] = 0              # (... a printed rule ...)
    g[200 + 26 * 54 - 4:, 1790:2310] = 255                               # (... four lines of notes under it)
    P = Page(g)
    col = sorted([l for l in P.lines if l["box"][0] >= 1700 and not l["rule"]], key=lambda l: l["box"][1])
    top = next(l for l in col if l["box"][1] > 200 + 21 * 54)["box"][1]
    n = max((l for l in col if abs(l["box"][1] - top) < 5), key=lambda l: l["box"][2])["box"]   # (the row's right)
    blocks = rules.footnote_lines(P, [{"t": "א)", "box": [n[2] - 40, n[1], n[2], n[3]]}])
    notes = set().union(*blocks) if blocks else set()
    assert {l["i"] for l in col if l["box"][1] >= top} <= notes
    assert not notes & {l["i"] for l in col if l["box"][1] < top}


def test_an_area_that_takes_in_the_notes_below_its_commentary_is_flagged():
    notes = [[140, 3129, 412, 3170], [143, 3181, 452, 3218]]
    long_area = [{"box": [111, 1887, 471, 4365]}]
    short_area = [{"box": [111, 1887, 471, 3125]}]
    fl = rules.areas_running_into_notes(long_area, notes)
    assert len(fl) == 1 and fl[0]["rule"] == 6 and "2 line" in fl[0]["why"]
    assert rules.areas_running_into_notes(short_area, notes) == []
