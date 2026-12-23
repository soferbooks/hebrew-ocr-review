"""Snapping boxes to whole lines (snap.py).
SYNTHETIC TEST FIXTURE - not a real text: blocks of ink stand for letters."""
import numpy as np

from hebrew_ocr_review import snap


def letters(g, top, x0, x1, h=36, seed=0):
    """One line of 'letters' (ink blocks of height h) from x0 to x1, its top at `top`."""
    rng = np.random.default_rng(seed + top)
    x = x0
    while x < x1 - 20:
        w = int(rng.integers(12, 26))
        e = min(x + w, x1)
        s = max(3, h // 7)                               # (a letter's strokes: a bar at the top, a stem at the side)
        g[top:top + s, x:e] = 0
        g[top:top + h, max(x, e - s):e] = 0
        if rng.random() < 0.5:
            g[top + h - s:top + h, x:e] = 0
        x += w + int(rng.integers(6, 12))


def page(heading=True, rule=False, catchword=False, lines=8, pitch=56):
    """A page with a heading of larger letters, under it a column of `lines` lines of text from x 200 to 1400, and
    below them a blank, a printed rule or a catchword, then other text."""
    g = np.full((2000, 1800), 255, np.uint8)
    if heading:
        letters(g, 300, 600, 1000, h=70)                 # the heading: larger letters
    top = 420
    for k in range(lines):
        letters(g, top + k * pitch, 200, 1400, seed=k)
    end = top + lines * pitch
    if rule:
        g[end + 10:end + 14, 200:1400] = 0                # a printed rule, then more text right under it
        letters(g, end + 30, 200, 1400, seed=99)
    else:
        letters(g, end + 160, 200, 1400, seed=98)         # other text after a wide blank
    if catchword:
        letters(g, end, 210, 330, seed=97)                # a short word at the left end under the last line
    return g, top, end


def ys_inside(g, box, top, n, pitch=56):
    """Which of the n lines (by the middle of their letters) are inside the box."""
    return [k for k in range(n) if box[1] <= top + k * pitch + 18 <= box[3]]


def test_a_box_short_at_both_ends_takes_in_whole_lines():
    g, top, end = page()
    box = [200, top + 56 - 10, 1400, top + 5 * 56 + 25]   # cuts lines 1 and 5 through their letters; misses 0, 6, 7
    new, info = snap.snap_box(g, box)
    assert ys_inside(g, new, top, 8) == list(range(8))
    assert new[1] > 300 + 70 and new[3] < end + 160       # not into the heading, not into the text after the blank
    assert info["up"] == 1 and info["down"] == 2


def test_no_more_than_a_line_up_and_two_down():
    g, top, end = page()
    new, info = snap.snap_box(g, [200, top + 3 * 56 - 5, 1400, top + 4 * 56 + 40])
    assert ys_inside(g, new, top, 8) == [2, 3, 4, 5, 6]
    assert info["why_up"] == info["why_down"] == "as far as it goes"


def test_a_heading_in_the_middle_stops_the_top():
    g, top, end = page(heading=False)
    letters(g, top - 70, 650, 950)                       # a short line in the middle, a line's height above
    new, info = snap.snap_box(g, [200, top - 5, 1400, end])
    assert new[1] > top - 70 + 36 and info["why_up"].startswith("a heading")


def test_stops_at_a_printed_rule():
    g, top, end = page(rule=True)
    new, info = snap.snap_box(g, [200, top + 3 * 56, 1400, top + 6 * 56])
    assert new[3] < end + 10
    assert ys_inside(g, new, top, 8)[-1] == 7


def test_a_catchword_is_left_out():
    g, top, end = page(catchword=True)
    new, info = snap.snap_box(g, [200, top + 2 * 56, 1400, top + 7 * 56 - 20])
    assert new[3] < end + 18
    assert info["why_down"] == "a catchword"


def test_never_into_a_stop():
    g, top, end = page(heading=False)
    stop = [180, top - 10, 1420, top + 2 * 56 - 5]       # another text's block: the first two lines
    new, _ = snap.snap_box(g, [200, top + 3 * 56, 1400, top + 6 * 56], stops=[stop])
    assert new[1] >= stop[3]


def test_a_box_that_is_right_is_left_as_it_is():
    g, top, end = page()
    box = [190, top - 12, 1410, end + 6]
    new, _ = snap.snap_box(g, box)
    assert new == box


def test_overlapping_column_and_lines_across_are_parted():
    """A column (x 200-800, beside another column at 1000-1600) and under it lines across the whole width; the two
    boxes drawn overlapping.  The column keeps its lines, the box across takes the lines across."""
    g = np.full((1400, 1800), 255, np.uint8)
    for k in range(6):
        letters(g, 200 + k * 56, 200, 800, seed=k)
        letters(g, 200 + k * 56, 1000, 1600, seed=k + 10)
    for k in range(3):
        letters(g, 200 + 6 * 56 + k * 56, 200, 1600, seed=k + 20)
    col, across = [190, 190, 810, 200 + 7 * 56], [190, 200 + 5 * 56, 1610, 200 + 9 * 56]
    c, a = snap.part_overlaps(g, [col, across])
    assert c[3] == a[1]
    assert 200 + 5 * 56 + 36 <= c[3] <= 200 + 6 * 56      # in the gap between the column's last line and the first across


def test_a_box_inside_another_is_left_out():
    g, top, end = page()
    outer, inner = [190, top - 12, 1410, end + 6], [600, top + 56, 1000, top + 3 * 56]
    o, i = snap.part_overlaps(g, [outer, inner])
    assert o == outer and (i[2] <= i[0] or i[3] <= i[1])


def test_lines_beside_a_column_that_ends_lower_are_kept():
    """A column on the right (x 1000-1600) ends lower than the text beside it: under that text, on the left, there are
    already lines, then lines across the page.  The box across was drawn from the left lines down: its part beside the
    column becomes a box of its own, read after the column and before the lines across."""
    g = np.full((1400, 1800), 255, np.uint8)
    for k in range(6):
        letters(g, 200 + k * 56, 1000, 1600, seed=k)
    for k in range(3, 6):
        letters(g, 200 + k * 56, 200, 800, seed=k + 30)
    for k in range(6, 9):
        letters(g, 200 + k * 56, 200, 1600, seed=k + 20)
    col, across = [990, 190, 1610, 200 + 6 * 56], [190, 200 + 3 * 56 - 6, 1610, 200 + 9 * 56]
    (c,), pieces = snap.part_overlaps(g, [col, across], pieces=True)
    assert len(pieces) == 2
    side, rest = pieces
    assert side[2] < 1000 and side[1] <= 200 + 3 * 56 and side[3] >= 200 + 5 * 56 + 36
    assert rest[1] == c[3] and rest[2] >= 1600


def test_the_project_option(tmp_path):
    """"snap_lines": true in a printing's areas: the program's boxes are snapped, the user's own only parted."""
    import json
    from PIL import Image
    from hebrew_ocr_review.pages import make_pages
    from hebrew_ocr_review.project import load
    os_dir = tmp_path / "a"
    os_dir.mkdir()
    g, top, end = page()
    Image.fromarray(g).save(os_dir / "1.png")
    Image.fromarray(g).save(os_dir / "2.png")
    pj = {"key": "synthetic", "title": "SYNTHETIC TEST FIXTURE", "work": "work",
          "printings": [{"key": "a", "label": "Printing A", "images": "a", "id_prefix": "A_", "deskew": False,
                         "role": "anchor", "engines": ["e1"], "areas": {"mode": "manual", "snap_lines": True}}],
          "engines": {}}
    (tmp_path / "p.json").write_text(json.dumps(pj), encoding="utf8")
    pr = load(str(tmp_path / "p.json"))
    pages = make_pages(pr, log=lambda *a: None)
    short = [200, top + 56 - 10, 1400, top + 5 * 56 + 25]
    final = {"A_1": {"regions": [{"box": list(short)}], "edited": False, "none_here": False},
             "A_2": {"regions": [{"box": list(short)}], "edited": True, "none_here": False}}
    snap.apply(pr, pages, final, log=lambda *a: None)
    assert ys_inside(g, final["A_1"]["regions"][0]["box"], top, 8) == list(range(8))
    assert final["A_2"]["regions"][0]["box"] == short


def test_lines_that_cannot_be_told_apart_leave_the_box_as_drawn():
    """Where the lines about a box are cut as one tall band (the page's text runs together), nothing is grown."""
    g, top, end = page()
    g = g.copy()
    g[top + 8 * 56:top + 8 * 56 + 400, 200:1400] = np.where(
        np.random.default_rng(1).random((400, 1200)) < 0.3, 0, 255)
    short = [200, top + 6 * 56 - 10, 1400, top + 8 * 56 - 20]
    nb, info = snap.snap_box(g, short)
    assert nb[3] <= short[3] + 60
