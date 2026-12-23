"""Column rule: a box across the gutter is cut there, dropped, or flagged.

SYNTHETIC TEST FIXTURE - not a real text: black bars drawn as lines of text.
"""
import numpy as np

from hebrew_ocr_review import gutter as G

W, H = 1000, 1400


def page(full_rows=()):
    g = np.full((H, W), 255, np.uint8)
    for y in range(100, 1300, 40):                      # lines of text, 24 px tall, 40 px apart
        if any(a <= y < b for a, b in full_rows):
            g[y:y + 24, 80:920] = 0
        else:
            g[y:y + 24, 80:480] = 0
            g[y:y + 24, 520:920] = 0
    return g


def test_cut_at_gutter_on_whole_lines():
    g = page()
    out, ch, probs = G.split_wide(g, [[70, 90, 930, 700]])
    assert not probs and len(out) == 2
    out.sort()
    assert out[0][2] <= 520 and out[1][0] >= 480
    for b in out:                                       # no line is cut: the edges sit on blank rows
        assert g[b[1] - 1, b[0]:b[2]].all() and g[b[3], b[0]:b[2]].all()


def test_full_width_page_untouched():
    out, ch, probs = G.split_wide(page(), [[70, 90, 930, 700]], page_ok=True)
    assert out == [[70, 90, 930, 700]] and not ch and not probs


def test_no_gap_is_dropped_and_flagged():
    g = page(full_rows=[(100, 700)])
    out, ch, probs = G.split_wide(g, [[70, 90, 930, 700]])
    assert out == [] and ch == [([70, 90, 930, 700], [])] and len(probs) == 1


def test_duplicate_dropped():
    g = page()
    out, ch, probs = G.split_wide(g, [[70, 90, 490, 700], [510, 90, 930, 700], [70, 90, 930, 700]])
    assert len(out) == 2 and ch[0][1] == [] and not probs


def test_one_line_sliver_dropped_and_reported():
    g = page()
    out, ch, probs = G.split_wide(g, [[70, 90, 490, 700], [510, 90, 930, 700], [70, 740, 930, 790]])
    assert len(out) == 2 and len(probs) == 1


def test_settings():
    pr = {"printings": [{"key": "a"}], "column_rules": {"columns": 2, "full_width_ok_pages": ["A_1"]}}
    assert G.settings(pr, "a")["full_width_ok_pages"] == ["A_1"]
    assert G.settings({"printings": []}, "a") is None
