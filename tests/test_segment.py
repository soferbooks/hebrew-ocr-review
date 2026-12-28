"""The line cutter (ocr.segment) on lines that touch across a wide area.
SYNTHETIC TEST FIXTURE - not a real text: blocks of ink stand for letters."""
import numpy as np

from hebrew_ocr_review import ocr


def page(lines=4, pitch=50, width=3000, reach=0.95, seed=1):
    """A white picture with `lines` rows of 'letters' (ink blocks) at `pitch`; on `reach` of the letters a descender
    reaches down toward the next line and an ascender up toward the one above (a dark scan), so that across the
    whole width no row between the lines is empty and the valleys are shallow."""
    rng = np.random.default_rng(seed)
    h = 20 + lines * pitch + 20
    g = np.full((h, width), 255, np.uint8)
    for k in range(lines):
        top = 20 + k * pitch
        x = 10
        while x < width - 40:
            w = int(rng.integers(12, 30))
            g[top + 8:top + pitch - 12, x:x + w] = 0              # a letter's body
            if k + 1 < lines and rng.random() < reach:
                g[top + pitch - 12:top + pitch, x:x + 8] = 0      # descender
            if k > 0 and rng.random() < reach:
                g[top - 4:top + 8, x + w - 8:x + w] = 0           # ascender
            x += w + int(rng.integers(6, 14))
    return g


def test_touching_lines_are_cut_at_the_pitch():
    g = page()
    segs = ocr.segment(g, [0, 0, g.shape[1], g.shape[0]])
    assert len([s for s in segs if not s[4]]) == 4
    assert not any(s[4] for s in segs)


def test_six_lines():
    g = page(lines=6)
    segs = ocr.segment(g, [0, 0, g.shape[1], g.shape[0]])
    assert len([s for s in segs if not s[4]]) == 6


def test_three_lines_have_a_pitch():
    g = page(lines=3)
    prof = (g < 128).sum(1)
    assert ocr.line_pitch(prof) is not None
    segs = ocr.segment(g, [0, 0, g.shape[1], g.shape[0]])
    assert len([s for s in segs if not s[4]]) == 3


def test_one_line_of_large_letters_is_not_cut():
    g = np.full((140, 1500), 255, np.uint8)
    g[20:120, 20:1480:40] = 0
    for x in range(20, 1480, 40):
        g[20:120, x:x + 25] = 0
    segs = ocr.segment(g, [0, 0, g.shape[1], g.shape[0]])
    assert len(segs) == 1


def test_mend_lines_joins_a_line_cut_in_pieces_and_cuts_two_lines_read_as_one(tmp_path):
    """SYNTHETIC TEST FIXTURE - not a real text."""
    import numpy as np
    from PIL import Image
    from hebrew_ocr_review import ocr
    from hebrew_ocr_review.project import Project
    g = np.full((400, 600), 255, np.uint8)
    for y in (20, 60, 100, 140):                      # four ordinary lines, 24 px high (letters: strokes)
        g[y:y + 24, 40:560:5] = 0
    g[180:204, 400:560:5] = 0                         # a short last line, at the right ...
    g[204:228, 42:560:5] = 0                          # ... touching the full line under it
    png = tmp_path / "P.png"
    Image.fromarray(g).save(png)
    pr = Project({"_folder": str(tmp_path), "work": "work", "printings": []})
    (tmp_path / "work").mkdir()
    def line(a, b, c, e):
        return {"id": f"P_{a}_{b}_{c}_{e}", "page": "P", "printing": "p", "region": 0, "line": 0, "box": [a, b, c, e],
                "big": False, "cut": False, "png": "", "pic": ""}
    lines = [line(40, 18, 560, 46), line(40, 58, 560, 86), line(40, 98, 560, 126),
             line(40, 138, 300, 166), line(300, 138, 560, 166),          # (one line in two pieces)
             line(40, 178, 560, 230)]                                     # (two lines cut as one)
    st = {}
    out = ocr.mend_lines(pr, lines, [{"id": "P", "png": str(png)}], st)
    boxes = sorted(l["box"] for l in out)
    assert [40, 138, 560, 166] in boxes
    assert len(out) == 6 and st["mended"] == 2


def test_mend_lines_reads_a_tall_line_and_cuts_a_heading_from_the_line_under_it(tmp_path):
    """A line left unread as 'big' (taller than the rest: a bold word, brackets) is read; a heading in large letters
    over a usual line is cut from it and both read (a running head is dropped later, as no text).
    SYNTHETIC TEST FIXTURE - not a real text."""
    from PIL import Image
    from hebrew_ocr_review.project import Project
    g = np.full((400, 600), 255, np.uint8)
    for y in (20, 60, 100):                           # usual lines, 24 px high
        g[y:y + 24, 40:560:5] = 0
    g[140:180, 40:560:5] = 0                          # a line 40 px high (a bold word reaching up)
    g[208:246, 300:560:7] = 0                         # a heading in large letters ...
    g[256:280, 40:560:5] = 0                          # ... over a usual line
    png = tmp_path / "P.png"
    Image.fromarray(g).save(png)
    pr = Project({"_folder": str(tmp_path), "work": "work", "printings": []})
    (tmp_path / "work").mkdir()

    def line(a, b, c, e, big=False):
        return {"id": f"P_{a}_{b}_{c}_{e}", "page": "P", "printing": "p", "region": 0, "line": 0, "box": [a, b, c, e],
                "big": big, "cut": False, "png": "", "pic": ""}
    lines = [line(40, 18, 560, 46), line(40, 58, 560, 86), line(40, 98, 560, 126), line(40, 138, 560, 182, True),
             line(40, 198, 560, 282, True)]
    out = ocr.mend_lines(pr, lines, [{"id": "P", "png": str(png)}], {})
    read = sorted(l["box"][1] for l in out if not l["big"])
    assert any(130 <= y <= 142 for y in read)                     # the tall line: read
    assert any(248 <= y <= 258 for y in read)                     # the line under the heading: read
    assert any(195 <= y <= 212 for y in read)                     # the heading: read too
    assert not any(l["big"] for l in out)


def test_two_rows_alone_on_their_page_are_cut_by_the_books_usual_line(tmp_path):
    """A margin with one short gloss: its two rows, taken as one line, are cut, though the page has no other line."""
    g = page(lines=2, pitch=50, width=400, reach=0.0)
    from PIL import Image
    Image.fromarray(g).save(tmp_path / "P.png")
    (tmp_path / "work").mkdir()

    class pr:
        work = str(tmp_path / "work")
    one = page(lines=1, pitch=50, width=400, reach=0.0)
    Image.fromarray(one).save(tmp_path / "Q.png")
    line = {"printing": "v", "region": 0, "line": 0, "big": False, "cut": False, "png": "", "pic": ""}
    book = [{**line, "id": f"Q{i}", "page": f"Q{i}", "box": [10, 26, 390, 60]} for i in range(120)]
    both = {**line, "id": "P0", "page": "P", "box": [10, 26, 390, 110]}
    pages = [{"id": "P", "png": str(tmp_path / "P.png")}] + [{"id": f"Q{i}", "png": str(tmp_path / "Q.png")} for i in range(120)]
    out = ocr.mend_lines(pr, book + [both], pages, {})
    assert sum(l["page"] == "P" for l in out) == 2 and len(out) == 122


def test_a_low_row_touching_a_tall_one_is_kept():
    """Where many rows touch in twos, the pair's height is no line's height: the lower row of a pair is a line too."""
    import numpy as np
    from hebrew_ocr_review import ocr
    g = np.full((1100, 900), 255, np.uint8)

    def row(y, h):
        for x in range(40, 860, 30):
            g[y:y + h, x:x + 18] = 0
    y, rows = 30, []
    for k in range(5):
        row(y, 56)                                # a row standing free
        rows.append(y + 28)
        y += 75
        if k < 4:                                 # a pair: a tall letter of the lower row reaches into the upper one
            row(y, 56)
            row(y + 62, 36)
            g[y + 50:y + 70, 100:118] = 0
            rows += [y + 28, y + 80]
            y += 62 + 36 + 19
    got = ocr.segment(g, [0, 0, 900, 1100])
    for t in rows:
        assert any(b <= t <= e for _, b, _, e, *_ in got), t
