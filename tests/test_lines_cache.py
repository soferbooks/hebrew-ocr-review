"""A box changed in the editor: only what changed is read again; a line picture already read is never read again.

SYNTHETIC TEST FIXTURE - not a real text: the pages are drawn blocks for letters and the readings are made up.
"""
import json
import os

import numpy as np
from PIL import Image

from hebrew_ocr_review import ocr
from hebrew_ocr_review.pages import make_pages
from hebrew_ocr_review.project import load

LINE_Y = [120 + i * 60 for i in range(14)]       # 14 lines of "letters", each 30 high, 60 apart


def page_picture(path, seed, w=1400, h=1000):
    """Two columns of lines of blocks ("letters" 30 wide, 15 apart): x 100-700 and 800-1300.  Blocks 1-6 of a line
    are shorter or not by the bits of its number, so every line's picture is its own."""
    a = np.full((h, w), 255, np.uint8)
    for i, y in enumerate(LINE_Y):
        for c, (x0, x1) in enumerate(((100, 700), (800, 1300))):
            n = seed * 28 + c * 14 + i
            for k, x in enumerate(range(x0, x1 - 30, 45)):
                a[y:y + (20 if 1 <= k <= 6 and n >> (k - 1) & 1 else 30), x:x + 30] = 0
    Image.fromarray(a).save(path)


class Reader:
    """A made-up engine: 'reads' each picture as its mark, and counts what it was given."""
    def __init__(self):
        self.calls = {}

    def __call__(self, pr, eng, todo, log=print):
        self.calls[eng] = self.calls.get(eng, 0) + len(todo)
        return {pic: [f"{eng}:{pic[:6]}", None if eng == "e2" else [["w", 0.9]]] for pic, _ in todo}


def setup(tmp):
    os.makedirs(tmp / "a", exist_ok=True)
    page_picture(tmp / "a" / "1.png", 1)
    page_picture(tmp / "a" / "2.png", 2)
    pj = {"key": "synthetic", "title": "SYNTHETIC TEST FIXTURE", "work": "work",
          "printings": [{"key": "a", "label": "Printing A", "images": "a", "id_prefix": "A_", "deskew": False,
                         "role": "anchor", "engines": ["e1", "e2"], "areas": {"mode": "manual"}}],
          "engines": {}}
    (tmp / "p.json").write_text(json.dumps(pj), encoding="utf8")
    pr = load(str(tmp / "p.json"))
    return pr, make_pages(pr, log=lambda *a: None)


RIGHT = [780, 100, 1320, 820]       # the right column, its first 12 lines
LEFT = [80, 100, 720, 820]


def run(pr, pages, boxes, reader):
    regions = {pid: {"regions": [{"box": b} for b in bs]} for pid, bs in boxes.items()}
    st = {}
    lines = ocr.make_lines(pr, regions, pages, st)
    reader.calls = {}
    ocr.run_engines(pr, lines, log=lambda *a: None, reader=reader)
    return lines, st, dict(reader.calls)


def text_of(pr):
    return json.load(open(ocr.out_file(pr, "a", "e1"), encoding="utf8"))


def first(pr, pages, reader):
    lines, st, calls = run(pr, pages, {"A_1": [RIGHT, LEFT], "A_2": [RIGHT]}, reader)
    assert calls == {"e1": 36, "e2": 36} and len(lines) == 36
    return lines


def test_nothing_changed_nothing_read(tmp_path):
    pr, pages = setup(tmp_path)
    r = Reader()
    before = first(pr, pages, r)
    lines, st, calls = run(pr, pages, {"A_1": [RIGHT, LEFT], "A_2": [RIGHT]}, r)
    assert calls == {} and st["pages_same"] == 2 and st["pages_redone"] == 0
    assert [l["id"] for l in lines] == [l["id"] for l in before]


def test_a_box_made_smaller_reads_nothing(tmp_path):
    pr, pages = setup(tmp_path)
    r = Reader()
    first(pr, pages, r)
    old = text_of(pr)
    # the bottom three lines left out, and the side edges moved in a little (only white is cut off)
    lines, st, calls = run(pr, pages, {"A_1": [[790, 100, 1310, 640], LEFT], "A_2": [RIGHT]}, r)
    assert calls == {}
    assert st["pages_same"] == 1 and st["kept"] == 33 and st["dropped"] == 3 and st["new"] == 0
    new = text_of(pr)
    assert set(new) < set(old) and all(new[k] == old[k] for k in new)


def test_an_edge_through_the_letters_reads_only_the_cut_lines(tmp_path):
    pr, pages = setup(tmp_path)
    r = Reader()
    first(pr, pages, r)
    # the right edge through a "letter" of each line, and the bottom 6 lines left out: 6 lines cut, read again
    lines, st, calls = run(pr, pages, {"A_1": [[780, 100, 1180, 460], LEFT], "A_2": [RIGHT]}, r)
    assert calls == {"e1": 6, "e2": 6}
    assert st["cropped"] == 6 and st["dropped"] == 6
    cut = [l for l in lines if l["page"] == "A_1" and l["region"] == 0]
    assert len(cut) == 6 and all(l["box"][2] == 1180 for l in cut)


def test_a_box_moved_reads_only_the_new_strip(tmp_path):
    pr, pages = setup(tmp_path)
    r = Reader()
    first(pr, pages, r)
    # moved down by one line: the top line drops, the line now at the bottom (below the old box) is read
    lines, st, calls = run(pr, pages, {"A_1": [[780, 160, 1320, 880], LEFT], "A_2": [RIGHT]}, r)
    assert calls == {"e1": 1, "e2": 1}
    assert st["new"] == 1 and st["dropped"] == 1 and st["kept"] == 35


def test_a_box_made_wider_reads_the_widened_lines(tmp_path):
    pr, pages = setup(tmp_path)
    r = Reader()
    # first the right column cut short on its left side: x 870 on
    lines, st, calls = run(pr, pages, {"A_1": [[870, 100, 1320, 820]]}, r)
    assert calls == {"e1": 12, "e2": 12}
    # then the whole column, but only down to line 6: 6 lines made wider (read), the rest dropped
    lines, st, calls = run(pr, pages, {"A_1": [[780, 100, 1320, 460]]}, r)
    assert calls == {"e1": 6, "e2": 6} and st["widened"] == 6 and st["dropped"] == 6


def test_a_box_deleted_and_one_added(tmp_path):
    pr, pages = setup(tmp_path)
    r = Reader()
    first(pr, pages, r)
    old = text_of(pr)
    # page 1: the left column deleted; page 2: the left column added (only its 12 lines are read)
    lines, st, calls = run(pr, pages, {"A_1": [RIGHT], "A_2": [RIGHT, LEFT]}, r)
    assert calls == {"e1": 12, "e2": 12}
    assert st["dropped"] == 12 and st["new"] == 12 and st["kept"] == 24
    new = text_of(pr)
    assert all(new[k] == old[k] for k in new if k in old) and len(set(new) - set(old)) == 12


def test_the_same_picture_again_is_never_read_again(tmp_path):
    """A box deleted and drawn again as it was: its lines' pictures are in the cache."""
    pr, pages = setup(tmp_path)
    r = Reader()
    first(pr, pages, r)
    run(pr, pages, {"A_1": [RIGHT], "A_2": [RIGHT]}, r)
    lines, st, calls = run(pr, pages, {"A_1": [RIGHT, LEFT], "A_2": [RIGHT]}, r)
    assert calls == {} and st["new"] == 12


def test_the_cache_is_kept_by_model_not_by_program(tmp_path):
    pr, pages = setup(tmp_path)
    model = tmp_path / "m.bin"
    model.write_bytes(b"model one")
    pr["engines"] = {"e1": {"model": str(model), "python": "python-a"}}
    v1, _ = ocr.engine_version(pr, "e1")
    pr["engines"]["e1"]["python"] = "python-b"            # another Python, the same model: the same readings
    assert ocr.engine_version(pr, "e1")[0] == v1
    model.write_bytes(b"model two")                         # another model: read again
    assert ocr.engine_version(pr, "e1")[0] != v1


def test_earlier_readings_are_kept_by_picture(tmp_path):
    """A project read before the cache: its readings by line id go into the cache, and nothing is read again."""
    pr, pages = setup(tmp_path)
    regions = {"A_1": {"regions": [{"box": RIGHT}]}}
    lines = ocr.make_lines(pr, regions, pages)
    os.makedirs(os.path.join(pr.work, "ocr"), exist_ok=True)
    for e in ("e1", "e2"):
        json.dump({l["id"]: "old " + l["id"] for l in lines}, open(ocr.out_file(pr, "a", e), "w", encoding="utf8"))
    for f in ("lines.json", "lines_state.json"):            # as an older version left it
        os.remove(os.path.join(pr.work, f))
    r = Reader()
    ocr.run_engines(pr, ocr.make_lines(pr, regions, pages), log=lambda *a: None, reader=r)
    assert r.calls == {} and all(v.startswith("old ") for v in text_of(pr).values())


def test_the_first_time_the_lines_are_as_the_areas_give_them(tmp_path):
    """With nothing before, every box's lines are exactly segment()'s, even where two of them overlap."""
    pr, pages = setup(tmp_path)
    regions = {"A_1": {"regions": [{"box": RIGHT}, {"box": LEFT}]}}
    lines = ocr.make_lines(pr, regions, pages)
    from PIL import Image as I
    gray = np.array(I.open(pages[0]["png"]).convert("L"))
    want = [tuple(x[:4]) for b in (RIGHT, LEFT) for x in ocr.segment(gray, b)]
    assert [tuple(l["box"]) for l in lines] == want


def test_fresh_lines_that_overlap_stay_apart(monkeypatch):
    """Lines the cutter gives overlapping (a line of larger letters, a cut line) are never joined: only an old line
    is joined with a fresh one that goes on past it."""
    gray = np.zeros((400, 400), np.uint8)
    monkeypatch.setattr(ocr, "segment", lambda g, box: [(10, 10, 300, 60, False, True), (10, 20, 300, 200, True, True)])
    got = ocr.fit_region(gray, gray < 128, [0, 0, 400, 400], [], np.zeros(gray.shape, bool))
    assert [g[0] for g in got] == [[10, 10, 300, 60], [10, 20, 300, 200]] and [g[4] for g in got] == ["new", "new"]


def test_lost_lines_are_cut_again(tmp_path):
    """A page whose lines were taken out of lines.json (its boxes as they were) gets its lines again."""
    import json
    import numpy as np
    from PIL import Image
    from hebrew_ocr_review import ocr

    a = np.full((200, 400), 255, np.uint8)
    for y in (40, 90, 140):
        a[y:y + 25, 40:360:7] = 0
    png = tmp_path / "p1.png"
    Image.fromarray(a).save(png)

    class P(dict):
        work = str(tmp_path / "work")
    pr = P()
    regions = {"p1": {"regions": [{"box": [20, 20, 380, 190]}]}}
    pages = [{"id": "p1", "png": str(png), "printing": "a"}]
    first = ocr.make_lines(pr, regions, pages)
    n = len(json.load(open(tmp_path / "work" / "lines.json", encoding="utf8")))
    assert n >= 3
    json.dump([], open(tmp_path / "work" / "lines.json", "w", encoding="utf8"))
    ocr.make_lines(pr, regions, pages)
    assert len(json.load(open(tmp_path / "work" / "lines.json", encoding="utf8"))) == n


def test_an_old_line_of_two_lines_is_cut_afresh_when_its_box_changes(tmp_path):
    """An old line that is really two lines (cut as one when the box's edge cut through the first of them, so only one
    was read) is not kept when the box changes: the box is cut afresh there and both lines are read."""
    pr, pages = setup(tmp_path)
    r = Reader()
    first(pr, pages, r)
    lf = os.path.join(pr.work, "lines.json")
    L = json.load(open(lf, encoding="utf8"))
    two = sorted([l for l in L if l["page"] == "A_2"], key=lambda l: l["box"][1])[:2]
    merged = dict(two[0], box=[two[0]["box"][0], two[0]["box"][1], two[1]["box"][2], two[1]["box"][3]])
    L = [l for l in L if l not in two] + [merged]
    json.dump(L, open(lf, "w", encoding="utf8"))
    lines, st, calls = run(pr, pages, {"A_1": [RIGHT, LEFT], "A_2": [[780, 100, 1320, 830]]}, r)
    on2 = [l for l in lines if l["page"] == "A_2"]
    assert len(on2) == 12
    assert all(l["box"][3] - l["box"][1] < 50 for l in on2)
    t = text_of(pr)                              # (both have their readings: the same pictures as the first time,
    assert all(l["id"] in t for l in on2)        # from the cache)


def test_a_line_kept_twice_or_cut_short_is_made_whole(monkeypatch):
    """Old lines from boxes that went wrong: the same line twice (one of them cut short at the left) and a line cut
    short with nothing else over it.  The box as it should be keeps one whole line in each place."""
    gray = np.full((400, 1400), 255, np.uint8)
    for y in (100, 200):
        for x in range(100, 1300, 45):
            gray[y:y + 30, x:x + 30] = 0
    ink = gray < 128
    pool = [{"box": [80, 90, 1320, 140]}, {"box": [700, 90, 1320, 140]},      # line 1 twice, once cut short
            {"box": [700, 190, 1320, 240]}, {"box": [80, 190, 600, 240]}]      # line 2 in two old pieces, one not
    covered = np.zeros(gray.shape, bool)
    for l in pool:
        a, b, c, e = l["box"]
        covered[b:e, a:c] = True
    got = ocr.fit_region(gray, ink, [80, 80, 1320, 250], pool, covered)
    rows = sorted((g[0][1], g[0][0], g[0][2]) for g in got)
    assert len(got) == 2, rows
    assert all(a <= 100 and c >= 1290 for _, a, c in rows), rows
