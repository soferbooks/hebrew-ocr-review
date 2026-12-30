"""Areas mode "parts": the part shown on one page is found on the others.  SYNTHETIC TEST FIXTURE pages: bars and dots
for letters, not a real text."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("sklearn")
from PIL import Image  # noqa: E402

from hebrew_ocr_review import areas, blocks, parts  # noqa: E402
from hebrew_ocr_review.pages import make_pages  # noqa: E402
from hebrew_ocr_review.project import load  # noqa: E402


def write(a, rng, x0, y0, x1, y1, h, thick):
    """Rows of made-up letters h high, their strokes `thick`."""
    y = y0
    while y + h < y1:
        x = x0
        while x + h < x1:
            for _ in range(int(rng.integers(3, 6))):
                w = int(h * rng.uniform(.6, .9))
                if x + w > x1:
                    break
                a[y:y + thick, x:x + w] = 0
                a[y:y + h, x + w - thick:x + w] = 0
                if rng.random() < .5:
                    a[y + h - thick:y + h, x:x + w] = 0
                x += w + max(3, h // 7)
            x += h // 2
        y += int(h * 1.7)


def page(path, seed, left):
    rng = np.random.default_rng(seed)
    a = np.full((1500, 1100), 255, np.uint8)
    mid = 520 if left else 580
    write(a, rng, 80, 80, 1020, 640 + 10 * seed, 34, 7)                                   # the text, in large letters
    top = 700 + 10 * seed
    write(a, rng, 80, top, mid - 30, 1400, 20, 3)                                        # two notes under it, side by
    write(a, rng, mid + 30, top, 1020, 1400, 20, 3)                                       # side
    Image.fromarray(a).save(path)
    return [80, 80, 1020, 640 + 10 * seed]


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, "expanduser", lambda s: s.replace("~", str(tmp_path / "home")))
    os.makedirs(tmp_path / "a")
    big = {f"A_{i}": page(tmp_path / "a" / f"{i}.png", i, i % 2) for i in range(1, 7)}
    pj = {"key": "synthetic", "title": "SYNTHETIC TEST FIXTURE", "work": "work", "engines": {},
          "printings": [{"key": "a", "label": "A", "images": "a", "id_prefix": "A_", "deskew": False, "role": "anchor",
                         "engines": ["e1"], "areas": {"mode": "parts"}}]}
    (tmp_path / "p.json").write_text(json.dumps(pj), encoding="utf8")
    pr = load(str(tmp_path / "p.json"))
    return pr, make_pages(pr, lambda *a: None), big


def test_one_page_shown_is_found_on_the_others(project):
    pr, pages, big = project
    final, _ = areas.run(pr, pages, lambda *a: None)
    assert not any(v["regions"] for v in final.values())                # (nothing is guessed before a part is shown)
    html = open(os.path.join(pr.work, "parts", "parts.html"), encoding="utf8").read()
    assert "/*DATA*/null" not in html and '"blocks"' in html
    json.dump({"project": pr["key"], "pages": {"A_2": {"edited": True, "regions": [{"box": [70, 70, 1030, big["A_2"][3]]}]}}},
              open(os.path.join(pr.folder, "regions_edited.json"), "w"))
    final, _ = areas.run(pr, pages, lambda *a: None)
    for pid, (x0, y0, x1, y1) in big.items():
        got = [r["box"] for r in final[pid]["regions"]]
        assert got, pid
        assert min(b[1] for b in got) < y0 + 20 and max(b[3] for b in got) < y1 + 30, (pid, got)
        assert max(b[3] for b in got) > y1 - 80, (pid, got)
    assert os.path.exists(os.path.join(pr.work, "parts", "sure.json"))


def test_a_page_marked_without_the_part_is_an_example_too(project):
    pr, pages, big = project
    ed = {"A_2": {"edited": True, "regions": [{"box": [70, 70, 1030, big["A_2"][3]]}]},
          "A_3": {"edited": True, "none_here": True, "regions": []}}
    got = parts.find(pr, pr["printings"][0], pages, {"pages": ed}, lambda *a: None)
    assert got["A_3"] == [] and got["A_2"]


def test_an_empty_page_has_no_blocks():
    assert blocks.find(np.full((600, 500), 255, np.uint8))[1:] == ([], [])


def test_order_right_before_left():
    r, l, under = [500, 100, 900, 400], [50, 90, 450, 390], [50, 500, 900, 600]
    assert parts.in_order([l, under, r]) == [r, l, under]


def test_surely_goes_by_the_most_doubtful_block():
    q = [({"k": 900}, 1.), ({"k": 100}, .6), ({"k": 5}, .5)]
    assert abs(parts.surely(q) - .1) < 1e-9


def test_a_heading_is_found_again_and_not_on_blank_paper():
    rng = np.random.default_rng(5)
    a = np.zeros((300, 400), np.float32)
    word = np.zeros((16, 70), np.float32)
    for x in range(0, 70, 10):
        word[:, x:x + 2] = 1
        word[int(rng.integers(0, 13)):, x:x + 7] = 1
        word[int(rng.integers(0, 12)), x:x + 8] = 1
    a[100:116, 200:270] = word
    a[104:112, 274:280] = 1                                             # (a speck beside it does no harm)
    got = parts.search(a, word)
    assert [(x, y) for x, y, _ in got] == [(200, 100)] and got[0][2] > .9
    assert parts.search(np.zeros((300, 400), np.float32), word) == []


def line(x0, y0, x1, y1, k=20):
    return {"box": [x0, y0, x1, y1], "k": k}


def test_a_heading_and_an_ornament_part_a_block():
    p = {"lines": [line(0, 0, 200, 20), line(0, 30, 200, 36, 2), line(50, 50, 150, 70), line(0, 80, 200, 100)],
         "blocks": [[[0, 1], [2, 3]]], "heads": [[4, [52, 51, 148, 69]]]}
    parts.cut_at_headings(p)
    assert p["blocks"] == [[[0]], [[1]], [[2, 3]]] and p["lines"][2]["hd"] == 4


def test_a_heading_is_the_block_s_right_under_it_only():
    p = {"lines": [line(0, 30, 200, 50), line(0, 60, 200, 80)], "blocks": [[[0]], [[1]]], "heads": [[1, [50, 0, 150, 20]]]}
    for l in p["lines"]:
        l["hd"] = None
    page = [{"b": 0, "k": 20}, {"b": 1, "k": 20}]
    parts.give_headings(p, page)
    assert [b["hd"] for b in page] == [1, None]


def test_a_box_never_takes_in_its_neighbour():
    wide, narrow, other = line(0, 0, 400, 20), line(0, 30, 180, 50), line(220, 30, 400, 50)
    p = {"lines": [wide, narrow, other], "blocks": [[[0, 1]], [[2]]], "W": 400, "H": 60, "f": 1.}
    assert parts.boxes_of(p, 0) == [[0, 0, 400, 23], [0, 27, 183, 53]]
    assert len(parts.boxes_of(p | {"lines": [wide, narrow]} | {"blocks": [[[0, 1]]]}, 0)) == 1
