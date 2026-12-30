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
