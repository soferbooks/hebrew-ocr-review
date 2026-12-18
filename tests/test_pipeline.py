"""The whole way from page pictures to the review package, with made-up engine readings (no OCR engine is run).

SYNTHETIC TEST FIXTURE - not a real text: the pages are drawn bars and the words are made-up readings, not a sefer.
"""
import json
import os

import numpy as np
from PIL import Image

from hebrew_ocr_review import areas, merge, ocr, review
from hebrew_ocr_review import columns as C
from hebrew_ocr_review.pages import make_pages
from hebrew_ocr_review.project import load

# SYNTHETIC TEST FIXTURE - not a real text
TEXT = ("אמר רבי יהודה הוא בא לחלוק על דברי חכמים ואמר להם כך שמעתי מרבותי והם אמרו לו לא שמענו "
        "אלא כך היה מעשה ונמנו וגמרו שהלכה כדבריו ועוד אמר להם דבר אחד בשם רבו").split()


def page_picture(path, n_lines, cols=1, w=1200, h=1600):
    """A page of bars for lines (one or two columns)."""
    a = np.full((h, w), 255, np.uint8)
    cw = (w - 200) // cols
    for c in range(cols):
        x0 = 100 + c * cw + (40 if c else 0)
        for i in range(n_lines):
            y = 120 + i * 60
            a[y:y + 30, x0:x0 + cw - 60] = 0
    Image.fromarray(a).save(path)


def make_project(tmp, show_b=True):
    os.makedirs(tmp / "a", exist_ok=True)
    os.makedirs(tmp / "b", exist_ok=True)
    page_picture(tmp / "a" / "1.png", 8)
    page_picture(tmp / "b" / "1.png", 8)
    pj = {"key": "synthetic", "title": "SYNTHETIC TEST FIXTURE", "work": "work",
          "printings": [
              {"key": "a", "label": "Printing A", "images": "a", "id_prefix": "A_", "deskew": False, "role": "anchor",
               "engines": ["e1", "e2", "e3"], "areas": {"mode": "manual"}},
              {"key": "b", "label": "Printing B", "images": "b", "id_prefix": "B_", "deskew": False, "role": "base",
               "engines": ["e1", "e2"], "areas": {"mode": "manual"}, "show_pictures": show_b}],
          "engines": {}}
    (tmp / "p.json").write_text(json.dumps(pj, ensure_ascii=False), encoding="utf8")
    return load(str(tmp / "p.json"))


def fake_readings(pr, lines, faults):
    """Every line of a printing read as its share of TEXT, with a few made-up faults per engine."""
    os.makedirs(os.path.join(pr.work, "ocr"), exist_ok=True)
    for p in pr["printings"]:
        ls = [l for l in lines if l["printing"] == p["key"] and not l["big"]]
        per = -(-len(TEXT) // len(ls))
        for e in p["engines"]:
            out, conf = {}, {}
            for i, l in enumerate(ls):
                ws = TEXT[i * per:(i + 1) * per]
                ws = [faults.get((p["key"], e, w), w) for w in ws]
                out[l["id"]] = " ".join(ws)
                conf[l["id"]] = [[w, 0.9] for w in ws]
            json.dump(out, open(ocr.out_file(pr, p["key"], e), "w", encoding="utf8"), ensure_ascii=False)
            json.dump(conf, open(ocr.out_file(pr, p["key"], e)[:-5] + ".conf.json", "w", encoding="utf8"),
                      ensure_ascii=False)


def test_two_columns_are_read_apart():
    a = np.full((800, 1000), 255, np.uint8)
    for i in range(10):
        a[50 + i * 60:80 + i * 60, 80:460] = 0
        a[50 + i * 60:80 + i * 60, 540:920] = 0
    boxes = C.final_areas(a, [[60, 40, 940, 700]])
    assert len(boxes) == 2


def test_whole_way(tmp_path):
    pr = make_project(tmp_path, show_b=False)
    pages = make_pages(pr, log=lambda *a: None)
    json.dump({p["id"]: p["printing"] for p in pages}, open(os.path.join(pr.work, "pages_index.json"), "w"))
    # areas drawn by hand (the editor's file), as a user would save them
    json.dump({"project": "synthetic", "pages": {pid: {"edited": True, "regions": [{"box": [60, 100, 1140, 600]}]}
                                                for pid in ("A_1", "B_1")}},
              open(tmp_path / "regions_edited.json", "w"))
    final, _ = areas.run(pr, pages, log=lambda *a: None)
    assert all(len(f["regions"]) == 1 for f in final.values())
    regions = json.load(open(tmp_path / "regions.json", encoding="utf8"))["pages"]
    lines = ocr.make_lines(pr, regions, pages)
    assert sum(l["printing"] == "a" for l in lines) == 8
    # one engine of A misreads one word; both engines of B read another word their own way (another version)
    fake_readings(pr, lines, {("a", "e1", "יהודה"): "יהורה", ("b", "e1", "שמעתי"): "שמעתיו",
                              ("b", "e2", "שמעתי"): "שמעתיו"})
    out = merge.run(pr, pages, log=lambda *a: None)
    text = [w["word"] for w in out if w["word"]]
    assert "יהודה" in text and "יהורה" not in text          # the majority wins over one engine's fault
    assert "שמעתיו" in text                                   # the base printing's own reading is kept
    assert (tmp_path / "text.txt").exists() and (tmp_path / "doubts.tsv").exists()
    review.package(pr, log=lambda *a: None)
    data = json.load(open(tmp_path / "review" / "data.json", encoding="utf8"))
    # printing B's pictures are never put in the package ("show_pictures": false)
    assert all(pc["printing"] != "Printing B" for it in data["items"] for pc in it["pictures"])
    assert not any(p["id"].startswith("B_") for p in data["pages"])
    assert not list((tmp_path / "review" / "img" / "near").glob("*_b.jpg"))


def test_a_word_in_doubt_goes_to_the_review_with_only_shown_pictures(tmp_path):
    pr = make_project(tmp_path, show_b=False)
    pages = make_pages(pr, log=lambda *a: None)
    json.dump({p["id"]: p["printing"] for p in pages}, open(os.path.join(pr.work, "pages_index.json"), "w"))
    json.dump({"project": "synthetic", "pages": {pid: {"edited": True, "regions": [{"box": [60, 100, 1140, 600]}]}
                                                for pid in ("A_1", "B_1")}},
              open(tmp_path / "regions_edited.json", "w"))
    areas.run(pr, pages, log=lambda *a: None)
    regions = json.load(open(tmp_path / "regions.json", encoding="utf8"))["pages"]
    lines = ocr.make_lines(pr, regions, pages)
    # every reader has its own reading of one word: no majority
    fake_readings(pr, lines, {("a", "e1", "מעשה"): "מעשח", ("a", "e2", "מעשה"): "מעשת", ("a", "e3", "מעשה"): "מעשם",
                              ("b", "e1", "מעשה"): "מעשן", ("b", "e2", "מעשה"): "מעשך"})
    out = merge.run(pr, pages, log=lambda *a: None)
    assert any(w["doubt"] for w in out)
    review.package(pr, log=lambda *a: None)
    data = json.load(open(tmp_path / "review" / "data.json", encoding="utf8"))
    assert data["items"] and all(pc["printing"] == "Printing A" for it in data["items"] for pc in it["pictures"])
    assert all(it["pictures"] for it in data["items"])


def test_an_anchor_that_only_votes(tmp_path):
    """The anchor gives the order only: where the fill printing read a word, the anchor's other reading never wins,
    and its pictures are never shown."""
    pr = make_project(tmp_path)
    os.makedirs(tmp_path / "c", exist_ok=True)
    page_picture(tmp_path / "c" / "1.png", 8)
    pj = json.loads((tmp_path / "p.json").read_text(encoding="utf8"))
    pj["printings"][0].update({"only_votes": True, "show_pictures": False})
    pj["printings"].append({"key": "c", "label": "Printing C", "images": "c", "id_prefix": "C_", "deskew": False,
                            "role": "fill", "engines": ["e1", "e2"], "areas": {"mode": "manual"}})
    (tmp_path / "p.json").write_text(json.dumps(pj, ensure_ascii=False), encoding="utf8")
    pr = load(str(tmp_path / "p.json"))
    pages = make_pages(pr, log=lambda *a: None)
    json.dump({p["id"]: p["printing"] for p in pages}, open(os.path.join(pr.work, "pages_index.json"), "w"))
    json.dump({"project": "synthetic", "pages": {pid: {"edited": True, "regions": [{"box": [60, 100, 1140, 600]}]}
                                                for pid in ("A_1", "B_1", "C_1")}},
              open(tmp_path / "regions_edited.json", "w"))
    areas.run(pr, pages, log=lambda *a: None)
    regions = json.load(open(tmp_path / "regions.json", encoding="utf8"))["pages"]
    lines = ocr.make_lines(pr, regions, pages)
    # two of A's three readers read "דברי" as "דבר"; C's two read it right; B leaves a gap there (were all three of
    # A's readers agreed on another word, every printing would vote and the place would go to the review)
    fake_readings(pr, lines, {("a", e, "דברי"): "דבר" for e in ("e1", "e2")} |
                  {("b", e, "דברי"): "" for e in ("e1", "e2")} |
                  {("a", "e1", "מעשה"): "מעשח", ("a", "e2", "מעשה"): "מעשת", ("a", "e3", "מעשה"): "מעשם",
                   ("b", "e1", "מעשה"): "מעשן", ("b", "e2", "מעשה"): "מעשך", ("c", "e1", "מעשה"): "מעשו"})
    out = merge.run(pr, pages, log=lambda *a: None)
    text = [w["word"] for w in out if w["word"]]
    assert "דברי" in text and text.count("דבר") == TEXT.count("דבר")
    review.package(pr, log=lambda *a: None)
    data = json.load(open(tmp_path / "review" / "data.json", encoding="utf8"))
    assert all(pc["printing"] != "Printing A" for it in data["items"] for pc in it["pictures"])
    assert not any(p["id"].startswith("A_") for p in data["pages"])


def test_lines_set_tight_are_cut_apart():
    """SYNTHETIC TEST FIXTURE - not a real text: 12 lines whose letters touch the next line (no white row between
    most of them) are still cut into 12 lines of an ordinary height."""
    a = np.full((900, 800), 255, np.uint8)
    for i in range(12):
        y = 40 + i * 60
        a[y + 12:y + 48, 50:750] = 0                 # the line's letters
        a[y + 48:y + 62, 100:110] = 0                # a descender reaching into the next line
        a[y + 48:y + 62, 400:405] = 0
    got = ocr.segment(a, [0, 0, 800, 900])
    assert len(got) == 12
    assert not any(g[4] for g in got)               # none taken for a line of larger letters
    assert max(g[3] - g[1] for g in got) < 90


def test_areas_from_a_file_kept_as_given(tmp_path):
    """SYNTHETIC TEST FIXTURE - not a real text: areas given in a file, with "columns": false, are used as they are."""
    pr = make_project(tmp_path)
    boxes = [[60, 100, 700, 300], [60, 300, 700, 600]]
    (tmp_path / "found.json").write_text(json.dumps({"A_1": [{"box": b} for b in boxes]}), encoding="utf8")
    pr["printings"][0]["areas"] = {"mode": "file", "file": "found.json", "columns": False}
    pages = make_pages(pr, lambda *a: None)
    final, _ = areas.run(pr, pages, lambda *a: None)
    assert [r["box"] for r in final["A_1"]["regions"]] == boxes
