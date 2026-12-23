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


def _text_bars(a, x0, y0, n=6, w=300):
    for i in range(n):
        a[y0 + i * 50:y0 + i * 50 + 26, x0:x0 + w] = 0


def test_traced_shape_reads_only_what_is_inside(tmp_path):
    """SYNTHETIC TEST FIXTURE - not a real text: bars of 'text' inside and outside a triangle; with a "poly" only the
    bars inside the triangle become lines, and the shape survives loading, merging with edits and writing out."""
    # the bare function: bars on the left are inside the triangle's box but outside the triangle
    a = np.full((600, 800), 255, np.uint8)
    _text_bars(a, 100, 100, 5, 500)                      # five long bars, one under another
    tri = [[100, 100], [600, 100], [100, 350]]           # the upper-left half of that block
    reg = {"box": [100, 100, 600, 350], "poly": tri}
    w = ocr.whiten_outside(a, reg)
    assert w[110, 150] == 0 and w[110, 500] == 0          # inside near the top: kept
    assert w[340, 590] == 255                              # the far corner of the box: whitened
    assert (w[:, 700:] == 255).all() and (w[400:] == 255).all()
    assert ocr.whiten_outside(a, {"box": [100, 100, 600, 350]}) is a      # no poly: as before
    plain = ocr.segment(a, reg["box"])      # (without the shape: every bar whole)
    shaped = ocr.segment(w, reg["box"])
    assert sorted(g[2] for g in shaped) == [204, 304, 404, 504, 600] and all(g[2] == 600 for g in plain)

    # the whole way: text inside and outside a triangle on a page
    pr = make_project(tmp_path)
    page = np.full((1600, 1200), 255, np.uint8)
    _text_bars(page, 100, 100, 6)                         # inside the triangle
    _text_bars(page, 700, 100, 6)                         # outside it, but inside its box
    Image.fromarray(page).save(tmp_path / "a" / "1.png")
    box = [60, 80, 1100, 420]
    poly = [[60, 80], [600, 80], [60, 420]]                 # keeps the left bars, drops the right ones
    (tmp_path / "found.json").write_text(json.dumps({"A_1": [{"box": box, "poly": poly}]}), encoding="utf8")
    pr["printings"][0]["areas"] = {"mode": "file", "file": "found.json", "columns": False}
    pages = make_pages(pr, lambda *a: None)
    final, _ = areas.run(pr, pages, lambda *a: None)
    assert final["A_1"]["regions"][0]["poly"] == poly      # kept
    data = (tmp_path / "regions_data.js").read_text(encoding="utf8")
    assert '"poly"' in data                                # written back for the editor
    lines = ocr.make_lines(pr, final, [p for p in pages if p["id"] == "A_1"])
    assert lines and all(l["box"][2] < 700 for l in lines)  # nothing read from the bars outside the triangle
    first = np.array(Image.open(lines[0]["png"]))
    assert first.min() == 0

    # the editor's own file: a shape kept when merged with the program's areas
    edited = {"pages": {"A_1": {"edited": True, "regions": [{"box": box, "poly": poly}, {"box": [1, 2, 30, 40]}]}}}
    m = areas.merge({"A_1": []}, edited)
    assert m["A_1"]["regions"][0]["poly"] == poly and "poly" not in m["A_1"]["regions"][1]


def test_an_answer_survives_its_line_cut_again(tmp_path):
    """A review answer on a line whose box is then cut by a new edge (the line gets a new id): it goes to the word at
    the same place with the same reading, and is kept by the new line from then on."""
    pr = make_project(tmp_path)
    pages = make_pages(pr, log=lambda *a: None)
    json.dump({p["id"]: p["printing"] for p in pages}, open(os.path.join(pr.work, "pages_index.json"), "w"))

    def boxes(right):
        json.dump({"project": "synthetic", "pages": {pid: {"edited": True, "regions": [{"box": [60, 100, right, 600]}]}
                                                    for pid in ("A_1", "B_1")}},
                  open(tmp_path / "regions_edited.json", "w"))
        areas.run(pr, pages, log=lambda *a: None)
        regions = json.load(open(tmp_path / "regions.json", encoding="utf8"))["pages"]
        lines = ocr.make_lines(pr, regions, pages)
        fake_readings(pr, lines, {})
        return lines

    old_lines = boxes(1140)
    out = merge.run(pr, pages, log=lambda *a: None)
    w = next(x for x in out if x["word"] == "חכמים")
    json.dump({"answers": [{"id": f"{w['line']}|{w['k']}|{w['vote_choice']}", "line": w["line"], "k": w["k"],
                            "vote_choice": w["vote_choice"], "answer": "החכמים"}]},
              open(tmp_path / "review_decisions.json", "w", encoding="utf8"), ensure_ascii=False)
    new_lines = boxes(1000)                     # the right edge now cuts through every line ("letters" to x 1040)
    assert not {l["id"] for l in new_lines} & {l["id"] for l in old_lines if l["printing"] == "a"}
    out = merge.run(pr, pages, log=lambda *a: None)
    got = [x for x in out if x["how"] == "settled by hand"]
    assert len(got) == 1 and got[0]["word"] == "החכמים" and got[0]["vote_choice"] == "חכמים"
    kept = json.load(open(tmp_path / "review_decisions.json", encoding="utf8"))["answers"][0]
    assert kept["line"] == got[0]["line"] and kept["where"][0] == "A_1"


def test_an_answer_with_no_word_left_there_is_dropped():
    from hebrew_ocr_review.merge import find_moved
    a = {"line": "A_1_100_100_900_140", "k": 3, "vote_choice": "חכמים", "answer": "החכמים",
         "where": ["A_1", 400, 100, 480, 140]}
    near = ({"vote_choice": "חכמים", "word": "חכמים", "line": "A_1_100_100_700_140", "k": 3}, ["A_1", 405, 100, 478, 140])
    other = ({"vote_choice": "אמר", "word": "אמר", "line": "A_1_100_100_700_140", "k": 4}, ["A_1", 300, 100, 380, 140])
    assert find_moved(a, [other, near]) is near[0]
    assert find_moved(a, [other]) is None                      # the word was cut off: the answer is not used
    far = ({"vote_choice": "חכמים", "word": "חכמים", "line": "A_1_100_300_900_340", "k": 3}, ["A_1", 400, 300, 480, 340])
    assert find_moved(a, [far]) is None                        # the same word on another line is not it


def test_the_sentence_scorer_is_tried_again_when_the_graphics_card_does_not_answer(tmp_path, monkeypatch):
    import json as J
    from types import SimpleNamespace
    from hebrew_ocr_review import merge as M
    calls = []

    def run(cmd, env=None, **_):
        calls.append(env.get("CUDA_VISIBLE_DEVICES"))
        if len(calls) < 3:
            return SimpleNamespace(returncode=1, stderr="RuntimeError: CUDA error" if len(calls) == 1 else "")
        J.dump({"1": {"אמר": -1.0}}, open(cmd[-1], "w", encoding="utf8"))
        return SimpleNamespace(returncode=0, stderr="", stdout="1 places")
    monkeypatch.setattr(M.subprocess, "run", run)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)

    class Pr(dict):
        work = str(tmp_path)

        def path(self, p):
            return p
    ask = {"id": "1", "left": ["רבי"], "right": [], "cands": ["אמר"]}
    got = M.context_scores(Pr(context={"model": "m"}), [ask], log=lambda *_: None)
    assert got == {"1": {"אמר": -1.0}} and calls[2] == "-1"
