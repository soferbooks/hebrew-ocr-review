"""The volunteer package: no reader names, no reference choices, only public-domain pictures, smaller pictures.

SYNTHETIC TEST FIXTURE - not a real text: pictures are drawn blocks and the words are made-up.
"""
import json
import os

import pytest
from PIL import Image

from hebrew_ocr_review import volunteer as V
from hebrew_ocr_review.project import load

P_PUBLIC = {"key": "a", "label": "Print A", "role": "anchor", "engines": ["tess:x"], "public_domain": True}
@pytest.fixture(autouse=True)
def private_names(tmp_path_factory, monkeypatch):
    f = tmp_path_factory.mktemp("settings") / "s.json"
    f.write_text(json.dumps({"private_names": ["secretlib", "private-scans"]}), encoding="utf8")
    monkeypatch.setenv("HEBREW_OCR_SETTINGS", str(f))


def test_no_list_of_private_names_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HEBREW_OCR_SETTINGS", str(tmp_path / "none.json"))
    with pytest.raises(V.VolunteerError, match="private_names"):
        V.private_names()


P_LEARN = {"key": "r", "label": "Learn R", "role": "vote", "engines": [], "learning": True}


def make(tmp, printings, pic_key="a", hidden=False):
    pj = {"key": "syn", "title": "T", "work": "work", "printings": printings, "engines": {},
          "volumes": [{"label": "Volume 1", "pages": [1, 5]}]}
    (tmp / "p.json").write_text(json.dumps(pj), encoding="utf8")
    os.makedirs(tmp / "work")
    (tmp / "work" / "pages_index.json").write_text(json.dumps({"A_1": "a", "A_9": "a"}))
    rv = tmp / "review"
    os.makedirs(rv / "img" / "near")
    os.makedirs(rv / "img" / "pages")
    Image.new("L", (760, 400), 200).save(rv / "img" / "near" / f"1_{pic_key}.jpg", "JPEG", quality=90)
    Image.new("L", (560, 800), 200).save(rv / "img" / "pages" / "A_1.jpg", "JPEG", quality=55)
    item = {"n": 1, "k": 0, "id": "A_1_1_2_3_4|0|אבג", "line": "A_1_1_2_3_4", "note": "", "vote_choice": "אבג",
            "word": "אבג", "conf": 0.7, "options": [["אבג", 0.7], ["אבד", 0.2], ["אבה", 0.1]], "filled": "",
            "readings": [["Print A - Tesseract (x)", "אבג", 0.5, 0.9], ["Learn R - Kraken", "אבה", None, 0.9],
                         ["Print A - Paddle", "אבד", None, 0.8]],
            "pictures": [{"printing": "Print A", "img": f"img/near/1_{pic_key}.jpg", "w": 760, "h": 400,
                          "box": [10, 10, 50, 50], "approx": False, "lacks": False, "page": "A_1", "at": [0, 0, 5, 5]}]}
    data = {"project": {"key": "syn", "title": "T", "name": "n", "version": "v"}, "flag_below": 0.8,
            "strengths": {"a tess:x": {"right": 0.9, "mixes_up": []}}, "source_names": {"a tess:x": "Print A - Tesseract"},
            "explain": "3 readers read every word", "filled_key": "", "text": ["אבג"], "items": [item], "notes": [],
            "filled": [], "page_lines": {"A_1": [], "A_9": []},
            "pages": [{"id": "A_1", "label": "p1", "img": "img/pages/A_1.jpg", "w": 560, "h": 800,
                       "regions": [{"box": [0, 0, 9, 9]}], "none_here": False, "edited": False,
                       "auto": [{"box": [0, 0, 9, 9], "note": "5 words matched the reference text"}]}],
            "edited_pages": {}, "made": "2026-01-01"}
    (rv / "data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    (rv / "data.js").write_text("window.REVIEW = {};")
    (rv / "review.html").write_text('<html><head><script src="data.js"></script></head><body></body></html>')
    return load(str(tmp / "p.json"))


def test_clean_copy(tmp_path):
    pr = make(tmp_path, [P_PUBLIC, P_LEARN])
    before, after = V.make(pr, str(tmp_path / "out"), log=lambda *a: None)
    out = tmp_path / "out"
    assert sorted(os.listdir(out)) == ["data.json", "img", "review.html"]
    raw = (out / "data.json").read_text(encoding="utf8")
    for bad in ("source_names", "strengths", "explain", "readings", "Tesseract", "Paddle", "Kraken", "reference"):
        assert bad not in raw
    d = json.loads(raw)
    it = d["items"][0]
    assert [o[0] for o in it["options"]] == ["אבג", "אבד"]       # the choice only the learning printing read is gone
    assert it["volume"] == "Volume 1" and it["conf"] == 0.7 and it["id"].startswith("A_1")
    assert it["pictures"][0]["img"].endswith(".webp") and os.path.exists(out / it["pictures"][0]["img"])
    assert "data.js" not in (out / "review.html").read_text()
    assert after < before


def test_picture_of_a_printing_not_public_domain_refused(tmp_path):
    hidden = dict(P_PUBLIC, key="a", public_domain=False)
    pr = make(tmp_path, [hidden])
    with pytest.raises(V.VolunteerError):
        V.make(pr, str(tmp_path / "out"), log=lambda *a: None)


def test_picture_of_another_printing_refused(tmp_path):
    pr = make(tmp_path, [P_PUBLIC, dict(P_LEARN, learning=False, show_pictures=False)], pic_key="r")
    with pytest.raises(V.VolunteerError):
        V.make(pr, str(tmp_path / "out"), log=lambda *a: None)


def test_forbidden_source_path_refused(tmp_path):
    bad = dict(P_PUBLIC, images="C:/Users/x/private-scans/shas")
    pr = make(tmp_path, [bad])
    with pytest.raises(V.VolunteerError):
        V.make(pr, str(tmp_path / "out"), log=lambda *a: None)


def test_scan_catches_a_leak(tmp_path):
    pr = make(tmp_path, [P_PUBLIC])
    V.make(pr, str(tmp_path / "out"), log=lambda *a: None)
    d = json.loads((tmp_path / "out" / "data.json").read_text(encoding="utf8"))
    d["items"][0]["note"] = "from Secretlib"
    (tmp_path / "out" / "data.json").write_text(json.dumps(d), encoding="utf8")
    with pytest.raises(V.VolunteerError):
        V.scan(str(tmp_path / "out"))


# ---------------------------------------------------------------- boxes only
def make_boxes_project(tmp, printings=None):
    pj = {"key": "syn", "title": "T", "work": "work", "printings": printings or [P_PUBLIC], "engines": {}}
    (tmp / "p.json").write_text(json.dumps(pj), encoding="utf8")
    os.makedirs(tmp / "work" / "pages")
    (tmp / "work" / "pages_index.json").write_text(json.dumps({"A_1": "a", "A_2": "a"}))
    Image.new("L", (2000, 3000), 220).save(tmp / "work" / "pages" / "A_1.png")
    Image.new("L", (2000, 3000), 220).save(tmp / "work" / "pages" / "A_2.png")
    regs = {"A_1": {"regions": [{"box": [100, 200, 1000, 2000], "note": "x"},
                                {"box": [1003, 201, 1900, 2501], "note": "y", "poly": [[1003, 201], [1900, 201], [1900, 2501]]}],
                    "none_here": False, "edited": False},
            "A_2": {"regions": [], "none_here": True, "edited": True}}
    (tmp / "regions.json").write_text(json.dumps({"pages": regs}), encoding="utf8")
    (tmp / "work" / "layout_flags.json").write_text(json.dumps(
        {"pages": {"A_1": [{"box": [100, 200, 1000, 2000], "rule": 2, "why": "a second box in the same column", "used": True}]}}))
    return load(str(tmp / "p.json"))


def test_boxes_package_and_round_trip(tmp_path):
    pr = make_boxes_project(tmp_path)
    out = tmp_path / "out"
    V.make_boxes(pr, str(out), log=lambda *a: None)
    assert sorted(os.listdir(out)) == ["boxes.json", "img"]
    d = json.loads((out / "boxes.json").read_text(encoding="utf8"))
    p1 = d["pages"][0]
    assert (p1["page"], p1["width"], p1["height"]) == ("A_1", 1000, 1500)
    assert p1["boxes"][0] == [50, 100, 500, 1000] and p1["flags"] == [
        {"box": 0, "rule": 2, "text": "a second box in the same column"}]
    assert d["pages"][1]["boxes"] == [] and os.path.exists(out / "img" / "pages" / "A_2.webp")
    # who needs a person: a page with a flag, a page with no boxes (a blank one: nothing to suggest); the one before
    assert p1["needs_person"] and 0 <= p1["sure"] < 100 and p1["prev"] is None
    a2 = d["pages"][1]
    assert a2["needs_person"] and a2["sure"] == 0 and a2["suggested"] == [] and a2["prev"] == "A_1"
    assert d["needs_person_below"] == {"A": 0} or "A" in d["needs_person_below"]
    # round trip: the boxes as they are -> nothing changes
    ans = tmp_path / "regions_edited_in.json"
    ans.write_text(json.dumps({p["page"]: p["boxes"] for p in d["pages"]}))
    target = tmp_path / "edited_out.json"
    assert V.take_in(pr, str(ans), str(target), log=lambda *a: None) == []
    assert not target.exists()
    # a changed page: scaled back, a kept box keeps its exact old value
    ans.write_text(json.dumps({"A_1": [p1["boxes"][0], [10, 20, 30, 40]], "A_2": [[0, 0, 100, 100]]}))
    assert V.take_in(pr, str(ans), str(target), log=lambda *a: None) == ["A_1", "A_2"]
    e = json.loads(target.read_text(encoding="utf8"))["pages"]
    assert [r["box"] for r in e["A_1"]["regions"]] == [[100, 200, 1000, 2000], [20, 40, 60, 80]]
    assert e["A_1"]["edited"] and e["A_2"]["regions"][0]["box"] == [0, 0, 200, 200] and not e["A_2"]["none_here"]


def test_boxes_not_public_domain_refused(tmp_path):
    pr = make_boxes_project(tmp_path, [dict(P_PUBLIC, public_domain=False)])
    with pytest.raises(V.VolunteerError):
        V.make_boxes(pr, str(tmp_path / "out"), log=lambda *a: None)


def test_boxes_scan_catches_a_name(tmp_path):
    pr = make_boxes_project(tmp_path)
    (tmp_path / "work" / "layout_flags.json").write_text(json.dumps(
        {"pages": {"A_1": [{"box": [1, 2, 3, 4], "rule": 1, "why": "from Secretlib", "used": True}]}}))
    with pytest.raises(V.VolunteerError):
        V.make_boxes(pr, str(tmp_path / "out"), log=lambda *a: None)


def _two_columns(path, shift=0):
    from PIL import ImageDraw
    im = Image.new("L", (2000, 3000), 255)
    dr = ImageDraw.Draw(im)
    for y in range(500 + shift, 2400 + shift, 70):
        dr.rectangle([200, y, 950, y + 30], fill=0)
        dr.rectangle([1050, y, 1800, y + 30], fill=0)
    im.save(path)


def test_boxes_hand_drawn_is_sure_and_a_page_with_none_is_fitted_from_its_neighbour(tmp_path):
    pr = make_boxes_project(tmp_path)
    (tmp_path / "work" / "layout_flags.json").write_text(json.dumps({"pages": {}}))
    rg = json.loads((tmp_path / "regions.json").read_text())
    rg["pages"]["A_1"]["edited"] = True
    # A_1's boxes are a little off its text; A_2 (no boxes) has the same two columns, a little lower
    rg["pages"]["A_1"]["regions"] = [{"box": [160, 450, 1000, 2440], "note": "x"},
                                     {"box": [1000, 450, 1860, 2440], "note": "y"}]
    rg["pages"]["A_1"].pop("poly", None)
    _two_columns(tmp_path / "work" / "pages" / "A_1.png")
    _two_columns(tmp_path / "work" / "pages" / "A_2.png", shift=0)
    (tmp_path / "regions.json").write_text(json.dumps(rg))
    V.make_boxes(pr, str(tmp_path / "out"), log=lambda *a: None)
    d = json.loads((tmp_path / "out" / "boxes.json").read_text(encoding="utf8"))
    p1, p2 = d["pages"]
    assert p1["sure"] == 100 and not p1["needs_person"] and p1["suggested"] == []
    assert p2["needs_person"] and len(p2["suggested"]) == 2
    (l0, t0, r0, b0), (l1, t1, r1, b1) = p2["suggested"]
    assert abs(l0 - 98) <= 6 and abs(r0 - 477) <= 6 and abs(l1 - 523) <= 6 and abs(r1 - 902) <= 6   # hugging the text
    assert abs(t0 - 247) <= 6 and abs(b0 - 1208) <= 8                                                 # (followed it down)


def test_no_neighbour_with_boxes_or_a_poor_fit_gives_no_suggestion(tmp_path):
    import numpy as np
    _two_columns(tmp_path / "p.png")
    gray = np.array(Image.open(tmp_path / "p.png").resize((1000, 1500)))
    assert V.suggest_from_neighbours(gray, []) == []                      # no neighbour: nothing, never a whole page
    assert V.suggest_from_neighbours(gray, [[[0, 0, 1000, 1500]]]) == []  # a whole-page box is never given
    assert V.suggest_from_neighbours(gray, [[[300, 300, 600, 900]]]) == []  # edges cutting through text: a poor fit


def test_the_clearer_printing_picture_goes_first(tmp_path):
    """SYNTHETIC TEST FIXTURE - not a real text: a sharp black bar picture and a blurred grey one."""
    from hebrew_ocr_review import volunteer as V
    import numpy as np
    from PIL import Image, ImageFilter
    sharp = np.full((80, 200), 255, np.uint8)
    sharp[30:50, 20:180] = 0
    Image.fromarray(sharp).save(tmp_path / "a.png")
    Image.fromarray(sharp).filter(ImageFilter.GaussianBlur(6)).point(lambda v: 90 + v // 3).save(tmp_path / "b.png")
    items = [{"pictures": [{"printing": "Blur", "img": "b.png", "at": [0, 0, 200, 80]},
                           {"printing": "Sharp", "img": "a.png", "at": [0, 0, 200, 80]}]}]
    V.order_pictures(items, str(tmp_path))
    assert [p["printing"] for p in items[0]["pictures"]] == ["Sharp", "Blur"]
    items[0]["pictures"][0]["approx"] = True            # (only its line, not the word: the other goes first)
    V.order_pictures(items, str(tmp_path))
    assert items[0]["pictures"][0]["printing"] == "Blur"


def test_only_passages_keeps_words_and_boxes_of_the_passages(tmp_path):
    """SYNTHETIC TEST FIXTURE - not a real text."""
    class Pr(dict):
        def path(self, f):
            return str(tmp_path / f)
    (tmp_path / "pass.json").write_text(json.dumps(
        {"passages": [{"page": "A_1", "ks": [3, 5], "box": [10, 20, 30, 40]}]}), encoding="utf8")
    data = {"items": [{"n": 1, "k": 1}, {"n": 2, "k": 4}, {"n": 3, "k": 9}],
            "pages": [{"id": "A_1", "regions": [{"box": [0, 0, 99, 99]}], "auto": [], "edited": True},
                      {"id": "A_2", "regions": [{"box": [1, 1, 2, 2]}]}]}
    got = V.only_passages(Pr({"passages_file": "pass.json"}), data, log=lambda *a: None)
    assert [it["k"] for it in got["items"]] == [4] and got["items"][0]["n"] == 1
    assert got["pages"][0]["regions"] == [{"box": [10, 20, 30, 40]}] and got["pages"][0]["edited"] is False
    assert got["pages"][1]["regions"] == [{"box": [1, 1, 2, 2]}]


def test_public_scans_folder(monkeypatch):
    """Only the way to a declared folder of public scans is passed over; a private name under it, a sister folder and
    a way back out of it are still refused."""
    from hebrew_ocr_review import settings
    from hebrew_ocr_review import volunteer as V
    monkeypatch.setattr(settings, "read", lambda: {"private_names": ["secretlib"], "public_scans": ["D:/SecretLib/public"]})
    pr = lambda f: {"printings": [{"key": "a", "public_domain": True, "pdf": f}]}
    assert V.allowed_printings(pr("D:\\SecretLib\\public\\x\\x.pdf")) == {"a": "a"}
    for bad in ("D:/SecretLib/public2/x.pdf", "D:/SecretLib/x.pdf", "D:/SecretLib/public/secretlib/x.pdf",
                "D:/SecretLib/public/../modern/x.pdf"):
        with pytest.raises(V.VolunteerError):
            V.allowed_printings(pr(bad))
