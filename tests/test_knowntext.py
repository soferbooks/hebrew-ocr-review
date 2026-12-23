"""What a known text says about the areas: a box whose words are the known text's is confirmed; a stretch of the known
text nobody read is a missing area (with a suggested box); a page with no area between two consecutive pages is empty.

SYNTHETIC TEST FIXTURE - not a real text: the words are made-up.
"""
import itertools
import json

from hebrew_ocr_review import knowntext
from hebrew_ocr_review.project import Project

LET = "אבגדהוזחטיכלמנסעפצקרשת"
# SYNTHETIC TEST FIXTURE - not a real text: 300 made-up, all different words
WORDS = ["".join(t) for t in itertools.islice(itertools.product(LET, repeat=3), 300)]


def build(tmp, pages, regions, ref_words=WORDS, misread=()):
    """pages: {page id: [(word index in the known text, line index)]}; every word gets a place on its page."""
    (tmp / "ref.txt").write_text(" ".join(ref_words), encoding="utf8")
    (tmp / "work").mkdir(exist_ok=True)
    words = []
    for pid, items in pages.items():
        for n, (j, line) in enumerate(items):
            x = 1000 - 60 * (n % 10)
            y = 100 + 50 * line
            words.append({"k": len(words), "word": "זזז" if j in misread else ref_words[j],
                          "where": {"v": [pid, x, y, x + 50, y + 40]},
                          "line": f"{pid}_100_{y}_1100_{y + 40}"})
    json.dump({"words": words}, open(tmp / "work" / "words.json", "w", encoding="utf8"))
    json.dump({"pages": {pid: {"regions": [{"box": b} for b in bs]} for pid, bs in regions.items()}},
              open(tmp / "regions.json", "w", encoding="utf8"))
    return Project({"_folder": str(tmp), "work": "work", "reference": {"file": "ref.txt"}})


def lines_of(a, b, per=10):
    return [(j, (j - a) // per) for j in range(a, b)]


def test_box_confirmed_and_not(tmp_path):
    pages = {"P_1": lines_of(0, 100), "P_2": lines_of(100, 200)}
    pr = build(tmp_path, pages, {"P_1": [[0, 0, 1200, 1000]], "P_2": [[0, 0, 1200, 1000]]},
               misread=set(range(100, 200, 2)))                 # half of page 2's words are read wrong
    res = knowntext.check(pr, log=lambda *a: None)
    assert res["boxes"]["P_1"][0]["confirmed"] and res["boxes"]["P_1"][0]["share"] == 1.0
    assert not res["boxes"]["P_2"][0]["confirmed"]
    assert knowntext.page_verdict(res, "P_1")[0] is True
    assert knowntext.page_verdict(res, "P_2")[0] is False


def test_missing_stretch_gets_a_flag_and_a_box(tmp_path):
    items = lines_of(0, 40) + [(j, (j - 20) // 10 + 4) for j in range(60, 100)]       # words 40-59 never read
    pr = build(tmp_path, {"P_1": items}, {"P_1": [[0, 0, 1200, 1000]]})
    res = knowntext.check(pr, log=lambda *a: None)
    m = res["missing"]["P_1"]
    assert len(m) == 1 and m[0]["words"] == 20 and m[0]["starts"].startswith(WORDS[40])
    assert m[0]["box"] and m[0]["box"][1] < m[0]["box"][3]      # a box between the lines
    ok, miss = knowntext.page_verdict(res, "P_1")
    assert miss


def test_page_with_nothing_between_neighbours_is_empty(tmp_path):
    pages = {"P_1": lines_of(0, 100), "P_2": [], "P_3": lines_of(100, 200)}
    pr = build(tmp_path, pages, {"P_1": [[0, 0, 1200, 1000]], "P_2": [], "P_3": [[0, 0, 1200, 1000]]})
    assert knowntext.check(pr, log=lambda *a: None)["empty"] == ["P_2"]
    # the text goes on over the page (words 100-139 are on neither side): not empty
    pages = {"P_1": lines_of(0, 100), "P_2": [], "P_3": lines_of(140, 240)}
    pr = build(tmp_path, pages, {"P_1": [[0, 0, 1200, 1000]], "P_2": [], "P_3": [[0, 0, 1200, 1000]]})
    assert knowntext.check(pr, log=lambda *a: None)["empty"] == []


def test_no_known_text_no_check(tmp_path):
    (tmp_path / "work").mkdir()
    assert knowntext.check(Project({"_folder": str(tmp_path), "work": "work"})) is None
