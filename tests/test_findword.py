"""The word to check found again in each printing's own words, for the review's close-ups.

SYNTHETIC TEST FIXTURE - not a real text: the words are made-up and the boxes drawn by hand.
"""
from hebrew_ocr_review import findword as F

# SYNTHETIC TEST FIXTURE - not a real text
L1 = {"id": "A_1_0_0_400_40", "page": "A_1", "printing": "a", "region": 0, "box": [0, 0, 400, 40]}
L2 = {"id": "A_1_0_50_400_90", "page": "A_1", "printing": "a", "region": 0, "box": [0, 50, 400, 90]}


def row(words, w=80):
    """Words right to left, each w wide: [[word, conf, box in the line]]."""
    return [[t, 0.9, [400 - (i + 1) * w, 0, 400 - i * w - 5, 30]] for i, t in enumerate(words)]


def rd(l1, l2):
    return {"tess:x": ({}, {L1["id"]: l1, L2["id"]: l2})}


def test_context_picks_the_right_one_of_two_alike():
    # "רבי" twice; the one after "אמר" and before "שמעון" is meant
    r = F.find(["רבי"], ["כך", "אמר"], ["שמעון", "בן"], [L1, L2],
               rd(row(["רבי", "יהודה", "כך", "אמר", "רבי"]), row(["שמעון", "בן", "יוחאי"])))
    assert r["box"] == [0, 0, 75, 30]


def test_a_box_reaching_over_the_words_before_is_cut_back():
    words = row(["על", "ידי", "טבילה", "שאינו"])
    words[2][2] = [165, 2, 391, 27]                  # (as Tesseract does at times: over "ידי" and "על")
    r = F.find(["טבילה"], ["על", "ידי"], ["שאינו"], [L1], {"tess:x": ({}, {L1["id"]: words})})
    assert r["box"] == [165, 2, 239, 27]


def test_two_words_read_as_one_get_the_first_part_only():
    r = F.find(["דוקא"], ["דלאו"], ["דבר", "אחד"], [L1], rd(row(["דלאו", "דוקאדבר", "אחד"], w=120), []))
    x0, _, x1, _ = r["box"]
    assert x1 == 275 and 275 - x0 < 0.7 * 115       # (the right-hand part of the stuck word's box)


def test_a_word_not_there_gets_no_box():
    r = F.find(["זבולון"], ["כך", "אמר"], ["שמעון"], [L1, L2],
               rd(row(["רבי", "יהודה", "כך", "אמר", "רבי"]), row(["שמעון", "בן", "יוחאי"])))
    assert r["box"] is None


def test_locate_marks_the_line_lightly_when_the_printing_lacks_the_word():
    words = [{"word": t, "where": {"a line": L1["id"], "a": ["A_1", 0, 0, 10, 10], "a word": True}}
             for t in ("כך", "אמר")] + [{"word": "זבולון", "where": {}, "options": {"זבולון": 0.9}}] + \
            [{"word": t, "where": {"a line": L2["id"], "a": ["A_1", 0, 50, 10, 60], "a word": True}}
             for t in ("שמעון", "בן")]
    r_ = rd(row(["רבי", "יהודה", "כך", "אמר"]), row(["שמעון", "בן", "יוחאי"]))
    order = F.reading_order([L1, L2], words, "a")
    got = F.locate(words, 2, "a", r_, order)
    assert got["approx"] and got["lacks"] and got["box"] in (L1["box"], L2["box"])
    # and a word it has: its own box
    got = F.locate(words, 3, "a", r_, order)
    assert not got["approx"] and got["box"] == [320, 50, 395, 80]


def test_a_word_keeps_its_id_when_its_number_moves():
    from hebrew_ocr_review import review as R
    earlier = {("L1", "רבי"): [(10, "L1|10|רבי"), (40, "L1|40|רבי")]}
    assert R.same_id(earlier, {"line": "L1", "k": 37, "vote_choice": "רבי"}) == "L1|40|רבי"
    assert R.same_id(earlier, {"line": "L1", "k": 8, "vote_choice": "רבי"}) == "L1|10|רבי"
    assert R.same_id(earlier, {"line": "L2", "k": 8, "vote_choice": "רבי"}) == "L2|8|רבי"


def test_hand_boxes_that_are_last_runs_areas_are_not_cut_again(tmp_path):
    import json
    from types import SimpleNamespace
    from hebrew_ocr_review import areas as A
    (tmp_path / "regions.json").write_text(json.dumps({"pages": {
        "A_1": {"regions": [{"box": [0, 0, 100, 50]}, {"box": [0, 51, 40, 200]}]},
        "A_2": {"regions": [{"box": [0, 0, 100, 200]}]}}}), encoding="utf8")
    final = {"A_1": {"edited": True, "regions": [{"box": [0, 0, 100, 50]}, {"box": [0, 51, 40, 200]}]},
             "A_2": {"edited": True, "regions": [{"box": [0, 0, 90, 200]}]},       # (redrawn: cut as always)
             "A_3": {"edited": False, "regions": [{"box": [0, 0, 10, 10]}]}}
    assert A.as_last_time(SimpleNamespace(folder=str(tmp_path)), final) == {"A_1"}


def test_a_box_put_in_the_edits_by_a_program_keeps_its_note():
    from hebrew_ocr_review import areas as A
    got = A.merge({"A_1": [], "A_2": []}, {"pages": {
        "A_1": {"edited": True, "regions": [{"box": [0, 0, 10, 10]}]},
        "A_2": {"edited": True, "regions": [{"box": [0, 0, 10, 10], "note": "found by the program"}]}}})
    assert got["A_1"]["regions"][0]["note"] == "drawn by hand"
    assert got["A_2"]["regions"][0]["note"] == "found by the program"


def test_a_piece_of_a_word_only_the_base_has_is_not_a_word():
    from hebrew_ocr_review.merge import split_part
    assert split_part("ציא", "להוציא", last=True)            # להוציא read as להו + ציא
    assert split_part("אח", "אחרונות", last=False)
    assert not split_part("טמא", "טמא", last=True)            # a word said twice
    assert not split_part("אבר", "להוציא", last=True)


def test_a_lone_mishnah_number_is_a_mark():
    from hebrew_ocr_review.merge import is_number_mark
    assert is_number_mark("יד") and is_number_mark("ג")
    assert not is_number_mark("בבות") and not is_number_mark("ש.")


def test_the_page_text_is_line_by_line_as_printed():
    from hebrew_ocr_review.review import page_lines
    lines = [{"id": "P_1_a", "page": "P_1", "region": 1, "box": [0, 10, 100, 30]},
             {"id": "P_1_b", "page": "P_1", "region": 0, "box": [0, 50, 100, 70]},
             {"id": "P_1_c", "page": "P_1", "region": 0, "box": [0, 10, 100, 30]},
             {"id": "P_1_big", "page": "P_1", "region": 0, "box": [0, 0, 100, 9], "big": True},
             {"id": "V_1_a", "page": "V_1", "region": 0, "box": [0, 10, 100, 30]}]
    words = [{"where": {"p line": "P_1_c", "v line": "V_1_a"}}, {"where": {"p line": "P_1_c"}},
             {"where": {"p line": "P_1_b"}}, {"where": {}}, {"where": {"p line": "P_1_a"}}]
    got = page_lines(words, lines, {"P_1"})          # (a page not shown, V_1, is never sent)
    assert list(got) == ["P_1"]
    assert [l["ks"] for l in got["P_1"]] == [[0, 1], [2], [4]]       # area 0 top to bottom, then area 1
