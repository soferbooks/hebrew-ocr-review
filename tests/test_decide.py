# SYNTHETIC TEST FIXTURE - not a real text
import json
from collections import Counter

from hebrew_ocr_review import decide as D


def word(w, options, doubt=True, readings=None):
    return {"word": w, "vote_choice": w, "options": options, "doubt": doubt,
            "readings": readings or {f"v e{i}": [f, 0.5] for i, f in enumerate(options)}, "where": {"v": ["p", 0, 0, 1, 1]}}


def test_a_mix_of_two_readings_is_offered():
    r = word("ר", {"ר": 0.4, "[ד]": 0.4, "": 0.2})
    assert D.mixed_choices(r) == 1
    assert {"ר", "[ר]", "ד", "[ד]", ""} == set(r["options"])


def test_mixes_people_typed():
    assert "(שבת" in D.mixes("(שבח", "ושבת")
    r = word("ודומה", {"ודומה": 0.5, "(דומה]": 0.3, "(דומר)": 0.2})
    D.mixed_choices(r)
    assert "[דומה]" in r["options"] and len(r["options"]) <= 4


def test_one_difference_makes_no_mix():
    assert D.mixes('מנ"ל', 'מנ"ל.') == [] and D.mixes("אלא", "אנא") == []


def test_note_letter_settled_by_the_one_before():
    ws = [word("[ק]", {"[ק]": 1.0}, doubt=False), word("ר", {"ר": 0.4, "[ד]": 0.4})]
    assert D.note_order(ws) == 1
    assert ws[1]["word"] == "[ר]" and not ws[1]["doubt"]


def test_note_letter_left_when_the_order_does_not_say():
    ws = [word("[א]", {"[א]": 1.0}, doubt=False), word("ר", {"ר": 0.4, "[ד]": 0.4})]
    assert D.note_order(ws) == 0 and ws[1]["doubt"]


def test_phrase_settles_only_when_the_other_reading_is_never_there(tmp_path):
    d = tmp_path / "lib" / "X" / "Hebrew"
    d.mkdir(parents=True)
    (d / "merged.json").write_text(json.dumps({"text": ["התם <b>בירושלמי</b> אמר"] * 5}, ensure_ascii=False), encoding="utf8")
    counts = D.count_phrases([str(tmp_path / "lib")], {("התם", "בירושלמי"), ("חתם", "בירושלמי")})
    by = {"חתם": [None, ("חתם", "בירושלמי")], "התם": [None, ("התם", "בירושלמי")]}
    assert D.phrase_winner(by, counts) == "התם"
    assert D.phrase_winner(by, counts + Counter({("חתם", "בירושלמי"): 1})) is None


def test_fixes_are_counted_by_reader(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"project": "k", "answers": [{"line": "l", "k": 1, "vote_choice": "חתם", "answer": "התם"}]},
                            ensure_ascii=False), encoding="utf8")
    w = tmp_path / "w.json"
    w.write_text(json.dumps({"words": [{"line": "l", "vote_choice": "חתם", "readings": {"v kraken": ["חתם", 1]}}]},
                            ensure_ascii=False), encoding="utf8")
    t = D.collect_fixes([str(a)], {"k": [str(w)]})
    assert t["kraken"] == {"right": 0, "n": 1, "mixes_up": {"הח": 1}}
    model = {"other kraken": {"n": 10, "right": 9, "sub": Counter()}}
    D.add_fixes(model, t)
    assert model["other kraken"]["n"] == 13 and model["other kraken"]["sub"]["הח"] == 3


def _numbers(marks):
    return [{"word": f"({m})", "how": "sure by the readers", "conf": 0.9, "options": {}} for m in marks]


def test_a_number_misread_is_put_right_by_the_numbers_around_it():
    from hebrew_ocr_review import decide as D
    w = _numbers(["מה", "מו", "מז", "מח", "מט", "נ", "גא", "נב", "נג", "נד"])
    assert D.number_order(w, log=lambda *_: None) == 1
    assert w[6]["word"] == "(נא)" and w[6]["how"] == "settled by the order of the numbers"


def test_brackets_that_do_not_count_up_are_left_alone():
    from hebrew_ocr_review import decide as D
    marks = ["שם", "ג", "קכ", "ה", "שם", "יב", "גא", "ד", "צ", "ב"]
    w = _numbers(marks)
    assert D.number_order(w, log=lambda *_: None) == 0
    assert [x["word"] for x in w] == [f"({m})" for m in marks]


# ---- the only real word; one letter read as two

def _doubt(word, readings, vote=None, options=None):
    return {"word": word, "doubt": True, "how": "in doubt", "conf": 0.5, "vote_choice": vote or word,
            "readings": {str(i): [t, 0.5, 0.5] for i, t in enumerate(readings)},
            "options": options or {t: 0.4 for t in dict.fromkeys(readings)}}


def test_only_real_word_is_settled():
    lib = D.V.WordList({"נמחק": 900, "חלכה": 60, "הלכה": 90000})
    a = _doubt("נמחק", ["נמחק", "גמחק"])
    b = _doubt("גמחק", ["נמחק", "גמחק"])                # (the vote chose the other: a person looks)
    c = _doubt("חלכה", ["חלכה", "חלכח"])                # (a far commoner word stands as near)
    c2 = _doubt("חלכה", ["חלכה", "הלכח"])
    assert D.plain_words([a, b, c, c2], lib, lambda *x: None) == 1
    assert not a["doubt"] and a["word"] == "נמחק" and b["doubt"] and c["doubt"] and c2["doubt"]


def test_rashis_name():
    lib = D.V.WordList({"דשי": 80, "רשי": 9000})
    a = _doubt('דש"י', ['דש"י', 'ורש"י'], options={'דש"י': 0.5, 'רש"י': 0.4})
    b = _doubt('דש"י', ['דש"י', 'רש"י.'])
    assert D.plain_words([b], lib, lambda *x: None) == 1 and b["word"] == 'רש"י.'
    D.plain_words([a], lib, lambda *x: None)
    assert a["doubt"]                                   # (two forms of the name: which one is a person's to say)


def test_one_letter_as_two():
    r = _doubt("דבר", ["דבר", "רבר"], options={"דבר": 0.5, "רבר": 0.4, "דרבר": 0.45})
    assert D.one_letter_as_two([r], lambda *x: None) == 1 and list(r["options"]) == ["דבר", "רבר"]
    r = _doubt("דבר", ["דבר", "רבר", "דרבר"], options={"דבר": 0.5, "דרבר": 0.45, "רבר": 0.3})
    D.one_letter_as_two([r], lambda *x: None)
    assert list(r["options"]) == ["דבר", "רבר", "דרבר"] and r["options"]["דרבר"] < 0.3


def test_the_good_readers_agree_against_a_poor_one():
    good = ["tess:a", "kraken", "kraken:own"]
    r = word("אמר", {"אמר": 0.5, "כנס": 0.5}, readings={"v tess:a": ["אמר", 1], "v kraken": ["אמר", 1],
                                                       "v kraken:own": ["אמר", 1], "v paddle": ["כנס", 1]})
    two = word("אמר", {"אמר": 0.5}, readings={"v tess:a": ["אמר", 1], "v kraken": ["אמר", 1], "v kraken:own": ["אמד", 1],
                                              "w paddle": ["אמר", 1]})
    print_too = {**two, "readings": {**two["readings"], "w kraken": ["אמר", 1]}}
    assert D.readers_agree([r, two, print_too], good, ["paddle"], log=lambda *_: None) == 2
    assert (r["doubt"], two["doubt"], print_too["doubt"]) == (False, True, False)
