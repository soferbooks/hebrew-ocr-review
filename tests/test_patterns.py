"""SYNTHETIC TEST FIXTURE - not a real text: the text's own patterns decide a doubt before a person is asked."""
from hebrew_ocr_review import patterns as P


def word(w, options, readings, frm="both printings"):
    return {"word": w, "vote_choice": w, "doubt": True, "how": "in doubt", "options": options, "from": frm,
            "readings": {f"s{i}": [t, 0.9] for i, t in enumerate(readings)}}


def plain(w):
    return {"word": w, "doubt": False, "how": "sure by the readers", "options": {w: 1.0}, "readings": {}, "from": "both printings"}


def test_numbers():
    assert P.is_number("נג:)") and P.is_number("קד") and P.is_number("טז") and P.is_number("יב")
    assert not P.is_number("יכ") and not P.is_number("גנ") and not P.is_number("אבג")


def test_a_reference_in_brackets_is_decided_and_a_no_word_dropped():
    pat = P.Patterns({"אבגד": 50}, least=3)
    ws = [plain("אבגד"), plain("בנזיר"), word("ודף", {"ודף": 0.5, "(דף": 0.4, "(רף": 0.1}, ["ודף", "(דף", "(דף", "(רף"]),
          plain("נג:)"), plain("אבגד")]
    assert P.settle(ws, pat, log=lambda *_: None) == 1
    assert ws[2]["word"] == "(דף" and not ws[2]["doubt"] and ws[2]["how"] == P.HOW


def test_two_real_words_stay_in_doubt_and_only_words_are_offered():
    pat = P.Patterns({"אבג": 50, "אבד": 40}, least=3)
    ws = [plain("אבג"), word("אבג", {"אבג": 0.5, "אבד": 0.4, "אבגגג": 0.1}, ["אבג", "אבד", "אבד", "אבגגג"]), plain("אבג")]
    assert P.settle(ws, pat, log=lambda *_: None) == 0
    assert ws[1]["doubt"] and set(ws[1]["options"]) == {"אבג", "אבד"}


def test_a_word_only_one_printing_has_is_left_to_a_person():
    pat = P.Patterns({"אבג": 50}, least=3)
    ws = [plain("אבג"), word("אבג", {"אבג": 0.6, "אבגגג": 0.4}, ["אבג", "אבג"], frm="only in X"), plain("אבג")]
    assert P.settle(ws, pat, log=lambda *_: None) == 0 and ws[1]["doubt"]


def test_a_rare_form_a_letter_from_a_common_one_is_no_word():
    pat = P.Patterns({"אבג": 5000, "אבד": 4}, least=3)
    ws = [plain("אבג"), word("אבד", {"אבד": 0.6, "אבג": 0.4}, ["אבד", "אבד", "אבג", "אבג"]), plain("אבג")]
    assert P.settle(ws, pat, log=lambda *_: None) == 1 and ws[1]["word"] == "אבג"


def test_a_known_word_one_letter_from_readings_that_are_no_word_is_offered_and_chosen():
    # (the real case: "אפילי" read by the readers, the common word "אפילו" a final י/ו away)
    pat = P.Patterns({"אבגדו": 9000, "אבגדי": 2, "הלך": 5000}, least=3)
    ws = [plain("הלך"), word("אבגדת", {"אבגדת": 0.8, "מבגדת": 0.2}, ["אבגדת", "אבגדת", "מבגדת"]), plain("הלך")]
    ws[1]["options"] = {"אבגדת": 0.8, "מבגדת": 0.2}
    pat2 = P.Patterns({"אבגדו": 9000, "הלך": 5000}, least=3)
    # ת/ו is no pair the readers mix up, and no reading has a ו there: not offered
    assert P.settle(ws, pat2, log=lambda *_: None) == 0 and "אבגדו" not in ws[1]["options"]
    ws = [plain("הלך"), word("אבגדי", {"אבגדי": 0.8, "מבגדי": 0.2}, ["אבגדי", "אבגדי", "מבגדי"]), plain("הלך")]
    assert P.settle(ws, pat2, log=lambda *_: None) == 1
    assert ws[1]["word"] == "אבגדו" and not ws[1]["doubt"] and ws[1]["how"] == P.HOW


def test_a_reading_that_is_already_a_word_is_never_changed_by_the_one_letter_rule():
    pat = P.Patterns({"אבגדו": 90000, "אבגדי": 40, "הלך": 5000}, least=3)
    ws = [plain("הלך"), word("אבגדי", {"אבגדי": 0.8, "מבגדי": 0.2}, ["אבגדי", "אבגדי", "מבגדי"]), plain("הלך")]
    P.settle(ws, pat, log=lambda *_: None)
    assert ws[1]["word"] == "אבגדי" and "אבגדו" not in ws[1]["options"]


def test_a_less_common_word_one_letter_away_is_only_offered():
    pat = P.Patterns({"אבגדו": 300, "הלך": 5000}, least=3)
    ws = [plain("הלך"), word("אבגדי", {"אבגדי": 0.8, "מבגדי": 0.2}, ["אבגדי", "אבגדי", "מבגדי"]), plain("הלך")]
    P.settle(ws, pat, log=lambda *_: None)
    assert ws[1]["doubt"] and "אבגדו" in ws[1]["options"] and ws[1]["word"] == "אבגדי"


def test_a_masechta_after_a_bracket_is_decided_by_one_reading_and_the_non_name_dropped():
    # (the real case: "(סוכה" 80% / "(סוכר" 20%, no lexicon at all)
    pat = P.Patterns({}, least=3)
    ws = [plain("אבגד"), word("(סוכה", {"(סוכה": 0.8, "(סוכר": 0.2}, ["(סוכה", "(סוכה", "(סוכר"]), plain("כ.)")]
    assert P.settle(ws, pat, log=lambda *_: None) == 1
    assert ws[1]["word"] == "(סוכה" and not ws[1]["doubt"]
    one = [plain("אבגד"), word("(סוכר", {"(סוכר": 0.6, "(סוכה": 0.4}, ["(סוכר", "(סוכר", "(סוכה"]), plain("כ.)")]
    assert P.settle(one, P.Patterns({"סוכר": 50}, least=3), log=lambda *_: None) == 1 and one[1]["word"] == "(סוכה"


def test_a_name_inside_an_open_bracket_or_after_masechta_is_a_reference_but_a_plain_one_is_not():
    pat = P.Patterns({}, least=3)
    assert pat.reference("סוכה", ["(עיין", "במסכת"]) and pat.reference("שבת", ["בפרק", "מסכת"])
    assert pat.reference("תהלים", ["אבגד", "(עי'"]) and pat.reference("ב\"ק", ["(דף", "ג"])
    assert not pat.reference("סוכה", ["אבגד", "הלך"]) and not pat.reference("סוכה", ["(אבגד", "נג:)", "הלך"])
    assert not pat.reference("סוכה", None)


def test_two_names_that_fit_stay_in_doubt():
    pat = P.Patterns({}, least=3)
    ws = [plain("אבגד"), word("(שבת", {"(שבת": 0.5, "(שבועות": 0.3}, ["(שבת", "(שבועות"]), plain("כ.)")]
    assert P.settle(ws, pat, log=lambda *_: None) == 0 and ws[1]["doubt"]


def test_source_names_come_from_the_data_file():
    n = P.source_names()["names"]
    assert {"סוכה", "ביצה", "תהילים", "תהלים", "בראשית", "ב\"ק", "רמב\"ם", "ע\"ז", "מועד", "קטן"} <= n and len(n) > 250


def test_every_project_gets_patterns_by_default_and_can_switch_the_lexicon_off(tmp_path):
    from hebrew_ocr_review.project import Project
    src = tmp_path / "lib" / "Mishnah" / "Seder Zeraim" / "Hebrew"
    src.mkdir(parents=True)
    (src / "merged.json").write_text('{"text": ["אבגד אבגד אבגד הלך"]}', encoding="utf8")
    pr = Project({"_folder": str(tmp_path), "work": "work", "library_root": str(tmp_path / "lib")})
    pat = P.load_forms(pr, log=lambda *_: None)
    assert pat.forms.get("אבגד") == 3 and pat.reference("(סוכה") and (tmp_path / "work" / "word_forms.json").exists()
    off = P.load_forms(Project({"_folder": str(tmp_path), "work": "work", "word_forms": False}), log=lambda *_: None)
    assert off.forms == {} and off.reference("(שבת")


def test_a_name_the_word_before_already_is_is_not_decided():
    pat = P.Patterns({}, least=3)
    ws = [plain("(עמוס"), word("(עמוס", {"א'": 0.9, "(עמוס": 0.1}, ["א'", "(עמוס"]), plain("ד')")]
    assert P.settle(ws, pat, log=lambda *_: None) == 0 and ws[1]["doubt"]
