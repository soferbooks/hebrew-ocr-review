"""Choosing a text from several OCR readings (vote.py).

SYNTHETIC TEST FIXTURE - not a real text: the words below are made-up readings, not a sefer.
"""
from hebrew_ocr_review import vote as V

WORDS = V.WordList({"אמר": 100, "רבי": 100, "יהודה": 100, "לחלוק": 50, "הוא": 100, "בא": 100, "בש": 40}, 30)


def test_tokens_plain_quotes_marks_and_punctuation():
    assert V.tokens("ב״ש אומרים א) לחלוק .") == ['ב"ש', "אומרים", "לחלוק."]
    assert V.tokens("הוּא בָּא :") == ["הוא", "בא:"]


def test_rover_majority_and_real_word_bonus():
    reads = [["אמר", "רבי", "יהודה."], ["אמר", "רבי", "יהודח."], ["אמד", "רבי", "יהודה."]]
    assert V.rover(reads, WORDS) == ["אמר", "רבי", "יהודה."]
    # two engines only, one each: the real word wins
    assert V.rover([["לחלוק"], ["לחלזק"]], WORDS) == ["לחלוק"]
    assert V.rover([["לחלזק"], ["לחלוק"]], WORDS) == ["לחלוק"]


def test_rover_insertion_needs_a_majority():
    assert V.rover([["הוא", "בא"], ["הוא", "בא"], ["הוא", "x", "בא"]], WORDS) == ["הוא", "בא"]


def test_three_way_majority_doubt_and_form():
    w, doubt, why = V.three_way({"ocr": "ב״ש".replace("״", '"'), "layer": "בש", "older": 'ב"ש'}, WORDS)
    assert (w, doubt, why) == ('ב"ש', False, "majority")
    w, doubt, _ = V.three_way({"ocr": "בא", "layer": "כא", "older": "בח"}, WORDS, {"layer": 0.9})
    assert w == "בא" and doubt                      # (no majority: the real word, but listed)
    w, doubt, _ = V.three_way({"ocr": "רבי", "layer": "", "older": ""}, WORDS)
    assert w == "" and not doubt                    # (two say there is no word there)
    w, doubt, _ = V.three_way({"ocr": "רבי", "layer": None, "older": None}, WORDS)
    assert w == "רבי" and not doubt                 # (one witness, a real word)


def test_reliability_from_agreement():
    r = V.reliability({("a", "b"): 0.81, ("a", "c"): 0.72, ("b", "c"): 0.72})
    assert round(r["a"], 2) == 0.9 and round(r["b"], 2) == 0.9 and round(r["c"], 2) == 0.8


def test_comments_number_mark_and_dibbur():
    cs = V.split_comments(["ו", "אמר", "רבי.", "הוא", "בא:", "ז", "בש.", "לחלוק:"])
    assert len(cs) == 2
    pk, n, c = V.number_mark(cs[0])
    assert pk is None and n == 6 and c[0] == "אמר"
    assert V.number_mark(['פ"ג', "א", "כל", "המטמאין."])[:2] == (3, 1)
    assert V.has_dibbur(c) and not V.has_dibbur(["הוא", "בא:"])
    assert V.with_dibbur(c) == "<b>אמר רבי.</b> הוא בא:"
    assert V.with_dibbur(["הוא", "בא:"]) == "הוא בא:"


# ---- a confidence for every word (2026-12-18)

def _slots():
    # 40 places where 5 sources agree, the 5th mixing up ב/כ now and then; then one doubtful place
    slots, n = [], 0
    for i in range(40):
        s = {f"e{j}": ("אמר", 0.9) for j in range(4)}
        s["bad"] = ("אמד", 0.4) if i % 2 else ("אמר", 0.9)
        slots.append(s)
    for i in range(10):
        slots.append({**{f"e{j}": ("כא", 0.9) for j in range(4)}, "bad": ("בא", 0.5)})
    return slots


def test_tokens_with_keeps_each_words_extra():
    assert V.tokens_with([("הוּא", 0.9), (":", 0.5), ("בא", 0.7)]) == [("הוא:", 0.9), ("בא", 0.7)]


def test_align_to_gives_blank_where_missing():
    assert V.align_to(["אמר", "רבי", "יהודה"], [("אמר", 1), ("יהודה", 2)]) == [("אמר", 1), ("", None), ("יהודה", 2)]


def test_source_weights_learn_who_is_reliable():
    w, winners = V.source_weights(_slots())
    assert w["e0"] > w["bad"] > 0
    assert winners[0] == "אמר"


def test_lookalikes_learned_from_agreed_places():
    slots = _slots()
    w, winners = V.source_weights(slots)
    looks = V.learn_lookalikes(slots, winners, least=5)
    assert frozenset("רד") in looks and frozenset("כב") in looks
    assert V.is_lookalike("כא", "בא", looks) and not V.is_lookalike("כא", "שא", looks)


def test_vote_then_sentence():
    w, _ = V.source_weights(_slots())
    pv = V.vote_probs({"e0": ("בא", 0.6), "e1": ("כא", 0.6), "bad": ("בא", 0.3)}, w)
    assert 0.2 < pv["כא"][0] < 0.8                       # a real doubt for the vote alone
    out = V.combine(pv, {"בא": -0.1, "כא": -9.0}, WORDS, lookalike=True)
    assert out["בא"] > 0.95                                # the sentence settles it
    out = V.combine(pv, None, WORDS, lookalike=False)
    assert out["בא"] > out["כא"]                           # with no sentence, the real word leans


def test_a_lone_reading_gains_less_from_the_sentence():
    pv = {"אא": (0.4, "אא"), "בב": (0.35, "בב"), "גג": (0.25, "גג")}
    sup = {"אא": 2, "בב": 2, "גג": 1}
    out = V.combine(pv, {"אא": -21.0, "בב": -27.0, "גג": -22.0}, None, False, sup)
    assert max(out, key=out.get) == "אא"


def test_learned_weak_points_weigh_less():
    # SYNTHETIC: "k" often reads ס where the page has ם, and is sure of it; "p" gives no number and is usually right
    slots, winners = [], []
    for i in range(200):
        slots.append({"k": ("אס" if i % 3 == 0 else "אם", 0.97), "p": ("אם", None), "t": ("אם", 0.9)})
        winners.append("אם")
    m = V.learn_engines(slots, winners)
    assert m["k"]["sub"]["םס"] > 50
    assert V.honest(m["k"], 0.97) < 0.75 < V.honest(m["p"], None)
    pv = V.vote_learned({"k": ("אס", 0.97), "p": ("אם", None)}, m)
    assert pv["אם"][0] > pv["אס"][0]
    assert "reads ס for ם" in V.strengths(m)["k"]["mixes_up"][0]


def test_a_bracket_turned_the_wrong_way():
    assert V.tokens(")שבת קמ:( [ר") == ["(שבת", "קמ:)", "[ר"]


def test_keep_marks_option():
    from hebrew_ocr_review import vote as V
    assert V.tokens("(א) גמ' שבא") == ["גמ'", "שבא"]
    V.KEEP_MARKS = True
    try:
        assert V.tokens("(א) גמ' שבא") == ["(א)", "גמ'", "שבא"]
        assert V.tokens("ביום: ג) ד\"ה") == ["ביום:", "(ג)", 'ד"ה']
    finally:
        V.KEEP_MARKS = False


def test_a_printing_against_the_chosen_word_puts_it_in_doubt():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.merge import printing_against
    slot = {"a heb": ("ואינה", 0.9), "a kraken": ("ואינה", 0.9), "b heb": ("א", 0.9), "b kraken": ("א", 0.9)}
    assert printing_against(slot, "א", "א", set())               # (a letter where a's readers agree on a word)
    one = {"a heb": ("זבים", 0.9), "a kraken": ("וזביס", 0.9), "b heb": ("זכים", 0.9), "b kraken": ("זכים", 0.9)}
    assert printing_against(one, "זכים", "זכים", {frozenset("בכ")}, alone=True)   # (a look-alike letter in a's)
    assert not printing_against(one, "זכים", "זכים", {frozenset("בכ")})           # (the base read it too)
    two = {"a heb": ("הלכה", 0.9), "a kraken": ("הלכה", 0.9), "b heb": ("הלכות", 0.9)}
    assert not printing_against(two, "הלכות", "הלכות", set())


def test_letter_spaced_word_read_again_as_letters_is_dropped():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.merge import drop_spaced_letters
    mk = lambda w, f: {"word": w, "from": f, "k": 0}
    ws = [mk("אמרה", "both printings"), mk("מ", "only in B"), mk("ר", "only in B"), mk("ה", "only in B"),
          mk("תורה", "both printings")]
    assert [w["word"] for w in drop_spaced_letters(ws, log=lambda *_: None)] == ["אמרה", "תורה"]
    keep = [mk("דבר", "both printings"), mk("מ", "only in B"), mk("ק", "only in B"), mk("טומאה", "both printings")]
    assert len(drop_spaced_letters(keep, log=lambda *_: None)) == 4


def test_a_vote_against_a_printings_confident_reading_is_put_in_doubt():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.merge import disagreement_doubts

    def w(word, a, b, frm="both printings"):
        rd = {f"A r{i}": [a, 0.9, 0.9] for i in range(4)}
        rd.update({f"B r{i}": [b, 0.9, 0.9] for i in range(4)})
        return {"word": word, "doubt": False, "how": "settled by the sentence", "readings": rd, "from": frm,
                "where": {}}
    ws = [w("אברה", "אברהם", "אברה"), w("ביום", "ביום", "ביום")]
    assert disagreement_doubts(ws, None, log=lambda *_: None) == 1 and ws[0]["doubt"]   # (letters lost)
    ws = [w("בבית", "כבית", "בבית") for _ in range(4)]
    assert disagreement_doubts(ws, None, log=lambda *_: None) == 0     # (A's frequent mix-up, not a real word given)


def test_footnote_marks_run_in_order():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.footnotes import page_marks
    t = "א) שם דף כ' ע\"ב. ב' עוד שם. ג( כאן ועי' שם. דו לשון זה. ה) סוף".split()
    assert [m for _, m in page_marks(t)] == ["א", "ב", "ג", "ד", "ה"]
    assert page_marks("א) עיין דף כ' שם".split()) == [(0, "א")]       # (a number in a reference is no mark)


def test_footnote_marks_go_on_from_those_found_and_fill_a_gap():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.footnotes import page_marks
    assert page_marks("שם כצ\"ל. ב צ\"ל כיון".split(), {"א"}) == [(2, "ב")]   # (after א, found by another reader)
    assert [m for _, m in page_marks("ב( נראה שם. ג( הוא. אן חסר כאן".split())] == ["ב", "ג", "א"]


def test_letter_spaced_word_is_joined():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.merge import join_spaced
    got = [t for t, _ in join_spaced([(t, (0.9, None)) for t in "אמר ש ע ר. דף ג' ע\"ב".split()])]
    assert got == ["אמר", "שער.", "דף", "ג'", "ע\"ב"]


def test_an_answer_in_latin_letters_is_a_comment_never_a_word(tmp_path):
    """SYNTHETIC TEST FIXTURE - not a real text."""
    import json
    from hebrew_ocr_review.merge import apply_settled
    from hebrew_ocr_review.project import Project
    pr = Project({"_folder": str(tmp_path), "work": "work", "printings": [{"key": "a", "role": "anchor"}]})
    (tmp_path / "review_decisions.json").write_text(json.dumps({"answers": [
        {"id": "L|0|אבג", "line": "L", "k": 0, "vote_choice": "אבג", "answer": "Remove"},
        {"id": "L|1|דהו", "line": "L", "k": 1, "vote_choice": "דהו", "answer": None, "comment": "a line is missing"},
        {"id": "L|2|זח", "line": "L", "k": 2, "vote_choice": "זח", "answer": "כל בשר"}]}), encoding="utf8")
    ws = [{"line": "L", "k": k, "vote_choice": v, "word": v, "where": {}} for k, v in enumerate(["אבג", "דהו", "זח"])]
    assert apply_settled(pr, ws, log=lambda *_: None) == 1
    assert [w["word"] for w in ws] == ["אבג", "דהו", "כל בשר"]        # (several words typed: kept so)


def test_a_number_glued_to_the_next_word_is_two_words():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.merge import unglue
    got = [t for t, _ in unglue([(t, None) for t in ["(ישעיה", "יה)וקץ", "ב(ו)", "(כל"]])]
    assert got == ["(ישעיה", "יה)", "וקץ", "ב(ו)", "(כל"]
    got = [t for t, _ in unglue([(t, None) for t in ["[אבגד]הוז", "(אב)גדה"]])]          # (a bracketed word glued too)
    assert got == ["[אבגד]", "הוז", "(אב)", "גדה"]


def test_a_running_head_line_is_not_text():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    from hebrew_ocr_review.merge import is_running_head
    heads = {"תוספותשאנץ"}
    assert is_running_head(["תוספות", "שאנץ", "(המשך)"], heads)
    assert is_running_head(["תוספות", "שאנין"], heads)           # (a letter misread)
    assert not is_running_head(["תוספות", "שאנץ", "כתבו", "כאן"], heads)
    assert not is_running_head(["כשאר", "גפן"], heads)


def test_a_chapter_number_closing_a_bracket_is_a_word_not_a_mark():
    """SYNTHETIC TEST FIXTURE - not a real text."""
    assert V.tokens("(ישעיה יח) וקץ") == ["(ישעיה", "יח)", "וקץ"]
    assert V.tokens("וישעיה יח) וקץ") == ["וישעיה", "יח)", "וקץ"]       # (the bracket read as a letter)
    assert V.tokens("אמר א) לחלוק") == ["אמר", "לחלוק"]                 # (a footnote's mark: left out)


def test_a_reader_that_skips_small_marks_does_not_vote_them_out():
    slots = [{"a": ("(שם)", None), "b": ("(שם)", None), "skips": ("", None)}] * 20
    slots += [{"a": ("דבר", None), "b": ("דבר", None), "skips": ("דבר", None)}] * 200
    model = V.learn_engines(slots, ["(שם)"] * 20 + ["דבר"] * 200)
    pv = V.vote_learned({"a": ("(שם)", None), "b": ("", None), "skips": ("", None)}, model)
    without = {k: {**m, "marks": [0, 0]} for k, m in model.items()}
    pw = V.vote_learned({"a": ("(שם)", None), "b": ("", None), "skips": ("", None)}, without)
    assert pv[V.key("(שם)")][0] > pw[V.key("(שם)")][0]
    both = V.vote_learned({"a": ("(שם)", None), "b": ("(שם)", None), "skips": ("", None)}, model)
    assert both[V.key("(שם)")][0] > 0.95


def test_a_bracketed_mark_one_reader_saw_stays_in_the_line():
    assert V.rover([["(שם)", "אבג", "דהו"], ["אבג", "דהו"], ["אבג", "דהו"]]) == ["(שם)", "אבג", "דהו"]
    assert V.rover([["אבג", "(שם)", "דהו"], ["אבג", "דהו"], ["אבג", "דהו"]]) == ["אבג", "(שם)", "דהו"]
    assert V.rover([["שם", "אבג", "דהו"], ["אבג", "דהו"], ["אבג", "דהו"]]) == ["אבג", "דהו"]


def test_three_readers_learn_who_is_reliable():
    good = [{"a": ("אבג", None), "b": ("אבג", None), "c": ("אבג", None)}] * 40
    bad = [{"a": ("אבג", None), "b": ("אבג", None), "c": ("אבד", None)}] * 60
    w, winners = V.source_weights(good + bad)
    assert w["a"] > w["c"] and winners.count("אבג") == 100


def test_a_common_word_is_proposed_for_a_look_alike_non_word_only():
    from types import SimpleNamespace
    from hebrew_ocr_review import vote as V
    words = SimpleNamespace(counts={"מחשבו": 900, "חולה": 5000, "תולה": 4000})
    assert V.propose("מתשבו,", words, V.LOOK_ALIKE) == ["מחשבו,"]
    assert V.propose("תולה", words, V.LOOK_ALIKE) == []          # both are real words: nothing is proposed
    assert V.propose('מתשב"ו', words, V.LOOK_ALIKE) == []        # an abbreviation is left alone


def test_rover_keeps_a_word_most_readers_saw_each_otherwise():
    reads = [["אמר", "דהו"], ["אמר", "נמחק", "דהו"], ["אמר", "נמחת", "דהו"]]
    assert V.rover(reads)[1] in ("נמחק", "נמחת") and len(V.rover(reads)) == 3
    # one poor reader of four, that ran two words together, does not vote out what two good ones read
    four = [["את", "דהו"], ["את", "חבירו", "דהו"], ["את", "חבירו", "דהו"], ["אתדהו"]]
    assert "חבירו" in V.rover(four, weights=[1, 1, 1, .2])


def test_catchwords_are_found_by_their_place():
    from hebrew_ocr_review import merge
    row = lambda i, x0, x1: {"id": f"l{i}", "page": "p", "region": 0, "box": [x0, 100 + i * 50, x1, 140 + i * 50]}
    page = {"p": {"regions": [{"box": [100, 100, 1100, 400]}]}}
    text = [row(0, 100, 1100), row(1, 100, 1100), row(2, 100, 1100)]
    assert merge.catchwords(text + [row(3, 150, 260)], page) == {"l3"}
    assert merge.catchwords(text + [row(3, 900, 1100)], page) == set()        # the end of a paragraph
    assert merge.catchwords(text + [row(3, 500, 700)], page) == set()         # a line in the middle


def test_words_printed_close_together_are_cut_alike():
    """Notes printed with no space between them, and two words one reader joins: none of the words is lost in the vote
    (SYNTHETIC TEST FIXTURE - not a real text)."""
    from hebrew_ocr_review import merge as M
    was, V.KEEP_MARKS = V.KEEP_MARKS, True
    try:
        def vote(*lines, words=None):
            ews = [M.unglue([(t, None) for t in V.tokens(x)]) for x in lines]
            return V.rover([[t for t, _ in e] for e in M.cut_alike(ews, words)], words)
        assert vote('כצ"ל:(ו)בא"ד', 'כצ"ל:(ו)בא"ד', 'כצ"ל: ו בא"ד', '()בא"ד', 'כצ"ל )ו(בא"ד')[-1] == 'בא"ד'
        assert vote('כצ"ל:(ו)בא"ד', 'כצ"ל:(ו)בא"ד', 'כצ"ל: ו בא"ד', '()בא"ד', 'כצ"ל )ו(בא"ד')[0].startswith('כצ"ל')
        assert vote("אמר שמעון סבר", "אמרשמעון סבר", "אמר שמעון סבר") == ["אמר", "שמעון", "סבר"]
        assert vote("גדולה מאד", "גדולה מאד", "גדו לה מאד") == ["גדולה", "מאד"]        # one poor reader cuts nobody's word
        assert vote('(ג)ד"ה לא', '(ג)ד"ה לא', 'ד"ה לא') == ["(ג)", 'ד"ה', "לא"]
    finally:
        V.KEEP_MARKS = was
