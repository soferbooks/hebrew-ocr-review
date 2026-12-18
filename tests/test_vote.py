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
