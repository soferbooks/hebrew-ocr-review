"""The "match" areas' letter-by-letter score (areas.letter_scores).  SYNTHETIC TEST FIXTURE - not a real text."""
import numpy as np

from hebrew_ocr_review import areas

R = np.random.default_rng(3)
ref, other = ("".join(R.choice(list("אבגדהזחטכלמנסעפצקרשת"), 3000)) for _ in range(2))


def misread(t, every):
    return "".join("ם" if i % every == 0 else c for i, c in enumerate(t))


def line(t, us=False):
    return {"own": [t[i:i + 4] for i in range(0, len(t), 4)], "big": False, "main": False, "is": us}


def test_a_badly_read_line_is_still_found_and_another_texts_line_is_not():
    a, b, c = line(misread(ref[500:530], 6)), line(misread(other[900:930], 6), True), line("אב", True)
    areas.letter_scores([a, b, c], ref, [other])
    assert a["is"] and not b["is"] and c["is"]           # (too short to tell: left as it was)


def test_a_line_both_texts_have_is_left_to_the_other_signs():
    q = "אבגדהזחטכלמנסעפצ"
    u = line(q)
    areas.letter_scores([u], ref + q, [other + q])
    assert not u["is"]
