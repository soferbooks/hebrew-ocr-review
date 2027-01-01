"""SYNTHETIC TEST FIXTURE - not a real text."""
from hebrew_ocr_review import recheck as R


def text(*rows):
    return [{"word": w.rstrip("?"), "line": line, "doubt": w.endswith("?")} for line, t in rows for w in t.split()]


def test_a_catchword_is_found_and_a_true_end_is_not():
    w = text(("p1_0_0_900_40", "אחת שתים שלש"), ("p1_0_60_90_90", "ארבע"), ("p2_0_0_900_40", "ארבע חמש שש"),
             ("p2_0_60_90_90", "שבע:"), ("p3_0_0_900_40", "שבע שמונה"))
    assert R.catchwords(w) == ["p1_0_60_90_90"]
    w[3]["word"] = "ארבט"                                       # (a letter read otherwise)
    assert R.catchwords(w) == ["p1_0_60_90_90"]


def test_running_heads_are_the_same_words_on_many_pages():
    w = text(*[r for n in range(6) for r in ((f"p{n}_0_0_300_40", f"שם הספר {'אבגדהו'[n]}"), (f"p{n}_0_60_900_90", "מלים של הספר עצמו"))])
    assert len(R.running_heads(w)) == 6 and len(R.running_heads(w[:12])) == 0


def test_a_note_letter_between_two_right_ones_is_mended_and_a_jump_is_told():
    w = text(("p1_0_0_900_40", "א] אחת ב] שתים נ] שלש ד] ארבע ה] חמש ח] שמונה"))
    mends, gaps = R.note_letters(w)
    assert mends == [(4, "ג")] and [g[1:] for g in gaps] == [("ה", "ח")]
    assert R._number("(שם)") is None and R._number("(יב):") == 12
    assert R._say(15) == "טו" and R._say(116) == "קטז"


def test_tall_and_wide_rows():
    w = text(*[(f"p1_0_{n * 50}_900_{n * 50 + 40}", "מלים של שורה אחת כאן") for n in range(8)], ("p1_0_400_900_490", "מלים של שורה אחת כאן"))
    assert R.tall_rows(w) == ["p1_0_400_900_490"]
    w = text(*[(f"p1_0_{n * 50}_900_{n * 50 + 40}", "מלים של שורה אחת כאן") for n in range(8)], ("p1_0_400_1900_440", "מלים של שורה אחת כאן"))
    assert R.wide_rows(w) == ["p1_0_400_1900_440"]


def test_the_second_reading_tells_what_was_lost_and_what_is_filler():
    w = text(("p1_0_0_900_40", "אמר רבי יוחנן"), ("p1_0_50_900_90", "שש? שששש? שש?"), ("p1_0_100_900_140", "מממומין? בידיו"))
    again = {"p1_0_0_900_40": "אמר רבי יוחנן משום רבי שמעון", "p1_0_50_900_90": "", "p1_0_100_900_140": "מומין בידיו"}
    ours, lost = R.second_reading(w, again)
    assert lost == [("p1_0_0_900_40", "משום רבי שמעון")]
    assert R.filler(w, again) == [3, 4, 5]
    w[1]["word"] = ""                                           # (a place emptied on purpose is no word)
    assert len(R.rows(w)["p1_0_0_900_40"]) == 2
