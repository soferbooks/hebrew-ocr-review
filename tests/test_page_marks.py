"""SYNTHETIC TEST FIXTURE - not a real text.  The note letters that start again on every page, and the words after them."""
from hebrew_ocr_review import page_marks as M


def w(page, word, reads=None, line=None, doubt=False):
    line = line or f"{page}_1_2_3_4"
    reads = reads if reads is not None else [word] * 3
    return {"word": word, "line": line, "doubt": doubt, "how": "sure by the readers", "options": {word: 1.0},
            "readings": {f"a r{i}": [t, 0.9, 0.9] for i, t in enumerate(reads)},
            "where": {"a": [page, 1, 2, 3, 4], "a line": line}}


def page(p, *marks, op="שם"):
    return [x for m in marks for x in (w(p, m) if isinstance(m, str) else m, w(p, op), w(p, "מלה"))]


def book(*more):
    return [x for n in range(1, 9) for x in page(f"V_{n}", "(א)", "(ב)", "(ג)")] + list(more)


def words(ws, p):
    return [x["word"] for x in ws if x["line"].startswith(p + "_")]


def test_a_misread_letter_is_put_right_by_its_neighbours():
    ws = book(*page("V_20", "(א)", w("V_20", "(ה)", ["(ה)", "(ב)", ""]), "(ג)"))
    M.settle(ws, lambda *a: None)
    assert words(ws, "V_20")[3] == "(ב)" and not ws[-6]["doubt"]


def test_a_real_word_is_kept_beside_the_letter_run_into_it():
    ws = book(*page("V_20", "(א)"), w("V_20", "שם", ["(ב) שם", "(ב)", "שם"]), *page("V_20", "(ג)"))
    M.settle(ws, lambda *a: None)
    assert words(ws, "V_20")[3] == "(ב) שם"


def test_a_letter_only_another_printing_has_is_not_put_in():
    r = w("V_20", "הוא:", ["הוא:"])
    r["readings"]["b r"] = ["(ב)", 0.9, 0.9]
    ws = book(*page("V_20", "(א)"), r, *page("V_20", "(ג)"))
    done = M.settle(ws, lambda *a: None)
    assert words(ws, "V_20")[3] == "הוא:" and ("V_20", "ב") in done["missing"]


def test_a_letter_the_pages_readers_agree_on_is_asked_about_not_changed():
    ws = book(*page("V_20", "(א)", "(ב)", w("V_20", "(ב)", ["(ב)", "(ב)", "(ג)"]), "(ד)"))
    M.settle(ws, lambda *a: None)
    assert words(ws, "V_20")[6] == "(ב)"


def test_a_chapter_in_brackets_is_no_note_letter():
    ws = book(*page("V_20", "(א)"), w("V_20", "(דברים"), w("V_20", "ח)"), *page("V_20", "(ב)"))
    M.settle(ws, lambda *a: None)
    assert "ח)" in words(ws, "V_20")


def test_a_page_read_in_a_wrong_order_is_reported_and_left_alone():
    ws = book(*page("V_20", "(א)", "(ד)", "(ה)", "(ב)", "(ג)"))
    before = words(ws, "V_20")
    done = M.settle(ws, lambda *a: None)
    assert words(ws, "V_20") == before and done["order"] == ["V_20"]


def test_a_book_numbered_all_through_is_left_alone():
    ws = [x for n in range(1, 9) for x in page(f"V_{n}", f"({M._of(2 * n + 9)})", f"({M._of(2 * n + 10)})")]
    ws[6]["word"] = "(ב)"
    before = [x["word"] for x in ws]
    M.settle(ws, lambda *a: None)
    assert [x["word"] for x in ws] == before


def test_the_word_after_a_letter():
    ws = [x for n in range(1, 16) for x in page(f"V_{n}", "(א)", "(ב)", op="גמ'")]
    ws[1]["word"] = "גט'"
    assert M.opening_words(ws, lambda *a: None) == [(1, "גט'", "גמ'")]


def test_a_letter_is_written_with_the_books_own_bracket():
    """A book that prints its letters "א]": the letter put right is "ב]", not "(ב)"."""
    ws = [x for n in range(1, 9) for x in page(f"V_{n}", *(w(f"V_{n}", f"({c})", [f"{c}]"] * 3) for c in "אבג"))]
    ws += page("V_20", w("V_20", "(א)", ["א]"] * 3), w("V_20", "ה]", ["ה]", "ב]", ""]), w("V_20", "(ג)", ["ג]"] * 3))
    M.settle(ws, lambda *a: None)
    assert words(ws, "V_20")[3] == "ב]"
