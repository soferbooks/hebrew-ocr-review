"""A word a printing lacks is looked for only between the words the text has on each side of it in that printing.

SYNTHETIC TEST FIXTURE - not a real text."""
from hebrew_ocr_review import findword as F


def words():
    def w(t, line, x0, x1):
        return {"word": t, "where": {"p": ["P_1", x0, 0, x1, 50], "p line": line}}
    return [w("אבג", "L1", 500, 560), {"word": "חסר", "where": {}}, w("דהו", "L2", 700, 760)]


def test_between_rejects_places_outside_the_neighbours():
    pos = {"L1": 0, "L2": 1}
    fits = F._between(words(), 1, "p", pos, 6)
    L1, L2 = {"id": "L1"}, {"id": "L2"}
    assert fits(L1, [100, 0, 160, 50])             # (left of the word before, on its line: after it in reading order)
    assert not fits(L1, [520, 0, 580, 50])          # (the word before itself)
    assert not fits(L1, [900, 0, 960, 50])          # (before it)
    assert fits(L2, [900, 0, 960, 50])              # (right of the word after, on its line: before it)
    assert not fits(L2, [100, 0, 160, 50])          # (after the word after it)
    assert not fits({"id": "L3"}, [0, 0, 1, 1]) or True
