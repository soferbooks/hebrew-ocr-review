"""Notes in smaller letters: measured, suggested, marked from the notes file, printed between <small> and </small>.

SYNTHETIC TEST FIXTURE - not a real text: the page is drawn blocks for letters and the words are made-up.
"""
import json
import os

import numpy as np
from PIL import Image

from hebrew_ocr_review import notes as N
from hebrew_ocr_review.project import load

# SYNTHETIC TEST FIXTURE - not a real text
WORDS = "אלף בית גימל דלת הא וו זין חית טית יוד כף למד מם נון סמך עין".split()


def make(tmp, small_lines=(3,)):
    """A page of 4 lines of 4 words; the lines in small_lines have letters of 2/3 the height."""
    a = np.full((600, 1000), 255, np.uint8)
    words = []
    for ln in range(4):
        h = 20 if ln in small_lines else 30
        y = 60 + ln * 100
        for i in range(4):
            x1 = 950 - i * 220
            for c in range(4):                       # four "letters" a word
                lx = x1 - 20 - c * 45
                a[y + 30 - h:y + 30, lx:lx + 30] = 0
            words.append({"word": WORDS[ln * 4 + i], "line": f"L{ln}",
                          "where": {"a": ["A_1", x1 - 200, y - 5, x1, y + 35]}})
    os.makedirs(tmp / "work" / "pages", exist_ok=True)
    Image.fromarray(a).save(tmp / "work" / "pages" / "A_1.png")
    pj = {"key": "synthetic", "work": "work", "notes": {"file": "notes.json"},
          "printings": [{"key": "a", "role": "anchor", "engines": []}], "engines": {}}
    (tmp / "p.json").write_text(json.dumps(pj), encoding="utf8")
    return load(str(tmp / "p.json")), words


def test_sizes_and_suggestions(tmp_path):
    pr, words = make(tmp_path)
    N.measure(pr, words, log=lambda *a: None)
    assert words[0]["size"] == 1.0
    assert words[13]["size"] < 0.8
    assert N.suggest(words) == [(12, 15, words[12]["size"])]


def test_notes_marked_and_printed_whole_at_their_first_part(tmp_path):
    pr, words = make(tmp_path)
    # a note in two parts: words 5-6 (line 1) and 12-13 (line 3); between them the author's words 7-11
    box = lambda k: words[k]["where"]["a"]
    mid = lambda k: [(box(k)[1] + box(k)[3]) // 2, (box(k)[2] + box(k)[4]) // 2]
    (tmp_path / "notes.json").write_text(json.dumps({"notes": [{"kind": "gloss", "parts": [
        {"from": ["A_1", *mid(5)], "to": ["A_1", *mid(6)]},
        {"from": ["A_1", *mid(12)], "to": ["A_1", *mid(13)]}]}]}), encoding="utf8")
    marked = N.mark(pr, words, log=lambda *a: None)
    assert marked == [{"n": 1, "kind": "gloss", "parts": [[5, 6], [12, 13]]}]
    assert words[5]["note"] == 1 and words[13]["note_kind"] == "gloss" and "note" not in words[7]
    out = N.text_words(words, marked)
    assert out[:5] == WORDS[:5]
    assert out[5:9] == ["<small>" + WORDS[5], WORDS[6], WORDS[12], WORDS[13] + "</small>"]
    assert out[9:] == WORDS[7:12] + WORDS[14:]


def test_a_point_between_words_takes_the_nearest(tmp_path):
    pr, words = make(tmp_path)
    (tmp_path / "notes.json").write_text(json.dumps({"notes": [{"parts": [
        {"from": ["A_1", 960, 60], "to": ["A_1", 300, 75]}]}]}), encoding="utf8")
    marked = N.mark(pr, words, log=lambda *a: None)
    assert marked[0]["parts"] == [[0, 2]] and marked[0]["kind"] == "note"
    assert N.text_words(words, marked)[:3] == ["<small>" + WORDS[0], WORDS[1], WORDS[2] + "</small>"]
