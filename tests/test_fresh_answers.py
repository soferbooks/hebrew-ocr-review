"""SYNTHETIC TEST FIXTURE - not a real text: answers kept in the browser from an earlier page never come back."""
from hebrew_ocr_review.review import fresh_answers


def a(i, ans, when, build=None):
    d = {"id": i, "answer": ans, "when": when}
    if build is not None:
        d["build"] = build
    return d


def test_only_new_answers_of_this_build_are_taken():
    old = [a("w1", "אבג דהו", "2026-01-01T05:00"), a("w2", "אבג", "2026-01-01T05:00")]
    new = [a("w1", "דהו", "2026-01-01T09:00"),                # (an old page's answer, no build, taken once before
           a("w2", "אבג", "2026-01-01T05:00"),                # and since overruled; one the same as taken: left out)
           a("w3", "זחט", "2026-01-02T01:00", "b-old"),       # (an earlier build's: left out)
           a("w4", "יכל", "2026-01-02T01:00", "b-now"),
           a("w4", "יכם", "2026-01-02T02:00", "b-now"),       # (the newest of a word wins)
           a("w5", "מנס", "2026-01-01T01:00")]                # (no answer kept before: taken)
    seen = {"w1|2026-01-01T09:00"}
    got = {x["id"]: x["answer"] for x in fresh_answers(new, old, "b-now", log=lambda *_: None, seen=seen)}
    assert got == {"w4": "יכם", "w5": "מנס"}


def test_an_answer_older_than_the_one_kept_is_left_out():
    old = [a("w1", "אבג", "2026-01-03T00:00")]
    got = fresh_answers([a("w1", "דהו", "2026-01-01T00:00")], old, "", log=lambda *_: None)
    assert got == []
