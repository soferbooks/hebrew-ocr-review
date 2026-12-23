"""A known text as one more vote: placed word by word on the text, it never gives a word no reader read.

SYNTHETIC TEST FIXTURE - not a real text: the words are made-up.
"""
from hebrew_ocr_review import merge
from hebrew_ocr_review.project import Project

# SYNTHETIC TEST FIXTURE - not a real text
WORDS = "אלף בית גימל דלת הא וו זין חית טית יוד כף למד מם נון סמך עין פא צדי קוף ריש שין תו".split()


def project(tmp, ref_text):
    f = tmp / "ref.txt"
    f.write_text(ref_text, encoding="utf8")
    return Project({"_folder": str(tmp), "reference": {"file": "ref.txt"}})


def slots_of(words, misread=None):
    """Three readers read every word alike, except at misread: {place: (reading 1, reading 2)}."""
    out = []
    for i, w in enumerate(words):
        a, b = (misread or {}).get(i, (w, w))
        out.append({"e1": (a, 0.9), "e2": (b, 0.8), "e3": (w, 0.7)})
    return out


def test_placed_word_by_word(tmp_path):
    pr = project(tmp_path, " ".join(WORDS))
    at = merge.reference_at(pr, slots_of(WORDS, {5: ("ום", "ום")}), log=lambda *a: None)
    assert at[0] == "אלף" and at[-1] == "תו"
    assert at[5] == "וו"                     # the readers' majority reads another word: the known text is still there


def test_a_stretch_it_lacks(tmp_path):
    # the known text lacks the middle words: they get nothing from it, the rest is placed
    pr = project(tmp_path, " ".join(WORDS[:6] + WORDS[16:]))
    at = merge.reference_at(pr, slots_of(WORDS), log=lambda *a: None)
    assert at[2] == "גימל" and at[20] == "שין"
    assert sum(x is not None for x in at[6:16]) <= 2


def test_no_reference(tmp_path):
    assert merge.reference_at(Project({"_folder": str(tmp_path)}), slots_of(WORDS)) is None


def test_two_known_texts_both_vote(tmp_path):
    """"references": two known texts (two editions). Each is placed on its own and votes; the first one's placement
    is unaffected by the second."""
    (tmp_path / "a.txt").write_text(" ".join(WORDS), encoding="utf8")
    (tmp_path / "b.txt").write_text(" ".join(WORDS[:12] + WORDS[14:]), encoding="utf8")       # lacks two words
    pr = Project({"_folder": str(tmp_path), "reference": {"file": "a.txt"}, "references": [{"file": "b.txt", "weight": 2}]})
    cfgs = merge.reference_configs(pr)
    assert [c["file"] for c in cfgs] == ["a.txt", "b.txt"]
    sl = slots_of(WORDS)
    a = merge.reference_at(pr, sl, log=lambda *x: None, cfg=cfgs[0])
    b = merge.reference_at(pr, sl, log=lambda *x: None, cfg=cfgs[1])
    assert a[12] == WORDS[12] and b[12] is None and b[20] == WORDS[20]
    assert merge.reference_configs(Project({"_folder": str(tmp_path)})) == []
