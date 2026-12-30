"""Choosing the readers that suit a print.  The lines are SYNTHETIC TEST FIXTURES - not a real text."""
import json

import pytest

from hebrew_ocr_review import choose
from hebrew_ocr_review.project import load

TRUE = {f"l{i}": t for i, t in enumerate(["אבגד הוזח טיכל", "מנסע פצקר שתאב", "גדהו זחטי כלמנ", "סעפצ קרשת אבגד"] * 3)}


def spoil(t, every, by="ש"):
    return "".join(by if c != " " and k % every == every - 1 else c for k, c in enumerate(t))


def reading(every, sure=.9, by="ש"):
    return {i: [spoil(t, every, by), [[w, sure] for w in t.split()]] for i, t in TRUE.items()}


def test_the_best_reader_comes_first_and_the_worst_last():
    got = [n for n, *_ in choose.rank({"bad": reading(2, by="ת"), "good": reading(99), "fair": reading(7), "poor": reading(4, by="ם")})]
    assert got[0] == "good" and got[-1] == "bad"


def test_a_reader_that_is_sure_and_wrong_is_not_chosen():
    got = choose.rank({"boaster": reading(2, sure=1.0, by="ת"), "a": reading(99, .8), "b": reading(9, .8), "c": reading(8, .8, "ם")})
    assert got[-1][0] == "boaster"


def test_nothing_read_is_nothing_chosen():
    assert choose.rank({n: {"l": ["", []]} for n in "abc"}) == []


def test_the_command_adds_the_best_to_the_project(tmp_path):
    (tmp_path / "work").mkdir(); (tmp_path / "models").mkdir(); (tmp_path / "x.png").write_bytes(b"x"); (tmp_path / "pics").mkdir()
    for n in ("good", "fair", "poor", "bad"):
        (tmp_path / "models" / f"{n}.safetensors").write_bytes(b"x")
    f = tmp_path / "project.json"
    f.write_text(json.dumps({"key": "t", "title": "t", "name": "t", "work": "work", "engines": {"kraken": {"model": "m"}},
                             "printings": [{"key": "p", "images": "pics", "id_prefix": "P_", "role": "anchor", "engines": ["kraken"]}]}))
    json.dump([{"id": i, "printing": "p", "png": str(tmp_path / "x.png"), "big": False, "box": [0, 0, 100, 10]} for i in TRUE],
              open(tmp_path / "work" / "lines.json", "w"))
    R = {"good": reading(99), "fair": {**reading(99), "l0": ["סגד הוזח טיכל", [["סגד", .9]]]}, "poor": reading(4, by="ם"), "bad": reading(2, by="ת")}
    best = choose.run(load(str(f)), str(tmp_path / "models"), 40, True, lambda *a: None, lambda pr, e, todo, log: {i: R[e.split(":")[1]][i] for i, _ in todo})
    d = json.loads(f.read_text(encoding="utf8"))
    assert best["p"] == ["good", "fair"] and d["printings"][0]["engines"] == ["kraken", "kraken:good", "kraken:fair"]
    assert set(d["engines"]["kraken"]["models"]) == {"good", "fair"}


def test_two_readers_cannot_judge_each_other(tmp_path):
    with pytest.raises(SystemExit):
        choose.run({"printings": [], "engines": {}}, str(tmp_path), log=lambda *a: None)
