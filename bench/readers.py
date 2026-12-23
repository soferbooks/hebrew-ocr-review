"""How well each reader, and their vote, reads lines whose right text is known.

    python bench/readers.py project.json lines.json --engines tess:heb4,kraken,paddle,... [--skill skill.json] [--n 2000]
                            [--by kind] [--leave-out 1] [--save-skill out.json]

project.json gives the engines' settings (any project file); lines.json: [{"png", "text", "kind", "book"}].
Words are compared by their letters only (vote.key).  The vote is made as merge.py makes it (rover, learn_engines,
vote_learned, the word list), without the sentence model.  Readings are kept in <lines>_read/ by engine: a reader is
run once.  --save-skill: what each reader mixes up, counted against the right text, by kind (vote.learn_engines' form)."""
import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rapidfuzz.distance import Levenshtein                       # noqa: E402
from hebrew_ocr_review import ocr, vote as V                      # noqa: E402
from hebrew_ocr_review.project import load                       # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read(pr, eng, items, folder):
    os.makedirs(folder, exist_ok=True)
    s = ocr.engine_settings(pr, eng)
    py = s.pop("python", None) or sys.executable
    lst, out = os.path.join(folder, "list.json"), os.path.join(folder, eng.replace(":", "_").replace("/", "_") + ".json")
    json.dump([[x["png"], x["png"]] for x in items], open(lst, "w", encoding="utf8"))
    r = subprocess.run([py, "-X", "utf8", os.path.join(HERE, "hebrew_ocr_review", "engines.py"), eng, lst, out, json.dumps(s)],
                       capture_output=True, stdin=subprocess.DEVNULL, text=True, encoding="utf8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf8"})
    if r.returncode:
        raise SystemExit(eng + ": " + r.stderr[-1500:])
    c = out[:-5] + ".conf.json"
    return json.load(open(out, encoding="utf8")), json.load(open(c, encoding="utf8")) if os.path.exists(c) else {}


def words_of(text, conf):
    if conf:
        return V.tokens_with([(w[0], w[1]) for w in conf])
    return V.tokens_with([(w, None) for w in (text or "").split()])


def score(ref, hyp):
    """(wrong letters, letters, wrong words, words, letter mix-ups)."""
    r, h = [V.key(w) for w in ref if V.key(w)], [V.key(w) for w in hyp if V.key(w)]
    a, b = " ".join(r), " ".join(h)
    mix = Counter(a[o.src_pos] + b[o.dest_pos] for o in Levenshtein.editops(a, b) if o.tag == "replace")
    return Levenshtein.distance(a, b), len(a), Levenshtein.distance(r, h), len(r), mix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project"), ap.add_argument("lines"), ap.add_argument("--engines", required=True)
    ap.add_argument("--skill"), ap.add_argument("--save-skill"), ap.add_argument("--n", type=int)
    ap.add_argument("--by", default="kind"), ap.add_argument("--leave-out", type=int, default=0)
    ap.add_argument("--mixes", type=int, default=8)
    a = ap.parse_args()
    pr = load(a.project)
    items = [x for x in json.load(open(a.lines, encoding="utf8")) if x.get("ratio", 1) >= .72]
    for x in items:                                              # (a picture's path may be from the lines file's folder)
        x["png"] = os.path.join(os.path.dirname(os.path.abspath(a.lines)), x["png"]).replace("\\", "/")
    if a.n and len(items) > a.n:
        items = items[::len(items) // a.n]
    engs = a.engines.split(",")
    folder = os.path.splitext(a.lines)[0] + "_read"
    rd = {e: read(pr, e, items, folder) for e in engs}
    wl = V.WordList(json.load(open(pr.path(pr["word_list"]), encoding="utf8"))) if pr.get("word_list") else None
    ref = [V.tokens(x["text"]) for x in items]
    hyp = {e: [words_of(rd[e][0].get(x["png"]), rd[e][1].get(x["png"])) for x in items] for e in engs}
    skill = json.load(open(a.skill, encoding="utf8")) if a.skill else None
    sets = {"VOTE": engs}
    if a.leave_out:
        sets.update({"vote without " + e: [q for q in engs if q != e] for e in engs})
    out = {e: [[w for w, _ in h] for h in hyp[e]] for e in engs}
    for name, es in sets.items():
        out[name] = voted(es, hyp, items, wl, skill, a.by)
    groups = defaultdict(list)
    for i, x in enumerate(items):
        groups[x.get(a.by, "")].append(i)
    print(f"{len(items)} lines; wrong letters % / wrong words %, by {a.by}")
    for name, h in out.items():
        cells, mixes = [], Counter()
        for g, ix in sorted(groups.items()):
            t = [score(ref[i], h[i]) for i in ix]
            cells.append(f"{g} {100 * sum(q[0] for q in t) / max(1, sum(q[1] for q in t)):.2f}/{100 * sum(q[2] for q in t) / max(1, sum(q[3] for q in t)):.2f}")
            for q in t:
                mixes += q[4]
        print(f"  {name:32} " + "  ".join(cells) + "   " + " ".join(f"{k[0]}>{k[1]}:{n}" for k, n in mixes.most_common(a.mixes)))
    if a.save_skill:
        res = {}
        for g, ix in groups.items():
            slots, win = [], []
            for i in ix:
                r = [w for w in ref[i] if V.key(w)]
                al = {e: V.align_to(r, hyp[e][i]) for e in engs}
                for k, w in enumerate(r):
                    slots.append({e: (al[e][k][0], al[e][k][1]) for e in engs}), win.append(w)
            res[g] = V.learn_engines(slots, win)
        json.dump(res, open(a.save_skill, "w", encoding="utf8"), ensure_ascii=False, indent=1)


def voted(es, hyp, items, wl, skill, by):
    slots, win, at = [], None, []
    for i in range(len(items)):
        v = V.rover([[w for w, _ in hyp[e][i]] for e in es], wl)
        al = {e: V.align_to(v, hyp[e][i]) for e in es}
        for k in range(len(v)):
            slots.append({e: al[e][k] for e in es}), at.append(i)
    _, win = V.source_weights(slots, least_sources=min(5, len(es)))
    model = V.learn_engines(slots, win)
    got = [[] for _ in items]
    for s, i in zip(slots, at):
        m = {**model, **V.with_skill(model, skill[items[i].get(by, "")])} if skill and skill.get(items[i].get(by, "")) else model
        pv = V.vote_learned(s, m, temper=.35)
        probs = V.combine(pv, None, wl, False) if max(p for p, _ in pv.values()) < .97 else {k: p for k, (p, _) in pv.items()}
        got[i].append(pv[max(probs, key=probs.get)][1])
    return got


main()
