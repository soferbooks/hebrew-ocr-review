"""Which readers suit this print?  Every reader you have reads the same few lines; those that read them best come first.

  python -m hebrew_ocr_review readers project.json FOLDER [--lines 40] [--put]

FOLDER holds Kraken models (.safetensors, .mlmodel).  Run "ocr" first: the lines are taken from the project's own, spread over the
whole book.  Nobody has to know what the lines say: a reader is judged by how near its reading is to what the readers together make
of the line, and by how sure it is of its own letters.  --put adds the best ones (marked *, three at most) to the project file (their readings then vote).
A reader can be sure and wrong, and readers taught alike agree in their mistakes: look at the sample shown before trusting it."""
import json
import os
import re
import statistics

from rapidfuzz.distance import Levenshtein

KEEP, NEAR = 3, .05                                  # (at most so many readers are advised, none much worse than the first)


def plain(t):
    return re.sub(r"\s+", " ", re.sub(r"[^א-ת ]", "", t or "")).strip()


def far(a, b):
    """how much of the line differs, 0 the same - 1 nothing alike"""
    return Levenshtein.distance(a, b) / max(len(a), len(b), 1)


def rank(read):
    """{reader: {line: [text, [[word, sureness], ...]]}} -> [(reader, score, distance from the others, sureness)], the best first.
    A line's middle reading is the one nearest to all the others, the better readers counting for more; found twice over."""
    names = sorted(read)
    lines = [i for i in read[names[0]] if all(i in read[n] for n in names)]
    text = {n: {i: plain(read[n][i][0]) for i in lines} for n in names}
    lines = [i for i in lines if sum(bool(text[n][i]) for n in names) * 2 > len(names)]
    if not lines:
        return []
    gap = {i: {a: {b: far(text[a][i], text[b][i]) for b in names} for a in names} for i in lines}
    weight = dict.fromkeys(names, 1.0)
    for _ in range(4):
        off = {n: [] for n in names}
        for i in lines:
            mid = min(names, key=lambda a: sum(weight[b] * gap[i][a][b] for b in names if b != a))
            for n in names:                          # (the middle reading itself: how far it is from the next nearest to it)
                off[n].append(gap[i][n][mid] if n != mid else 0.0)
        dist = {n: statistics.fmean(off[n]) for n in names}
        weight = {n: 1 / (dist[n] + .02) for n in names}
    sure = {n: statistics.fmean([c for i in lines for _, c, *_ in (read[n][i][1] or [["", 0]])] or [0]) for n in names}
    return sorted(((n, dist[n] + .25 * (1 - sure[n]), dist[n], sure[n]) for n in names), key=lambda x: x[1])


def sample(lines, n):
    """n ordinary lines, spread evenly over the book (no headings, no scraps)"""
    ls = [l for l in lines if not l.get("big") and l.get("png") and os.path.exists(l["png"])]
    if not ls:
        return []
    mid = statistics.median(l["box"][2] - l["box"][0] for l in ls)
    ls = [l for l in ls if l["box"][2] - l["box"][0] >= .6 * mid] or ls
    n = min(n, len(ls))
    return [ls[int((k + .5) * len(ls) / n)] for k in range(n)]


def run(pr, folder, count=40, put=False, log=print, reader=None):
    from . import ocr
    reader = reader or ocr.read_lines
    models = {os.path.splitext(f)[0]: os.path.abspath(os.path.join(folder, f)).replace("\\", "/")
              for f in sorted(os.listdir(folder)) if f.endswith((".safetensors", ".mlmodel"))}
    if len(models) < 3:
        raise SystemExit("three readers or more are needed, to judge them by each other")
    f = os.path.join(pr.work, "lines.json")
    if not os.path.exists(f):
        raise SystemExit('run "ocr" first: the lines to try the readers on are the project\'s own')
    lines, best = json.load(open(f, encoding="utf8")), {}
    os.makedirs(os.path.join(pr.work, "ocr"), exist_ok=True)
    kr = pr["engines"].setdefault("kraken", {})
    had = dict(kr.get("models") or {})
    for p in pr["printings"]:
        todo = sample([l for l in lines if l["printing"] == p["key"]], count)
        if not todo:
            continue
        log(f"{p['key']}: {len(todo)} lines, {len(models)} readers")
        kr["models"] = {**had, **models}
        read = {}
        for n in models:
            got = reader(pr, "kraken:" + n, [(l["id"], l["png"]) for l in todo], log)
            if got:
                read[n] = got
        kr["models"] = had
        order = rank(read) if len(read) >= 3 else []
        if not order:
            log("  too little was read to judge by")
            continue
        good = [n for n, x, *_ in order[:KEEP] if x <= order[0][1] + NEAR]
        for n, _, d, s in order:
            log(f"  {'*' if n in good else ' '} {n}: {100 * d:.1f}% away from the readers together, {100 * s:.0f}% sure")
        for l in todo[:3]:
            log("    " + l["id"] + ": " + " | ".join(read[n][l["id"]][0] for n, *_ in order[:2]))
        best[p["key"]] = good
    if put and best:
        d = json.load(open(pr["_file"], encoding="utf8"))
        ms = d.setdefault("engines", {}).setdefault("kraken", {}).setdefault("models", {})
        for p in d["printings"]:
            for n in best.get(p["key"], []):
                ms[n] = models[n]
                if "kraken:" + n not in p.setdefault("engines", []):
                    p["engines"].append("kraken:" + n)
        json.dump(d, open(pr["_file"], "w", encoding="utf8"), ensure_ascii=False, indent=1)
        log("added to " + pr["_file"])
    return best
