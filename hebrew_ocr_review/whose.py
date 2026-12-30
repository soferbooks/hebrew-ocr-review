"""Whose words a line is, for areas mode "parts" ("known_texts": a folder of .txt files, one for each text you have that is
printed on such pages: the Gemara, Rashi, Tosafos ...).

A crowded page has several texts in the same letters, and their looks do not tell them apart; their words do.  Some lines
of each block are read once, roughly (one reader, no check), and looked for in the texts by their word pairs and threes.
A block's lines are told together: a text goes on until the words clearly pass to another, and there the block is parted.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

from .areas import mkey, ngrams

NONE, CHANGE = .48, 4.                         # (a line of none of them shares this much by chance and quotation; a change of text costs)
CLEAR = 5                                      # (a text is on these pages when this many lines are clearly its)


def load(folder):
    """{name: (word pairs, word threes)} of every .txt in a folder"""
    out = {}
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(".txt"):
            w = [k for k in map(mkey, open(os.path.join(folder, f), encoding="utf8").read().split()) if k]
            out[f[:-4]] = ngrams(w), ngrams(w, 3)
    return out


def share(words, texts):
    """How much of a line stands in each text (0-1), and how many word pairs it has."""
    a, b = [tuple(words[i:i + 2]) for i in range(len(words) - 1)], [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    if len(a) < 2:
        return np.zeros(len(texts)), 0
    return np.array([(sum(x in two for x in a) / len(a) + 1.6 * sum(x in three for x in b) / max(1, len(b))) / 2.6
                     for two, three in texts]), len(a)


def told(shares):
    """A block's read lines in order, [(share, pairs)] -> which text each is (-1: none of them)"""
    m = np.array([n for _, n in shares], float)
    v = np.column_stack([np.array([s for s, _ in shares]).reshape(len(shares), -1), np.full(len(shares), NONE)])
    e = v * np.minimum(m, 14)[:, None]
    best, back, n = e[0].copy(), [], e.shape[1]
    for r in range(1, len(e)):
        k = best.argmax()
        back.append(np.where(best >= best[k] - CHANGE, np.arange(n), k))
        best = e[r] + np.maximum(best, best[k] - CHANGE)
    at = [int(best.argmax())]
    for b in back[::-1]:
        at.append(int(b[at[-1]]))
    return [-1 if a == n - 1 else a for a in at[::-1]]


def settings(pr, a):
    """The reader for the rough reading: areas "reader", an engine of the project's ("kraken:<name>", "tess:heb")."""
    from .ocr import engine_settings
    eng = a.get("reader") or "tess:heb"
    cfg = engine_settings(pr, eng)
    return eng, cfg.pop("python", None) or sys.executable, cfg


def read(pr, a, pages, desc, want, log):
    """want: {(page id, line)} -> {(page id, line): words}, each line read once and kept in work/parts/words"""
    folder = os.path.join(pr.work, "parts", "words")
    os.makedirs(folder, exist_ok=True)
    eng, python, cfg = settings(pr, a)
    f = os.path.join(folder, hashlib.sha1(json.dumps([eng, cfg], sort_keys=True).encode()).hexdigest()[:10] + ".json")
    done = json.load(open(f, encoding="utf8")) if os.path.exists(f) else {}
    name = lambda pid, i: "_".join([pid, *map(str, desc[pid]["key"][-2:]), str(i)])   # noqa: E731
    tmp = tempfile.TemporaryDirectory(dir=folder)                      # (two runs at once do not touch each other's pictures)
    todo, png = [], {g["id"]: g["png"] for g in pages}
    for pid in sorted({p for p, _ in want}):
        ids = [i for p, i in sorted(want) if p == pid and name(p, i) not in done]
        if not ids:
            continue
        g, p = cv2.imdecode(np.fromfile(png[pid], np.uint8), 0), desc[pid]
        for i in ids:
            x0, y0, x1, y1 = p["lines"][i]["box"]
            m, k = .18 * (y1 - y0), p["f"]
            c = g[max(0, int((y0 - m) / k)):int((y1 + m) / k), max(0, int((x0 - m) / k)):int((x1 + m) / k)]
            if min(c.shape) < 4:
                done[name(pid, i)] = ""
                continue
            if c.shape[0] > 70:
                c = cv2.resize(c, None, fx=60 / c.shape[0], fy=60 / c.shape[0], interpolation=cv2.INTER_AREA)
            q = os.path.join(tmp.name, f"{len(todo)}.png")
            cv2.imencode(".png", c, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(q)
            todo.append((name(pid, i), q))
    if todo:
        log(f"  reading {len(todo)} lines roughly, to know whose words they are ...")
        lst, out = os.path.join(tmp.name, "list.json"), os.path.join(tmp.name, "read.json")
        json.dump(todo, open(lst, "w", encoding="utf8"))
        r = subprocess.run([python, os.path.join(os.path.dirname(os.path.abspath(__file__)), "engines.py"), eng, lst, out,
                            json.dumps(cfg)], capture_output=True, text=True, encoding="utf8", errors="replace")
        if r.returncode or not os.path.exists(out):
            raise RuntimeError("the rough reading failed: " + (r.stderr or r.stdout)[-600:])
        done.update(json.load(open(out, encoding="utf8")))
        new = os.path.join(tmp.name, "words.json")
        with open(new, "w", encoding="utf8") as fh:
            json.dump(done, fh, ensure_ascii=False)
        os.replace(new, f)
    tmp.cleanup()
    return {(p, i): [k for k in map(mkey, done.get(name(p, i), "").split()) if k] for p, i in want}


def tell(pr, a, pages, desc, log=print):
    """Parts each page's blocks where the words pass from one text to another and gives each block, in p["who"], [which text
    (-1: none of them; -2: not known), how many words it was told by].  -> the names of the texts found on the pages"""
    texts = load(pr.path(a["known_texts"]))
    if not texts:
        raise ValueError(f'no .txt files in "known_texts": {a["known_texts"]}')
    names, sets = list(texts), list(texts.values())
    blocks = []                                                        # [page, its lines worth reading, those read]
    for pid, p in desc.items():
        for b in p["blocks"]:
            ids = [i for q in b for i in q if p["lines"][i]["k"] >= 4]
            blocks.append([pid, ids, set(ids if len(ids) <= 6 else ids[::3] + ids[-1:])])
    got, found = {}, {}

    def look(want):
        want -= set(got)
        for k, w in read(pr, a, pages, desc, want, log).items():
            got[k] = share(w, sets)
    look({(pid, i) for pid, _, r in blocks for i in r})
    clear = np.zeros(len(names), int)
    for s, n in got.values():
        if n >= 5 and s.max() > .45 and (len(s) < 2 or np.sort(s)[-2] < s.max() - .1):
            clear[s.argmax()] += 1
    keep = [k for k, c in enumerate(clear) if c >= CLEAR]
    line = lambda pid, i: (got[pid, i][0][keep], got[pid, i][1])       # noqa: E731
    more = set()
    for pid, ids, r in blocks:                                         # where the text changes: the lines between, too
        q = [i for i in ids if i in r]
        w = told([line(pid, i) for i in q]) if q else []
        for x, y, u, v in zip(q, q[1:], w, w[1:]):
            if u != v:
                r |= set(ids[ids.index(x):ids.index(y)])
        more |= {(pid, i) for i in r}
    look(more)
    for pid, ids, r in blocks:
        q = [i for i in ids if i in r]
        for i, g in zip(q, told([line(pid, i) for i in q]) if q else []):
            found[pid, i] = g, got[pid, i][1]
    for pid, p in desc.items():
        out, who = [], []
        for b in p["blocks"]:
            now, last, words = [], None, {}

            def end():
                if any(now):
                    out.append([q for q in now if q])
                    who.append([max(words, key=words.get), sum(words.values())] if words else [-2, 0])
            for piece in b:
                now.append([])
                for i in piece:
                    g, n = found.get((pid, i), (None, 0))
                    if n >= 3 and last is not None and g != last:
                        end()
                        now, words = [[]], {}
                    if n >= 3:
                        last = g
                    if g is not None:
                        words[g] = words.get(g, 0) + n
                    now[-1].append(i)
            end()
        p["blocks"], p["who"] = out, who
    log("  known texts on these pages: " + (", ".join(names[k] for k in keep) or "none"))
    return [names[k] for k in keep]
