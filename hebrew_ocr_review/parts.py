"""Areas mode "parts": you show one page which part you want, and it is found on all the others.

Every page is cut into its blocks (blocks.py).  You click the part on one page of ``work/parts/parts.html`` (or draw
its box in editor.html); a page you changed is an example.  Every other page's blocks are then compared with the
examples': letter size and thickness, the rows' distance, the letters' look, the place on the page (left and right
pages mirror each other).  What counts for how much was learnt from blocks of old Hebrew prints (data/parts.npz: numbers
only).  The little headings are learnt from the book itself (short lines that come again over a text) and looked for on
every page by their picture; a block is cut at a heading, one that goes on from the block above keeps its heading, and
what a heading stood over on the examples is told of its blocks elsewhere.  The pages told surest join as examples.

With "known_texts" (a folder of .txt files: the other texts printed on such pages) the words count too (whose.py): a
block in a known text's words is that text and not yours, and a block is parted where the words change.  Your part's
boxes are then straight outlines with steps (outline.py).

A page put right by hand is one example more, so: run "areas", look at the pages parts.html puts first (those it is
least sure of), put them right, save, run "areas" again.
"""
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import blocks as K, outline

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = 2
HEADING = .68                                  # (a heading found again stands at .7 and more, like words under .66)
LOOK = 24
UNSURE = .2                                    # (a page's sureness, 0-.5, under which it is to be looked at)


# ------------------------------------------------------------------ a page described
def look(ink):
    """The letters' look, whatever their size: their width, ink, longest strokes, and where the ink lies in them."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    k = [i for i in range(1, n) if st[i, 3] >= 6 and st[i, 2] >= 3]
    if len(k) < 4:
        return None
    big = float(np.percentile([st[i, 3] for i in k], 55))
    k = [i for i in k if .55 * big < st[i, 3] < 1.9 * big and st[i, 2] < 2.6 * big]
    if len(k) < 4:
        return None
    s = np.zeros((16, 16))
    across, down = [], []
    for j, i in enumerate(k):
        x, y, w, h = st[i, :4]
        g = lab[y:y + h, x:x + w] == i
        z = np.zeros((max(h, w), max(h, w)), np.uint8)
        t, l = (z.shape[0] - h) // 2, (z.shape[1] - w) // 2
        z[t:t + h, l:l + w] = g * 255
        s += cv2.resize(z, (16, 16), interpolation=cv2.INTER_AREA) / 255.
        if j < 80:
            across.append(np.sort(g.sum(1))[-3:].mean() / h)
            down.append(np.sort(g.sum(0))[-3:].mean() / h)
    s /= len(k)
    a = np.array([st[i, 2] / st[i, 3] for i in k])
    f = np.array([st[i, 4] / (st[i, 2] * st[i, 3]) for i in k])
    return [round(float(v), 3) for v in [a.mean(), a.std(), f.mean(), f.std(), np.mean(across), np.std(across),
                                         np.mean(down), np.std(down), *s.reshape(4, 4, 4, 4).mean((1, 3)).ravel()]]


def describe(png, ink_file):
    """Also writes the page's ink, half size, to ink_file (for the headings).
    -> {"W", "H", "f": the scale, "lines": [...], "blocks": [[[line numbers of a piece]]]}"""
    g = cv2.imdecode(np.fromfile(png, np.uint8), 0)
    f = max(1950 / g.shape[1], 200 / 350) if g.shape[1] > 1950 else 1.
    if f < 1:
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    r, lines, bl = K.find(g)
    half = cv2.resize(r.ink * 255, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imencode(".png", half)[1].tofile(ink_file)
    out = []
    for l in lines:
        x0, y0, x1, y1 = l["box"]
        ink = r.let[y0:y1, x0:x1].copy()
        k = max(int(l["k"]), 1)
        out.append({"box": l["box"], "h": round(l["h"], 2), "t": round(l["t"], 2), "k": k, "look": look(ink)})
    return {"W": g.shape[1], "H": g.shape[0], "f": f, "lines": out,
            "blocks": [[[int(i) for i in p] for p in b] for b in bl]}


def described(pr, pages, log=print, workers=None):
    """Every page's description, kept in work/parts/blocks and made again only for a changed picture."""
    folder = os.path.join(pr.work, "parts", "blocks")
    os.makedirs(folder, exist_ok=True)
    out, todo = {}, []
    for g in pages:
        st = os.stat(g["png"])
        key = [VERSION, st.st_size, int(st.st_mtime)]
        f = os.path.join(folder, g["id"] + ".json")
        if os.path.exists(f) and os.path.exists(f[:-5] + ".png"):
            d = json.load(open(f, encoding="utf8"))
            if d.get("key") == key:
                out[g["id"]] = d
                continue
        todo.append((g, key, f))

    def keep(got):
        for (g, key, f), d in zip(todo, got):
            d["key"] = key
            json.dump(d, open(f, "w", encoding="utf8"))
            out[g["id"]] = d
    if len(todo) > 3:
        log(f"  cutting {len(todo)} pages into blocks ...")
        with ProcessPoolExecutor(workers or max(1, min(4, (os.cpu_count() or 2) // 2))) as ex:
            keep(ex.map(describe, [g["png"] for g, _, _ in todo], [f[:-5] + ".png" for _, _, f in todo], chunksize=2))
    else:
        keep(map(describe, [g["png"] for g, _, _ in todo], [f[:-5] + ".png" for _, _, f in todo]))
    return out


# ------------------------------------------------------------------ the blocks of a book
def gather(ids, desc):
    """-> [block]: its page, number, style, place, and how it stands among its page's blocks"""
    out, spread = [], []
    for n, pid in enumerate(ids):
        p = desc[pid]
        page = []
        for bi, pieces in enumerate(p["blocks"]):
            ls = [p["lines"][i] for q in pieces for i in q]
            good = [l for l in ls if l["look"] and l["k"] >= 8] or [l for l in ls if l["look"]]
            style = None
            if good:
                x = np.array([[np.log(max(l["h"], 3)), np.log(max(l["t"], .5)), *l["look"]] for l in good])
                w = np.array([min(l["k"], 60) for l in good], float)
                style = (x * w[:, None]).sum(0) / w.sum()
                if len(good) >= 3:
                    spread.append((x - style) * np.sqrt(w / 60)[:, None])
            d = np.diff(sorted((l["box"][1] + l["box"][3]) / 2 for l in ls))
            d = d[d > 6]
            bx = np.array([l["box"] for l in ls])
            page.append({"page": n, "b": bi, "s": style, "pitch": float(np.median(d)) / p["W"] if len(d) > 1 else np.nan,
                         "x0": np.percentile(bx[:, 0], 20) / p["W"], "x1": np.percentile(bx[:, 2], 80) / p["W"],
                         "y0": bx[:, 1].min() / p["H"], "y1": bx[:, 3].max() / p["H"], "n": len(ls),
                         "k": sum(l["k"] for l in ls), "hd": None})
        w = np.array([b["k"] for b in page], float)
        st = np.array([b["s"][:2] if b["s"] is not None else [np.nan, np.nan] for b in page]).reshape(-1, 2)
        ok = ~np.isnan(st[:, 0])
        mean = np.average(st[ok], axis=0, weights=w[ok]) if ok.any() else np.zeros(2)
        for b, v in zip(page, st):
            b["rh"], b["rt"] = v - mean
            b["big"] = float((v[0] > st[:, 0]).mean()) if v[0] == v[0] else np.nan
            b["nb"] = len(page)
        out += page
    size = LOOK + 2
    r = np.concatenate(spread) if spread else np.eye(size)
    s = r.T @ r / len(r)
    s = .7 * s + .3 * np.diag(np.diag(s)) + 1e-5 * np.eye(size)        # (how one block's lines differ: only the ink)
    m = np.linalg.cholesky(np.linalg.inv(s) + 1e-6 * np.eye(size))
    for b in out:
        b["w"] = b["s"] @ m if b["s"] is not None else np.full(size, np.nan)
    return out


# ------------------------------------------------------------------ the headings
def _over(a, b, i):
    return min(a[i + 2], b[i + 2]) - max(a[i], b[i])


def page_ink(f):
    a = cv2.imdecode(np.fromfile(f, np.uint8), 0).astype(np.float32) / 255
    return cv2.GaussianBlur(a, (0, 0), .6)


def crop(ink, box):
    """The letters in a line's box, tight."""
    x0, y0, x1, y1 = [int(v // 2) for v in box]
    a = ink[y0:y1 + 1, x0:x1 + 1]
    r, c = np.where((a > .4).sum(1) > 1)[0], np.where((a > .4).sum(0) > 1)[0]
    return None if len(r) < 7 or len(c) < 20 else a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


def _match(a, t):
    m = cv2.matchTemplate(a, t, cv2.TM_CCOEFF_NORMED)
    m[~np.isfinite(m) | (m > 1.001)] = 0                               # (blank paper gives nonsense)
    return m


def like(ink, t, x, y, s=2):
    """0-1: how like t the ink at x, y is: each third of the word must agree, each may move by s."""
    h, w = t.shape
    least = 1.
    for i in range(3):
        a, e = i * w // 3, (i + 1) * w // 3
        q = ink[max(0, y - s):y + h + s, max(0, x + a - s):x + e + s]
        if q.shape[0] < h or q.shape[1] < e - a:
            return 0.
        least = min(least, float(_match(q, t[:, a:e]).max()))
    return least


def search(ink, t):
    """Where a heading's picture stands on a page.  -> [(x, y, how like)]"""
    h, w = t.shape
    if ink.shape[0] <= h or ink.shape[1] <= w:
        return []
    r = _match(ink, t)
    full = cv2.boxFilter(ink, -1, (w, h), anchor=(0, 0), normalize=False, borderType=cv2.BORDER_CONSTANT)
    r[full[:r.shape[0], :r.shape[1]] < .4 * t.sum()] = 0
    out = []
    for _ in range(6):
        _, v, _, (x, y) = cv2.minMaxLoc(r)
        if v < .55:
            break
        q = like(ink, t, x, y)
        if q >= HEADING:
            out.append((x, y, round(q, 2)))
        r[max(0, y - h):y + h, max(0, x - w // 2):x + w // 2] = 0
    return out


def learn_headings(pages, inks):
    """The book's headings: short lines that begin a block or stand over wider ones and come on three pages or more.
    -> [[one to three pictures of a heading]]"""
    found = []
    for n, p in enumerate(pages):
        x = np.array([l["box"] for l in p["lines"]], float).reshape(-1, 4)
        first = {b[0][0] for b in p["blocks"]}
        for i, l in enumerate(p["lines"]):
            x0, y0, x1, y1 = l["box"]
            w, h = x1 - x0, y1 - y0
            if l["k"] < 5 or not 2.2 < w / h < 13 or h > 110:
                continue
            o = np.minimum(x[:, 2], x1) - np.maximum(x[:, 0], x0)
            under = (x[:, 1] - y1 > -.3 * h) & (x[:, 1] - y1 < 2.7 * h) & (o > .7 * w) & (x[:, 2] - x[:, 0] > 1.1 * w)
            c = crop(inks[n], l["box"]) if under.any() or i in first else None
            if c is not None and 9 <= c.shape[0] < 55 and c.shape[1] < 330:
                found.append((n, c))
    near = lambda a, b, d: abs(a.shape[1] - b.shape[1]) <= d and abs(a.shape[0] - b.shape[0]) <= d   # noqa: E731
    kinds = []
    for n, c in found:
        best, kind = 0, None
        for k in kinds:
            if near(k[0][0], c, 4):
                q = like(np.pad(c, 5), k[0][0], 5, 5, 3)
                if q > best:
                    best, kind = q, k
        if best >= HEADING:
            kind[0].append(c)
            kind[1].add(n)
        else:
            kinds.append(([c], {n}))
    out = []
    for v, _ in sorted((k for k in kinds if len(k[1]) >= 3), key=lambda k: -len(k[1]))[:60]:
        v = v[:14]
        s = [sum(like(np.pad(b, 5), a, 5, 5, 3) for b in v if near(a, b, 4)) for a in v]
        t = v[int(np.argmax(s))]
        for k in out:                                                  # (the same heading of another scan)
            if any(.88 < t.shape[1] / u.shape[1] < 1.14 and max(
                    [q for *_, q in (search(np.pad(u, 8), t) if t.size <= u.size else search(np.pad(t, 8), u))], default=0) > .76
                   for u in k):
                if len(k) < 3:
                    k.append(t)
                break
        else:
            out.append([t])
    return out[:30]


def _search_page(a):
    f, kinds = a
    ink = page_ink(f)
    hits = [(q, k, [2 * x, 2 * y, 2 * (x + t.shape[1]), 2 * (y + t.shape[0])])
            for k, ts in enumerate(kinds) for t in ts for x, y, q in search(ink, t)]
    out = []
    for q, k, b in sorted(hits, key=lambda h: -h[0]):
        if not any(_over(b, c, 0) > .3 * (b[2] - b[0]) and _over(b, c, 1) > .3 * (b[3] - b[1]) for _, c in out):
            out.append((k, b))
    return out


def find_headings(pr, ids, desc, log=print, workers=None):
    """Gives each page its "heads": [[which heading, box]] (kept in work/parts/headings.json while no page changes)."""
    folder = os.path.join(pr.work, "parts")
    f = os.path.join(folder, "headings_" + hashlib.sha1("|".join(ids).encode()).hexdigest()[:10] + ".json")
    key = [VERSION, [desc[i]["key"] for i in ids]]
    if os.path.exists(f):
        d = json.load(open(f, encoding="utf8"))
        if d["key"] == key:
            for i in ids:
                desc[i]["heads"] = d["heads"][i]
            return
    log("  learning the book's headings ...")
    files = [os.path.join(folder, "blocks", i + ".png") for i in ids]
    some = sorted(set(np.linspace(0, len(ids) - 1, min(len(ids), 80)).astype(int)))      # (enough to learn them from)
    kinds = learn_headings([desc[ids[n]] for n in some], [page_ink(files[n]) for n in some])
    if len(ids) > 12 and kinds:
        with ProcessPoolExecutor(workers or max(1, min(4, (os.cpu_count() or 2) // 2))) as ex:
            got = list(ex.map(_search_page, [(q, kinds) for q in files], chunksize=2))
    else:
        got = [_search_page((q, kinds)) for q in files]
    for i, h in zip(ids, got):
        desc[i]["heads"] = [[int(k), [int(v) for v in b]] for k, b in h]
    json.dump({"key": key, "heads": {i: desc[i]["heads"] for i in ids}}, open(f, "w", encoding="utf8"))


def cut_at_headings(p):
    """A page's blocks parted at each heading and ornament standing in them; each line that is a heading gets "hd"."""
    ls = p["lines"]
    for l in ls:
        b, l["hd"] = l["box"], None
        for k, h in p["heads"]:
            if _over(b, h, 1) > .5 * min(b[3] - b[1], h[3] - h[1]) and _over(b, h, 0) > .6 * (h[2] - h[0]) \
                    and _over(b, h, 0) > .45 * (b[2] - b[0]):
                l["hd"] = k
    ornament = lambda l: l["k"] <= 4 and l["box"][2] - l["box"][0] > 4.5 * (l["box"][3] - l["box"][1])   # noqa: E731
    out = []
    for block in p["blocks"]:
        now, last = [], None
        for piece in block:
            part = []
            for i in piece:
                if last is not None and (ls[i]["hd"] is not None and ls[last]["hd"] is None or ornament(ls[i])
                                         or ornament(ls[last])):
                    if part:
                        now.append(part)
                    out.append(now)
                    now, part = [], []
                part.append(i)
                last = i
            if part:
                now.append(part)
        if now:
            out.append(now)
    p["blocks"] = out


def give_headings(p, page):
    """Each block's heading ("hd"): its own first line, or the one right over it with nothing between; of several, one
    that stands over this block alone (a page's middle title stands over the columns on both sides)."""
    ls, cand = p["lines"], []
    for b in page:
        own = [i for q in p["blocks"][b["b"]] for i in q]
        b["hd"] = ls[own[0]]["hd"]
        if b["hd"] is not None or b["k"] < 5:
            continue
        f, mine, c = ls[own[0]]["box"], set(own), []
        for j, (k, h) in enumerate(p["heads"]):
            lh, w, gap = h[3] - h[1], h[2] - h[0], f[1] - h[3]
            if not -.5 * lh <= gap < 3 * lh or _over(f, h, 0) < .35 * w:
                continue
            if any(i not in mine and l["k"] > 4 and l["box"][1] >= h[3] - .4 * lh and l["box"][3] <= f[1] + .4 * lh
                   and _over(l["box"], h, 0) > .3 * w for i, l in enumerate(ls)):
                continue
            c.append((j, gap, k, _over(f, h, 0) / w))
        cand.append((b, c))
    times = Counter(c[0] for _, cs in cand for c in cs)
    for b, cs in cand:
        good = [c for c in cs if c[3] >= .7]
        good = [c for c in good if times[c[0]] == 1] or (good if len(cs) == 1 else [])
        if good:
            b["hd"] = min(good, key=lambda c: c[1])[2]


def go_on(p, page):
    """"ch": a block's own heading, or that of the block above it which it goes on from; "far": how many steps up."""
    at = {}
    for b in page:
        ids = [i for q in p["blocks"][b["b"]] for i in q]
        x, k = np.array([p["lines"][i]["box"] for i in ids]), np.array([p["lines"][i]["k"] for i in ids])
        x = x[k >= min(8, k.max())]
        x = x[np.argsort(x[:, 1])]
        side = lambda z: (np.percentile(z[:, 0], 20), np.percentile(z[:, 2], 80))   # noqa: E731
        at[b["b"]] = (x[0, 1], x[:, 3].max(), side(x[:4]), side(x[-4:]), np.median(x[:, 3] - x[:, 1]))
        b["ch"], b["far"] = b["hd"], 0
    for b in sorted(page, key=lambda b: at[b["b"]][0]):
        if b["hd"] is not None or b["s"] is None:
            continue
        y, _, f, _, lh = at[b["b"]]
        c = []
        for a in page:
            if a is b or a["s"] is None or a["k"] < 12:
                continue
            _, end, _, l, _ = at[a["b"]]
            o = min(l[1], f[1]) - max(l[0], f[0])
            u = o / max(l[1] - l[0], f[1] - f[0])
            if -1.2 * lh < y - end < 3.2 * lh and o > .5 * min(l[1] - l[0], f[1] - f[0]) \
                    and abs(a["s"][0] - b["s"][0]) < (.22 if u > .8 else .1):
                c.append((u, a))
        if c:
            c.sort(key=lambda q: -q[0])
            if c[0][0] > .8 or len({a["ch"] for u, a in c if u > .4 * c[0][0]}) == 1:
                b["ch"], b["far"] = c[0][1]["ch"], c[0][1]["far"] + 1


def headings(ids, desc, bl):
    by = defaultdict(list)
    for b in bl:
        by[b["page"]].append(b)
    for n, page in by.items():
        give_headings(desc[ids[n]], page)
        go_on(desc[ids[n]], page)


# ------------------------------------------------------------------ which blocks are the part
class Alike:
    """How likely two blocks of a book are one text (the learnt trees, read with numpy)."""

    def __init__(self):
        self.t = dict(np.load(os.path.join(HERE, "data", "parts.npz")))

    def chance(self, x):
        t, rows = self.t, np.arange(len(x))
        r = np.full(len(x), float(t["base"]))
        for i in range(len(t["left"])):
            at = np.zeros(len(x), int)
            while True:
                leaf = t["is_leaf"][i][at]
                if leaf.all():
                    break
                v = x[rows, t["feature_idx"][i][at]]
                go = np.where(np.isnan(v), t["missing_go_to_left"][i][at], v <= t["num_threshold"][i][at])
                at = np.where(leaf, at, np.where(go, t["left"][i][at], t["right"][i][at]))
            r += t["value"][i][at]
        return 1 / (1 + np.exp(-r))


class Book:
    """The blocks of a book in columns, so that one block is compared with all the others at once."""

    def __init__(self, bl):
        self.v = {k: np.array([b[k] for b in bl], float) for k in
                  ("page", "pitch", "x0", "x1", "y0", "y1", "n", "k", "rh", "rt", "big", "nb")}
        none = np.full(LOOK + 2, np.nan)
        self.w = np.array([b["w"] for b in bl])
        self.s = np.array([b["s"] if b["s"] is not None else none for b in bl])
        self.hd = np.array([np.nan if b["hd"] is None else b["hd"] for b in bl])
        self.ch = np.array([-1 if b["ch"] is None else b["ch"] for b in bl])
        self.far = np.array([b["far"] for b in bl])
        self.who = np.array([b.get("who", (-2, 0))[0] for b in bl])    # (whose.py: which known text, told by how many words)
        self.words = np.array([b.get("who", (-2, 0))[1] for b in bl], float)
        self.told = any("who" in b for b in bl)

    def against(self, i):
        v, a = self.v, {k: q[i] for k, q in self.v.items()}
        d = np.abs(self.s - self.s[i])
        straight = np.maximum(abs(v["x0"] - a["x0"]), abs(v["x1"] - a["x1"]))
        mirror = np.maximum(abs(1 - v["x1"] - a["x0"]), abs(1 - v["x0"] - a["x1"]))
        off = lambda x0, x1: abs((x0 + x1) / 2 - .5)                   # noqa: E731
        no, na = np.isnan(self.hd), np.isnan(self.hd[i])
        return np.stack([((self.w - self.w[i]) ** 2).mean(1), d[:, 0], d[:, 1], np.abs(np.log(v["pitch"] / a["pitch"])),
                         *d[:, 2:10].T, np.sqrt((d[:, 10:] ** 2).sum(1)), abs(v["rh"] - a["rh"]), abs(v["rt"] - a["rt"]),
                         abs(v["big"] - a["big"]), np.minimum(straight, mirror), straight,
                         abs((v["x1"] - v["x0"]) - (a["x1"] - a["x0"])), abs(v["y0"] - a["y0"]), abs(v["y1"] - a["y1"]),
                         abs(off(v["x0"], v["x1"]) - off(a["x0"], a["x1"])), np.minimum(v["k"], a["k"]),
                         np.minimum(v["n"], a["n"]), abs(np.log(v["k"] / a["k"])), v["nb"],
                         np.where(no | na, np.nan, self.hd == self.hd[i]), (no != na) * 1.], 1).astype(np.float32)

    def alone(self):
        v = self.v
        side, far = np.minimum(v["x0"], 1 - v["x1"]), np.maximum(v["x0"], 1 - v["x1"])
        x = np.column_stack([self.s, v["rh"], v["rt"], v["big"], v["pitch"], v["x0"], v["x1"], side, far,
                             abs((v["x0"] + v["x1"]) / 2 - .5), v["x1"] - v["x0"], v["y0"], v["y1"], np.log(v["k"]),
                             np.log(v["n"]), v["page"] % 2])
        return np.nan_to_num(x)


def others_words(book, on, chosen):
    """Blocks in a known text's words are that text, and off the page (unless on the examples that text was the part)."""
    k, off = book.v["k"], (book.who >= 0) & (book.words >= 14)
    for g in set(book.who[off]):
        i = on & (book.who == g) & (book.words >= 6)
        if i.any() and k[i & chosen].sum() > .5 * k[i].sum():
            off &= book.who != g
    for c in set(book.ch[on & chosen]) - {-1}:                         # (a short note under the part's own heading may be all quotation)
        i = on & (book.ch == c) & (book.far == 0) & (k >= 15)
        if i.any() and (i & chosen).sum() > .8 * i.sum():
            off &= ~((book.ch == c) & (book.far == 0) & (book.words < 60))
    return off


def by_heading(book, s, on, chosen, shown, off):
    """What each heading stood over on the example pages, told of its blocks on the others."""
    pg, k = book.v["page"], np.where(off, 0, book.v["k"])
    s = s.copy()
    for c in set(book.ch[on]) - {-1}:
        seen = on & (book.ch == c) & (book.far == 0) & (k >= 15)
        if not seen.any():
            continue
        q = (seen & chosen).sum() / seen.sum()
        w = (.4 if shown == 1 else .8) * (1 if q > .8 or q < .2 else .4)
        if q <= .5:                                                    # (a heading is ruled out more slowly)
            w *= min(1, len(set(pg[seen])) / 3)
        i = ~on & (book.ch == c)
        w = np.where(book.far[i] > 0, .8 * w, w)
        s[i] = (1 - w) * s[i] + w * q
    return s


def pick(book, examples, chosen, alike=None, rounds=4):
    """examples: the example pages (numbers); chosen: a flag for each block, true for the part's on those pages.
    -> how sure (0-1) each block is the part"""
    from sklearn.ensemble import ExtraTreesClassifier
    alike = alike or Alike()
    pg, k = book.v["page"].astype(int), book.v["k"]
    on = np.isin(pg, list(examples))
    off = others_words(book, on, chosen)
    idx = {p: np.where((pg == p) & ~off)[0] for p in sorted(set(pg))}
    first = {p: chosen[idx[p]] for p in examples if p in idx}
    lab, asked = dict(first), {}
    good = set(book.ch[on & chosen & ~off]) - {-1}
    bad = set(book.ch[on & ~chosen & ~off]) - {-1} - good
    of_none = on & ~off & (book.words >= 6)                            # (how much of what no known text claims is the part)
    left = k[of_none & chosen].sum() / k[of_none].sum() if of_none.any() else .5
    sign = np.array([0 if c == -1 else 1 if c in good else -1 if c in bad else -.5 for c in book.ch])
    x = np.column_stack([book.alone()] + [sign] * 8)
    least, void = (.02, .05) if book.told else (0, 0)                  # (a page where nothing else is left still says something)
    s = np.zeros(len(pg))
    for r in range(rounds):
        says, weight = [], []
        for p, l in lab.items():
            if p not in asked:
                asked[p] = np.stack([alike.chance(book.against(j)) for j in idx[p]], 1) if len(idx[p]) else np.zeros((len(pg), 0))
            c, none = asked[p], np.zeros(len(pg))
            a = c[:, l].max(1) if l.any() else none
            b = c[:, ~l].max(1) if (~l).any() else none + void
            says.append((a + least) / (a + b + .04))
            weight.append(3. if p in first else 1.)
        s = np.average(says, axis=0, weights=weight)
        i = np.concatenate([idx[p] for p in lab])
        y = np.concatenate([lab[p] for p in lab])
        if len(lab) >= 3 and 3 <= y.sum() < len(y) - 2:
            w = np.concatenate([np.full(len(idx[p]), 3. if p in first else 1.) for p in lab])
            t = ExtraTreesClassifier(100, min_samples_leaf=2, class_weight="balanced", random_state=0)
            t.fit(x[i], y, sample_weight=w * np.minimum(np.sqrt(k[i]), 12))
            s = (s + t.predict_proba(x)[:, 1]) / 2
        s = by_heading(book, s, on, chosen, len(first), off)
        if book.told and left > .5:
            s = s + .5 * np.minimum(1, book.words / 20) * (book.who == -1) * min(1, (len(first) + 1) / 3) * np.maximum(0, left - s)
        s[off] = .02
        s[on] = chosen[on]
        if r == rounds - 1:
            break
        q = {p: float(np.average(np.abs(s[idx[p]] - .5), weights=k[idx[p]])) for p in idx if p not in first and len(idx[p])}
        best = sorted(q, key=q.get, reverse=True)[:5 * (r + 1)]
        lab = {**first, **{p: s[idx[p]] > .5 for p in best}}
    return s


# ------------------------------------------------------------------ from boxes to blocks and back
def boxes_of(p, block):
    """A block's boxes in the page picture's own pixels: a piece is one box, unless that would take in a line of
    another block (a column that turns narrower round its neighbour): then it is parted there."""
    mine = {i for q in p["blocks"][block] for i in q}
    other = np.array([l["box"] for i, l in enumerate(p["lines"]) if i not in mine], float).reshape(-1, 4)
    cx, cy = (other[:, 0] + other[:, 2]) / 2, (other[:, 1] + other[:, 3]) / 2
    takes = lambda b: ((cx > b[0]) & (cx < b[2]) & (cy > b[1]) & (cy < b[3])).sum()   # noqa: E731
    out = []
    for q in p["blocks"][block]:
        now = None
        for i in q:
            l = p["lines"][i]["box"]
            if now is not None:
                both = [min(now[0], l[0]), min(now[1], l[1]), max(now[2], l[2]), max(now[3], l[3])]
                if takes(both) <= takes(now) + takes(l):
                    now = both
                    continue
                out.append(now)
            now = list(l)
        out.append(now)
    m = .15 * np.median([p["lines"][i]["box"][3] - p["lines"][i]["box"][1] for i in mine])
    return [[round(v / p["f"]) for v in (max(0, b[0] - m), max(0, b[1] - m), min(p["W"], b[2] + m), min(p["H"], b[3] + m))]
            for b in out]


def outlines(p, blocks):
    """The part's outlines on a page, all its blocks together: straight sides with steps (a region with a "poly" where there
    are steps).  Never through a word of the part, and round no line of another text."""
    pieces = [q for b in blocks for q in p["blocks"][b]]
    mine, column = [i for q in pieces for i in q], [n for n, q in enumerate(pieces) for _ in q]
    if not mine:
        return []
    other = np.array([l["box"] for i, l in enumerate(p["lines"]) if i not in set(mine) and l["k"] >= 2], float).reshape(-1, 4)
    cx, cy = (other[:, 0] + other[:, 2]) / 2, (other[:, 1] + other[:, 3]) / 2
    m = .15 * np.median([p["lines"][i]["box"][3] - p["lines"][i]["box"][1] for i in mine])
    px = lambda b: [round(v / p["f"]) for v in b]                      # noqa: E731
    out = []
    for g in outline.shapes([p["lines"][i]["box"] for i in mine], column):
        rows, lines = g["rows"], np.array([p["lines"][mine[i]]["box"] for i in g["lines"]], float)
        if any(((cx > r[0]) & (cx < r[2]) & (cy > r[1]) & (cy < r[3])).any() for r in rows):
            rows = None                                                # (another's line inside: the blocks' own boxes)
        elif any(max(r[0] - l[0], l[2] - r[2]) > .3 * (l[3] - l[1]) for l in lines for r in rows
                 if r[1] <= (l[1] + l[3]) / 2 <= r[3]):
            for r in rows:                                             # (a word sticks out: the side moves out to it)
                z = lines[((lines[:, 1] + lines[:, 3]) / 2 >= r[1]) & ((lines[:, 1] + lines[:, 3]) / 2 <= r[3])]
                if len(z):
                    r[0], r[2] = min(r[0], z[:, 0].min()), max(r[2], z[:, 2].max())
            if any(((cx > r[0]) & (cx < r[2]) & (cy > r[1]) & (cy < r[3])).any() for r in rows):
                rows = None
        if rows is None:
            return None
        rows = [[max(0, r[0] - m), r[1] - (m if k == 0 else 0), min(p["W"], r[2] + m), r[3] + (m if k == len(rows) - 1 else 0)]
                for k, r in enumerate(rows)]
        box = [min(r[0] for r in rows), max(0, rows[0][1]), max(r[2] for r in rows), min(p["H"], rows[-1][3])]
        out.append({"box": px(box), **({"poly": [px(q) for q in outline.poly(rows)]} if len(rows) > 1 else {})})
    return out


def in_boxes(p, block, boxes):
    """How much of a block's lettering lies in these boxes (0-1)."""
    a = t = 0
    for q in p["blocks"][block]:
        for i in q:
            l = p["lines"][i]
            x, y = (l["box"][0] + l["box"][2]) / 2 / p["f"], (l["box"][1] + l["box"][3]) / 2 / p["f"]
            t += l["k"]
            a += l["k"] * any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in boxes)
    return a / max(t, 1)


def in_order(boxes):
    """Down the page; of two side by side the right one first."""
    out = []
    for b in sorted(boxes, key=lambda b: b[1]):
        i = len(out)
        while i and min(b[3], out[i - 1][3]) - max(b[1], out[i - 1][1]) > .3 * min(b[3] - b[1], out[i - 1][3] - out[i - 1][1]) \
                and b[0] >= out[i - 1][2] - .1 * (b[2] - b[0]):
            i -= 1
        out.insert(i, b)
    return out


def surely(q):
    """How sure a page is (0-.5): as its most doubtful block is, tiny ones (under 4% of its letters) left aside."""
    k = np.array([b["k"] for b, _ in q], float)
    far = np.array([abs(v - .5) for _, v in q])
    return float(far[k >= .04 * k.sum()].min()) if len(q) else 0.


def find(pr, p, pages, edited, log=print):
    """Areas mode "parts" for one printing.  -> {page id: [region]}"""
    from . import whose
    ids = [g["id"] for g in pages]
    desc = described(pr, pages, log)
    find_headings(pr, ids, desc, log)
    for i in ids:
        cut_at_headings(desc[i])
    if p and p["areas"].get("known_texts"):
        whose.tell(pr, p["areas"], pages, desc, log)
    bl = gather(ids, desc)
    for b in bl:
        if "who" in desc[ids[b["page"]]]:
            b["who"] = desc[ids[b["page"]]]["who"][b["b"]]
    headings(ids, desc, bl)
    ex, chosen = [], np.zeros(len(bl), bool)
    for n, pid in enumerate(ids):
        e = (edited or {}).get("pages", {}).get(pid)
        if e and e.get("edited"):
            ex.append(n)
            bs = [] if e.get("none_here") else [r["box"] for r in e.get("regions", [])]
            for j, b in enumerate(bl):
                chosen[j] |= b["page"] == n and in_boxes(desc[pid], b["b"], bs) > .5
    if not chosen.any():
        n = len(ids)
        rich = sorted(range(n), key=lambda i: -len(desc[ids[i]]["blocks"]))[:max(4, n // 3)]
        first = sorted(rich[::max(1, len(rich) // 4)][:4])
        write_page(pr, pages, desc, {}, [ids[i] for i in first], {}, edited)
        log("  no page shows yet which part you want: open work/parts/parts.html, click the part on one page (or draw "
            "it in editor.html), save, and run \"areas\" again")
        return {i: [] for i in ids}
    s = pick(Book(bl), ex, chosen)
    got, sure, by = {}, {}, defaultdict(list)
    for b, v in zip(bl, s):
        by[b["page"]].append((b, v))
    usual = np.mean([any(v > .5 for _, v in q) for q in by.values()]) > .8
    for n, pid in enumerate(ids):
        q = by.get(n, [])
        got[pid] = [b["b"] for b, v in q if v > .5]
        sure[pid] = .5 if n in ex else surely(q)
        if usual and not got[pid] and n not in ex:                     # (the part is on nearly every page, not here)
            sure[pid] = min(sure[pid], UNSURE - .01)
    ask = sorted((i for i in ids if sure[i] < UNSURE), key=sure.get)
    json.dump({i: round(sure[i], 3) for i in sorted(ids, key=sure.get)},
              open(os.path.join(pr.work, "parts", "sure.json"), "w", encoding="utf8"), indent=1)
    rest = [i for i in sorted(ids, key=sure.get) if ids.index(i) not in ex]
    write_page(pr, pages, desc, got, (ask + [i for i in rest if i not in ask])[:12], sure, edited)
    log(f"  the part found on {sum(bool(v) for v in got.values())} of {len(ids)} pages, from {len(ex)} example page(s); "
        f"{len(ask)} pages to look at: work/parts/parts.html")
    out = {}
    for pid, v in got.items():
        rs = (outlines(desc[pid], v) if "who" in desc[pid] else None) or \
            [{"box": b} for q in v for b in boxes_of(desc[pid], q)]
        note = "the part you showed" + ("" if sure[pid] >= UNSURE else ": not sure, look")
        by_box = {tuple(r["box"]): r for r in rs}
        out[pid] = [{**by_box[tuple(b)], "note": note} for b in in_order([r["box"] for r in rs])]
    return out


def write_page(pr, pages, desc, got, show, sure, edited):
    """work/parts/parts.html: these pages with their blocks to click; Save gives regions_edited.json."""
    png = {g["id"]: g for g in pages}
    data = []
    for pid in show:
        p = desc[pid]
        g = cv2.imdecode(np.fromfile(png[pid]["png"], np.uint8), 0)
        k = min(1., 1100 / g.shape[1])
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 72])[1].tofile(os.path.join(pr.work, "parts", pid + ".jpg"))
        e = (edited or {}).get("pages", {}).get(pid) or {}
        on = got.get(pid, []) if not e.get("edited") else \
            [i for i in range(len(p["blocks"])) if in_boxes(p, i, [r["box"] for r in e.get("regions", [])]) > .5]
        data.append({"id": pid, "label": png[pid]["label"], "w": round(p["W"] / p["f"]), "h": round(p["H"] / p["f"]),
                     "blocks": [boxes_of(p, i) for i in range(len(p["blocks"]))], "on": on,
                     "sure": round(200 * sure.get(pid, 0))})
    t = open(os.path.join(HERE, "web", "parts.html"), encoding="utf8").read()
    js = json.dumps({"project": pr["key"], "pages": data, "edited": (edited or {}).get("pages", {}), "found": bool(got)},
                    ensure_ascii=False).replace("</", "<\\/")
    open(os.path.join(pr.work, "parts", "parts.html"), "w", encoding="utf8").write(t.replace("/*DATA*/null", js))
