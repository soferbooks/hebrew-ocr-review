"""Areas mode "parts": you show one page which part you want, and it is found on all the others.

Every page is cut into its blocks (blocks.py).  You click the part on one page of ``work/parts/parts.html`` (or draw
its box in editor.html); a page you changed is an example.  Every other page's blocks are then compared with the
examples': letter size and thickness, the rows' distance, the letters' look, the place on the page (left and right
pages mirror each other), and the little heading over a block, known again by its picture.  What counts for how much was
learnt from blocks of old Hebrew prints (data/parts.npz: numbers only).  The pages told surest join as examples.

A page put right by hand is one example more, so: run "areas", look at the pages parts.html puts first (those it is
least sure of), put them right, save, run "areas" again.
"""
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from . import blocks as K

HERE = os.path.dirname(os.path.abspath(__file__))
VERSION = 1
SAME_HEADING = .58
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


def thumb(ink):
    """A short line's picture, 20 high, as bits: to know a heading again."""
    r, c = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    if len(r) < 6 or len(c) < 12:
        return None
    a = ink[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    w = int(round(a.shape[1] * 20 / a.shape[0]))
    if w > 260:
        return None
    a = cv2.resize(a * 255, (max(8, w), 20), interpolation=cv2.INTER_AREA)
    return [int(a.shape[1]), np.packbits(a > 95).tobytes().hex()]


def describe(png):
    """-> {"W", "H", "f": the scale, "lines": [...], "blocks": [[[line numbers of a piece]]]}"""
    g = cv2.imdecode(np.fromfile(png, np.uint8), 0)
    f = max(1950 / g.shape[1], 200 / 350) if g.shape[1] > 1950 else 1.
    if f < 1:
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    r, lines, bl = K.find(g)
    out = []
    for l in lines:
        x0, y0, x1, y1 = l["box"]
        ink = r.let[y0:y1, x0:x1].copy()
        k = max(int(l["k"]), 1)
        out.append({"box": l["box"], "h": round(l["h"], 2), "t": round(l["t"], 2), "k": k, "look": look(ink),
                    "th": thumb(ink) if k <= 30 else None})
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
        if os.path.exists(f):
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
            keep(ex.map(describe, [g["png"] for g, _, _ in todo], chunksize=2))
    else:
        keep(map(describe, [g["png"] for g, _, _ in todo]))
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


def _pic(t):
    w, h = t
    a = np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8))[:20 * w].reshape(20, w).astype(np.float32)
    return cv2.GaussianBlur(a, (0, 0), .7), a


def same_word(a, b):
    """0-1: two pictures of one heading stand near .86, two headings of one width under .46: each third must agree."""
    a, b = a[0], b[1]
    w = a.shape[1]
    if not .9 < w / b.shape[1] < 1.11:
        return 0.
    b = cv2.copyMakeBorder(cv2.resize(b, (w, 20)), 2, 2, 4, 4, cv2.BORDER_CONSTANT)
    b = cv2.GaussianBlur(b, (0, 0), .7)
    least = 1.
    for i in range(3):
        s, e = i * w // 3, (i + 1) * w // 3
        least = min(least, float(cv2.matchTemplate(b[:, s:e + 8], a[:, s:e], cv2.TM_CCOEFF_NORMED).max()))
        if least < .4:
            break
    return least


def headings(ids, desc, bl):
    """Gives each block under a heading that comes on three pages or more the heading's number ("hd")."""
    seen, by = [], defaultdict(list)
    for b in bl:
        by[b["page"]].append(b)
    for n, page in by.items():
        p = desc[ids[n]]
        short = [(l["box"], l["th"]) for l in p["lines"] if l["th"] and l["k"] >= 5]
        for b in page:
            ls = [p["lines"][i] for q in p["blocks"][b["b"]] for i in q]
            f = ls[0]
            lh = np.median([l["box"][3] - l["box"][1] for l in ls])
            x0, x1, y = min(l["box"][0] for l in ls), max(l["box"][2] for l in ls), f["box"][1]
            c = []
            if len(ls) > 1 and f["th"] and f["k"] >= 5 and f["box"][2] - f["box"][0] < .9 * (x1 - x0):
                c.append(f["th"])
            c += [t for q, t in short if q[3] <= y + .4 * lh and y - q[3] < 2.6 * lh and q[0] >= x0 - lh
                  and q[2] <= x1 + lh and abs((q[0] + q[2]) / 2 - (x0 + x1) / 2) < .3 * (x1 - x0)]
            seen += [(b, _pic(t)) for t in c[:3]]
    kinds = []                                                         # [its pictures, its blocks]
    for b, a in seen:
        best, i = max(((max(same_word(a, e) for e in k[0]), i) for i, k in enumerate(kinds)), default=(0, 0))
        if best >= SAME_HEADING:
            kinds[i][1].append(b)
            if len(kinds[i][0]) < 4 and best < .8:
                kinds[i][0].append(a)
        else:
            kinds.append([[a], [b]])
    kinds = sorted((k for k in kinds if len({b["page"] for b in k[1]}) >= 3), key=lambda k: len(k[1]))
    for i, k in enumerate(kinds):
        for b in k[1]:
            b["hd"] = i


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
        self.chosen = np.zeros(len(bl), bool)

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


def pick(book, examples, chosen, alike=None, rounds=4):
    """examples: the example pages (numbers); chosen: a flag for each block, true for the part's on those pages.
    -> how sure (0-1) each block is the part"""
    from sklearn.ensemble import ExtraTreesClassifier
    alike = alike or Alike()
    pg, k = book.v["page"].astype(int), book.v["k"]
    on = np.isin(pg, list(examples))
    idx = {p: np.where(pg == p)[0] for p in sorted(set(pg))}
    first = {p: chosen[idx[p]] for p in examples if p in idx}
    lab, asked, x0 = dict(first), {}, book.alone()
    of = lambda flag: {book.hd[j] for p, l in first.items() for j, q in zip(idx[p], l)   # noqa: E731
                       if bool(q) == flag and book.hd[j] == book.hd[j]}
    good = of(True)
    bad = of(False) - good
    sign = np.array([0 if h != h else 1 if h in good else -1 if h in bad else -.5 for h in book.hd])
    x = np.column_stack([x0] + [sign] * 8)
    s = np.zeros(len(pg))
    for r in range(rounds):
        says, weight = [], []
        for p, l in lab.items():
            if p not in asked:
                asked[p] = np.stack([alike.chance(book.against(j)) for j in idx[p]], 1)
            c, none = asked[p], np.zeros(len(pg))
            a = c[:, l].max(1) if l.any() else none
            b = c[:, ~l].max(1) if (~l).any() else none
            says.append(a / (a + b + .04))
            weight.append(3. if p in first else 1.)
        s = np.average(says, axis=0, weights=weight)
        i = np.concatenate([idx[p] for p in lab])
        y = np.concatenate([lab[p] for p in lab])
        if len(lab) >= 3 and 3 <= y.sum() < len(y) - 2:
            w = np.concatenate([np.full(len(idx[p]), 3. if p in first else 1.) for p in lab])
            t = ExtraTreesClassifier(150, min_samples_leaf=2, class_weight="balanced", random_state=0)
            t.fit(x[i], y, sample_weight=w * np.minimum(np.sqrt(k[i]), 12))
            s = (s + t.predict_proba(x)[:, 1]) / 2
        s[on] = chosen[on]
        if r == rounds - 1:
            break
        q = {p: float(np.average(np.abs(s[idx[p]] - .5), weights=k[idx[p]])) for p in idx if p not in first}
        best = sorted(q, key=q.get, reverse=True)[:5 * (r + 1)]
        lab = {**first, **{p: s[idx[p]] > .5 for p in best}}
    return s


# ------------------------------------------------------------------ from boxes to blocks and back
def boxes_of(p, block):
    """A block's boxes in the page picture's own pixels, one for each piece."""
    out = []
    for q in p["blocks"][block]:
        b = np.array([p["lines"][i]["box"] for i in q])
        m = .15 * np.median(b[:, 3] - b[:, 1])
        out.append([round(v / p["f"]) for v in (max(0, b[:, 0].min() - m), max(0, b[:, 1].min() - m),
                                                min(p["W"], b[:, 2].max() + m), min(p["H"], b[:, 3].max() + m))])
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
    ids = [g["id"] for g in pages]
    desc = described(pr, pages, log)
    bl = gather(ids, desc)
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
    return {pid: [{"box": b, "note": "the part you showed" + ("" if sure[pid] >= UNSURE else ": not sure, look")}
                  for b in in_order([b for q in v for b in boxes_of(desc[pid], q)])] for pid, v in got.items()}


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
