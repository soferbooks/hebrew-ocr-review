"""Step 2: cut every area into lines and read each line with the printing's OCR engines.

Lines: the area's picture is made black and white (Otsu); rows with ink make a line, a thin run of ink (dots, nikud,
a geresh above) joins the line next to it; a line of much larger letters (e.g. the main text the commentary is
printed around) is marked 'big' and not read.  Each line is saved as a picture (work/lines/<id>.png; the id is the
page and the line's box).  Only what changed is done again (make_lines), and a line is read by an engine only once
for the same picture (run_engines: the cache is kept by the picture's pixels, the engine and its model).

Engines: the project file's "engines" says, for each engine family, which Python runs it and its settings:
  "engines": {"tess": {"python": ..., "tessdata": ..., "tesseract": ...},
              "kraken": {"python": ..., "model": ...}, "paddle": {"python": ..., "model": ...}}
Results: work/ocr/<printing>_<engine>.json {line id: text} and .conf.json, for the lines there are now;
work/lines.json; work/ocr_cache/ (every reading ever made, by picture).
"""
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def line_pitch(prof):
    """The distance between lines in an area (rows of ink repeat at it): the autocorrelation's first clear peak, or
    None when there is no clear repeat (fewer than 4 lines, or uneven lines)."""
    p = np.convolve(np.asarray(prof, dtype=float), np.ones(5) / 5, mode="same")
    p = p - p.mean()
    n = len(p)
    if n < 120 or not p.any():
        return None
    ac = np.correlate(p, p, mode="full")[n - 1:]
    ac = ac / ac[0]
    lo, hi = 15, min(n // 2, 400)                   # (an area of two or three lines has its pitch too)
    if hi <= lo + 2:
        return None
    peaks = [k for k in range(lo, hi) if ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1] and ac[k] > 0.25]
    if not peaks:
        return None
    best = max(peaks, key=lambda k: ac[k])
    first = next((k for k in peaks if ac[k] >= 0.7 * ac[best]), best)
    return int(first)


def segment(gray, box, med_hint=None):
    """Lines of one area: [(x0, y0, x1, y1, big, cut)] in page pixels (cut: cut from lines that touched).  med_hint:
    the page's usual line height, for a box of one line or two (mend_lines)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    a = gray[y0:y1, x0:x1]
    if a.size == 0:
        return []
    t, _ = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = a < (t if 40 < t < 220 else 128)          # (a page already black and white: Otsu gives 0)
    if ink.shape[0] >= 40:
        ink[:, ink.mean(0) > 0.8] = False           # (the scan's dark edge, a printed rule down the side: no letters)
    prof = ink.sum(1)
    on = prof > max(2, 0.01 * a.shape[1])
    runs, s = [], None
    for y, v in enumerate(list(on) + [False]):
        if v and s is None:
            s = y
        elif not v and s is not None:
            runs.append([s, y])
            s = None
    if not runs:
        return []
    hs = sorted(e - b for b, e in runs)
    hm = hs[len(hs) * 2 // 3] if hs else 10        # (a typical full line: thin runs are dots and marks)
    merged = True
    while merged and len(runs) > 1:
        merged = False
        for k, (b, e) in enumerate(runs):
            if e - b < 0.45 * hm:
                up = b - runs[k - 1][1] if k > 0 else 1e9
                dn = runs[k + 1][0] - e if k + 1 < len(runs) else 1e9
                if min(up, dn) < 0.6 * hm:
                    j = k - 1 if up <= dn else k + 1
                    runs[j] = [min(runs[j][0], b), max(runs[j][1], e)]
                    del runs[k]
                    merged = True
                    break
    hs = sorted(e - b for b, e in runs if e - b >= 0.45 * hm)
    med = hs[len(hs) // 2] if hs else hm
    # a print set tight (letters reaching into the next line on most lines) leaves few gaps: most runs are then two
    # lines or more, and their median is no line's height.  The rows of ink repeat at the line pitch: where that pitch
    # is clear and smaller, it is the line's height.
    if med_hint:
        med, hm = float(med_hint), min(hm, float(med_hint))
    pitch = None if med_hint else line_pitch(prof)
    by_pitch = False
    if pitch and pitch < 0.8 * med:
        med = pitch
        hm = min(hm, pitch)
        by_pitch = True
    # lines that touch (a dark scan, tall letters reaching the next line) make one tall run: cut it at the rows with
    # least ink, where each piece is an ordinary line's height
    prof_s = np.convolve(prof, np.ones(3) / 3, mode="same")
    split = []
    for b, e in runs:
        cur, n0 = b, len(split)
        while e - cur > 1.6 * med:
            # (where the line starts: a speck or a dot joined above it would push the place to cut too high)
            body0 = prof_s[cur:e]
            floor = 0.1 * np.median(body0[body0 > 0]) if (body0 > 0).any() else 0
            start = cur + next((i for i, v in enumerate(body0) if v > floor), 0)
            body = prof_s[cur:e]
            # no valley: one line of larger letters.  Where the rows repeat clearly at the pitch, a shallower valley
            # will do (across a wide area a few letters reaching into the next line on each line fill the gap between
            # them: a run of several lines was left as one 'big' line, unread), and if none is in the usual window, a
            # little further down (a first line set a little apart, as a line from the column beside ending higher)
            deep = (0.7 if by_pitch else 0.35) * np.median(body[body > 0])
            y = None
            for f in ((1.35, 1.6) if by_pitch else (1.35,)):
                lo, hi = start + int(0.7 * med), min(e - int(0.6 * med), start + int(f * med))
                if hi <= lo:
                    break
                yy = lo + int(np.argmin(prof_s[lo:hi]))
                if prof_s[yy] <= deep:
                    y = yy
                    break
            if y is None:
                # (a short line - a paragraph's last, set to one side - above or below a full one: across the whole
                # width the rows between them still hold the full line's ink; on the short line's side they are
                # empty.  A clear valley in either half is the place to cut)
                for half in (ink[:, ink.shape[1] // 2:], ink[:, :ink.shape[1] // 2]):
                    ph = np.convolve(half.sum(1), np.ones(3) / 3, mode="same")
                    hb = ph[cur:e]
                    if not (hb > 0).any():
                        continue
                    lo, hi = start + int(0.7 * med), min(e - int(0.6 * med), start + int(1.35 * med))
                    if hi <= lo:
                        break
                    yy = lo + int(np.argmin(ph[lo:hi]))
                    above, below = prof_s[cur:yy], prof_s[yy:e]     # (a line of letters on each side of it)
                    if ph[yy] <= 0.1 * np.median(hb[hb > 0]) and (above > 0).sum() >= 0.5 * med and \
                            (below > 0).sum() >= 0.5 * med:
                        y = yy
                        break
            if y is None:
                break
            split.append([cur, y, True])
            cur = y
        split.append([cur, e, len(split) > n0])
    runs = split
    out = []
    for b, e, cut in runs:
        # (a printed rule, a speck: no line of letters.  Where many rows touch, hm is the height of two or three rows
        # together: measured by it alone, a row standing free was thrown away)
        if e - b < 0.45 * min(hm, 1.3 * med) or e - b < 0.3 * med:
            continue
        cols = np.where(ink[b:e].sum(0) > 0)[0]
        if len(cols) == 0:
            continue
        pad = max(3, int(0.15 * (e - b)))
        out.append((x0 + max(0, int(cols[0]) - pad), y0 + max(0, b - pad), x0 + min(a.shape[1], int(cols[-1]) + pad + 1),
                    y0 + min(a.shape[0], e + pad), (e - b) > 1.6 * med, cut))
    return out


def whiten_outside(gray, region):
    """The page picture with everything outside the region's traced shape ("poly") made white, so the lines and
    the OCR see only what is inside it.  A region without a poly is returned as it is."""
    poly = region.get("poly")
    if not poly or len(poly) < 3:
        return gray
    x0, y0, x1, y1 = [int(round(v)) for v in region["box"]]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(gray.shape[1], x1), min(gray.shape[0], y1)
    out = np.full_like(gray, 255)
    if x1 <= x0 or y1 <= y0:
        return out
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    pts = np.array([[round(x) - x0, round(y) - y0] for x, y in poly], np.int32)
    cv2.fillPoly(mask, [pts], 255)
    crop = gray[y0:y1, x0:x1]
    out[y0:y1, x0:x1] = np.where(mask > 0, crop, 255)
    return out


# ---------------------------------------------------------------- lines, kept from run to run
INK_SPECK = 30          # pixels of ink below which a strip has nothing to read (dust, the edge of a letter's serif)


def pic_hash(a):
    """A line picture's mark: the same pixels always give the same mark.  The readings are kept by it."""
    a = np.ascontiguousarray(a, dtype=np.uint8)
    h = hashlib.sha1(repr(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()[:20]


def page_sig(png):
    st = os.stat(png)
    return [st.st_size, st.st_mtime_ns]


def region_key(r):
    poly = r.get("poly")
    return json.dumps({"box": [round(v) for v in r["box"]],
                       "poly": [[round(x), round(y)] for x, y in poly] if poly and len(poly) >= 3 else None,
                       **({"row": True} if r.get("row") else {})})


def fit_region(gray, ink, box, pool, covered):
    """The lines of a changed plain box, made from the lines the page had before (pool, used ones are taken out of
    it) and only what the change brought in:
      - an old line whose middle (height) is inside the box is kept as it was; where the box's new side edge cuts
        through its letters it is cut there (a new picture, read again); with nothing left inside it drops; one that
        is really two lines or more (the fresh cut finds them inside it) is cut afresh;
      - the box is cut into lines afresh, and a fresh line with ink outside every old box (covered) is new: alone it
        is read; where it meets kept lines (a box made wider, or moved onto the rest of a line) they become one line,
        read again.
    -> [[box, big, cut, old line or None, kind]]."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(gray.shape[1], x1), min(gray.shape[0], y1)
    got = []
    fresh = segment(gray, [x0, y0, x1, y1]) if x1 > x0 and y1 > y0 else []
    fh = sorted(f[3] - f[1] for f in fresh if not f[4])
    fm = fh[len(fh) // 2] if fh else None
    for l in list(pool):
        a, b, c, e = l["box"]
        if not y0 <= (b + e) / 2 <= y1:
            continue
        # an old line that is two lines or more (cut as one when its box's edge cut through the first of them: only
        # one was read) is not kept: the box is cut afresh there
        if fm and not l.get("big") and e - b > 1.6 * fm and \
                sum(1 for f in fresh if not f[4] and b <= (f[1] + f[3]) / 2 <= e) >= 2:
            covered[b:e, a:c] = False
            continue
        na, nc = max(a, x0), min(c, x1)
        if nc <= na:
            continue
        outside = int(ink[b:e, a:na].sum()) + int(ink[b:e, nc:c].sum())
        if outside <= INK_SPECK:
            pool.remove(l)
            got.append([list(l["box"]), l.get("big", False), l.get("cut", False), l, "kept"])
        elif nc - na >= 0.5 * (e - b) and ink[b:e, na:nc].sum() > INK_SPECK:
            pool.remove(l)
            got.append([[na, b, nc, e], l.get("big", False), l.get("cut", False), None, "cropped"])
        # (else: hardly anything of it is left in the box: it drops)
    # two old lines kept in the same place (a line read twice once, by boxes that overlapped): the larger is kept
    def inside(g, h):
        a, b, c, e = g[0]
        w = max(0, min(c, h[0][2]) - max(a, h[0][0])) * max(0, min(e, h[0][3]) - max(b, h[0][1]))
        return w >= 0.8 * max(1, (c - a) * (e - b))
    area = lambda g: (g[0][2] - g[0][0]) * (g[0][3] - g[0][1])
    got.sort(key=area, reverse=True)
    keep = []
    for g in got:
        if any(inside(g, h) for h in keep):
            if g[3] is not None:
                pool.append(g[3])           # (back to the pool: it drops)
            continue
        keep.append(g)
    got[:] = keep
    if x1 > x0 and y1 > y0:
        # (what this box's kept lines hold: a fresh line's ink beyond them is new, even where another old line, not
        # kept here, once covered it - a line once cut short by a wrong box is made whole)
        mine = np.zeros_like(covered)
        for g in got:
            ga, gb, gc, ge = g[0]
            mine[gb:ge, ga:gc] = True
        for a, b, c, e, big, cut in fresh:
            part = ink[b:e, a:c]
            new = int((part & ~(covered[b:e, a:c] & mine[b:e, a:c])).sum())
            if new <= max(INK_SPECK, 0.02 * int(part.sum())):
                continue
            over = [g for g in got if g[4] in ("kept", "cropped")           # (only old lines: fresh ones stay apart)
                    and min(e, g[0][3]) - max(b, g[0][1]) >= 0.5 * min(e - b, g[0][3] - g[0][1])]
            for g in over:
                got.remove(g)
            if over:
                bx = [min([a] + [g[0][0] for g in over]), min([b] + [g[0][1] for g in over]),
                      max([c] + [g[0][2] for g in over]), max([e] + [g[0][3] for g in over])]
                got.append([bx, big or any(g[1] for g in over), cut, None, "widened"])
            else:
                got.append([[a, b, c, e], big, cut, None, "new"])
    return got


def make_lines(pr, regions, pages, stats=None):
    """Every area cut into lines, each saved as a picture (work/lines/<id>.png, the id is the page and the line's box)
    with its mark ("pic", the cache of readings is kept by it).  Only what changed since the last time is done again:
    a page whose picture and boxes are as they were keeps its lines without being opened; a box as it was keeps its
    lines; a changed box keeps the old lines inside it and adds only what is new (fit_region); a deleted box's lines
    drop.  work/lines_state.json remembers each page's picture and boxes.  stats (a dict) gets the counts."""
    d = os.path.join(pr.work, "lines")
    os.makedirs(d, exist_ok=True)
    lf, sf = os.path.join(pr.work, "lines.json"), os.path.join(pr.work, "lines_state.json")
    prev = json.load(open(lf, encoding="utf8")) if os.path.exists(lf) else []
    state = json.load(open(sf, encoding="utf8")) if os.path.exists(sf) else {}
    old_by_page = defaultdict(list)
    for l in prev:
        old_by_page[l["page"]].append(l)
    old_pic = {l["id"]: l.get("pic") for l in prev}
    st = stats if stats is not None else {}
    for k in ("pages_same", "pages_redone", "kept", "cropped", "widened", "new", "dropped"):
        st.setdefault(k, 0)
    lines, new_state = [], {}
    for p in pages:
        pid = p["id"]
        regs = (regions.get(pid) or {}).get("regions") or []
        sig, keys = page_sig(p["png"]), [region_key(r) for r in regs]
        old = state.get(pid)
        valid = bool(old) and old.get("sig") == sig
        olds = old_by_page.get(pid, []) if valid else []
        new_state[pid] = {"sig": sig, "regions": keys}
        if valid and old.get("regions") == keys and (olds or not regs) and \
                all(l.get("pic") and os.path.exists(l["png"]) for l in olds):
            lines += olds
            st["pages_same"] += 1
            st["kept"] += sum(not l["big"] for l in olds)
            continue
        if not regs and not old_by_page.get(pid):
            continue
        st["pages_redone"] += 1
        gray = np.array(Image.open(p["png"]).convert("L"))
        ink = gray < 128
        old_keys = list(old.get("regions", [])) if valid else []
        by_old = defaultdict(list)
        for l in olds:
            by_old[l["region"]].append(l)
        claimed, got = set(), [None] * len(regs)
        for ri, k in enumerate(keys):                       # a box as it was: its lines as they were
            oi = next((i for i, ok in enumerate(old_keys) if ok == k and i not in claimed), None)
            if oi is not None and by_old[oi]:              # (a box whose lines were lost is cut again below)
                claimed.add(oi)
                got[ri] = [[list(l["box"]), l["big"], l.get("cut", False), l, "kept"] for l in by_old[oi]]
        covered = np.zeros(gray.shape, bool)
        for i, k in enumerate(old_keys):
            if not by_old[i]:                               # (nothing was kept from it: its ink is not covered)
                continue
            r = json.loads(k)
            if not r["poly"]:
                x0, y0, x1, y1 = r["box"]
                covered[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
        pool = [l for l in olds if l["region"] not in claimed and not l.get("shaped")]
        for ri, r in enumerate(regs):
            if got[ri] is not None:
                continue
            if r.get("row"):                                # one row, as measured: a line as it stands
                a, b, c, e = [int(round(v)) for v in r["box"]]
                a, b, c, e = max(0, a), max(0, b), min(gray.shape[1], c), min(gray.shape[0], e)
                got[ri] = [[[a, b, c, e], False, False, None, "new"]] if c > a and e > b else []
            elif json.loads(keys[ri])["poly"]:              # a traced shape: its lines afresh (same pictures: no OCR)
                got[ri] = [[[a, b, c, e], big, cut, None, "new"]
                           for a, b, c, e, big, cut in segment(whiten_outside(gray, r), r["box"])]
            else:
                got[ri] = fit_region(gray, ink, r["box"], pool, covered)
        for ri, r in enumerate(regs):
            shaped = bool(json.loads(keys[ri])["poly"])
            g = whiten_outside(gray, r) if shaped else gray
            for k, (bx, big, cut, ol, kind) in enumerate(sorted(got[ri], key=lambda x: (x[0][1], -x[0][2]))):
                if not big:
                    st[kind] += 1
                if ol is not None:
                    if ol.get("pic") and os.path.exists(ol["png"]):
                        lines.append({**ol, "region": ri, "line": k})
                        continue
                a, b, c, e = bx
                lid = f"{pid}_{a}_{b}_{c}_{e}"
                f = os.path.join(d, lid + ".png")
                crop = g[b:e, a:c]
                pic = pic_hash(crop)
                if old_pic.get(lid) != pic or not os.path.exists(f):
                    Image.fromarray(crop).save(f)
                lines.append({"id": lid, "page": pid, "printing": p["printing"], "region": ri, "line": k,
                              "box": [a, b, c, e], "big": bool(big), "cut": bool(cut), "png": f, "pic": pic,
                              **({"shaped": True} if shaped or r.get("row") else {}), **({"row": True} if r.get("row") else {})})
        # (an old line kept, cut at the new edge or made wider is not dropped)
        inpool = {id(l) for l in pool}
        left = [l for l in olds if l["region"] not in claimed and (l.get("shaped") or id(l) in inpool)]
        st["dropped"] += sum(not l["big"] for l in old_by_page.get(pid, [])) - sum(not l["big"] for l in olds) + \
            sum(not l["big"] for l in left)
    rows = [l for l in lines if l.get("row")]
    lines = mend_lines(pr, [l for l in lines if not l.get("row")], pages, st, regions)
    if rows:                                                # (rows measured by their maker: nothing in them to mend)
        at = {p["id"]: i for i, p in enumerate(pages)}
        lines = sorted(lines + rows, key=lambda l: (at[l["page"]], l["region"]))
    json.dump(lines, open(lf, "w", encoding="utf8"), ensure_ascii=False)
    json.dump(new_state, open(sf, "w", encoding="utf8"))
    return lines


def cut_at_valleys(gray, box, med):
    """Lines that touch so much that no row between them is white (a dark scan, descenders on ascenders): cut at the
    rows of least ink, a usual line's height or more apart; the bits of the lines above and under at the edges are
    left out.  -> [(x0, y0, x1, y1, big, cut)] as segment gives them, or [] when it does not part."""
    x0, y0, x1, y1 = [int(v) for v in box]
    a = gray[y0:y1, x0:x1]
    if a.size == 0 or y1 - y0 < 1.5 * med:
        return []
    t, _ = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    prof = (a < (t if 40 < t < 220 else 128)).sum(1).astype(float)
    k = max(3, int(0.15 * med))
    sm = np.convolve(prof, np.ones(k) / k, "same")
    hi = sm.max()
    if not hi:
        return []
    cuts, i = [], 0
    while i < len(sm):
        if sm[i] <= 0.4 * hi and (i == 0 or sm[i] <= sm[i - 1]) and (i + 1 == len(sm) or sm[i] <= sm[i + 1]):
            if not cuts or i - cuts[-1] >= 0.6 * med:
                cuts.append(i)
            elif sm[i] < sm[cuts[-1]]:
                cuts[-1] = i
        i += 1
    edges = [0] + cuts + [len(sm)]
    out = []
    for b, e in zip(edges, edges[1:]):
        if e - b >= 0.6 * med and sm[b:e].max() > 0.6 * hi:
            out.append((x0, y0 + b, x1, y0 + e, (e - b) > 1.6 * med, True))
    return out if len(out) >= 2 else []


def mend_lines(pr, lines, pages, st=None, regions=None):
    """Lines the cutting left wrong, made right (each a new picture, read again; the rest kept as they were):
      - two lines cut as one - a line much taller than the page's usual line that cuts into two lines of a usual
        height (a short last line of a paragraph above a full one: the reader read only one of them);
      - a line in pieces - two lines of one area on the same row (a box made wider once added the line's last
        letters as a line of their own): one line;
      - a line cut by its area's top or bottom edge (a box drawn through a line's letters: half a line read, as
        nonsense): made whole, down (or up) to the white under (over) it.
    st["mended"] gets the count."""
    d = os.path.join(pr.work, "lines")
    os.makedirs(d, exist_ok=True)
    png = {p["id"]: p["png"] for p in pages}
    by = defaultdict(list)
    for l in lines:
        by[l["page"]].append(l)
    # (the usual line of the whole printing: on a page of a line or two - a margin with one short gloss - the page's own
    # lines cannot say that a line is too tall, and two rows read as one lost most of their words)
    book = defaultdict(list)
    for l in lines:
        if not l["big"]:
            book[l.get("printing")].append(l["box"][3] - l["box"][1])
    usual = {k: float(np.median(v)) for k, v in book.items() if len(v) >= 100}
    out, n = [], 0
    for pid, ls in by.items():
        plain = [l for l in ls if not l["big"]]
        if not plain:
            out += ls
            continue
        med = float(np.median([l["box"][3] - l["box"][1] for l in plain]))
        if len(plain) <= 3:
            med = min(med, usual.get(ls[0].get("printing"), med))
        gray = None

        def picture():
            nonlocal gray
            if gray is None:
                gray = np.array(Image.open(png[pid]).convert("L"))
            return gray
        new = []
        # (a line left unread as 'big' that is a usual line with a bold heading word or brackets reaching higher -
        # up to twice the usual height - or two or three usual lines cut as one: read, cut again where it parts)
        ls2 = []
        for l in ls:
            h = l["box"][3] - l["box"][1]
            if l["big"] and l["box"][3] > l["box"][1]:
                # (a heading over a usual line: each read - a running head is no text, merge.is_running_head)
                every = segment(picture(), l["box"], med)
                if len(every) < 2:
                    every = cut_at_valleys(picture(), l["box"], med)
                if len(every) >= 2 and all(0.6 * med <= q[3] - q[1] <= 2.0 * med for q in every):
                    for q in every:
                        ls2.append({**l, "box": list(q[:4]), "big": False, "_redo": True})
                    n += 1
                    continue
                if h <= 2.0 * med:
                    ls2.append({**l, "big": False, "_redo": True})
                    n += 1
                    continue
            ls2.append(l)
        ls = ls2
        # (pieces of one row in one area: one line)
        rest = sorted(ls, key=lambda l: (l["region"], l["box"][1]))
        used = set()
        for i, l in enumerate(rest):
            if i in used:
                continue
            group = [l]
            for j in range(i + 1, len(rest)):
                o = rest[j]
                if j in used or o["region"] != l["region"] or o["big"] or l["big"]:
                    continue
                ov = min(o["box"][3], l["box"][3]) - max(o["box"][1], l["box"][1])
                if ov >= 0.6 * min(o["box"][3] - o["box"][1], l["box"][3] - l["box"][1]):
                    group.append(o)
                    used.add(j)
            if len(group) == 1:
                new.append(l)
                continue
            bx = [min(g["box"][0] for g in group), min(g["box"][1] for g in group),
                  max(g["box"][2] for g in group), max(g["box"][3] for g in group)]
            new.append({**l, "box": bx, "_redo": True})
            n += 1
        # (a line cut by its area's edge: made whole)
        regs = ((regions or {}).get(pid) or {}).get("regions") or []
        for l in new:
            if l["big"] or not (0 <= l["region"] < len(regs)) or l["box"][3] - l["box"][1] >= 0.8 * med:
                continue
            rb = regs[l["region"]]["box"]
            a, b, c, e = l["box"]
            g = picture()
            if abs(e - rb[3]) <= 3 or abs(b - rb[1]) <= 3:
                down = abs(e - rb[3]) <= 3
                y, lim = (e, min(g.shape[0], e + int(med))) if down else (b, max(0, b - int(med)))
                step = 1 if down else -1
                while y != lim and (g[y if down else y - 1, a:c] < 128).sum() > 2:
                    y += step
                # (only a line's own cut letters: no further than its missing part, not into the next line)
                if y != lim and 3 <= abs(y - (e if down else b)) <= 0.6 * med and \
                        (max(y, e) - min(y, b)) <= 1.2 * med:
                    l["box"] = [a, b, c, y] if down else [a, y, c, e]
                    l["_redo"] = True
                    n += 1
        # (two lines cut as one: cut again)
        fixed = []
        for l in new:
            h = l["box"][3] - l["box"][1]
            if not l["big"] and h > 1.45 * med:
                parts = [q for q in segment(picture(), l["box"], med) if not q[4]]
                if len(parts) >= 2 and all(q[3] - q[1] >= 0.6 * med for q in parts):
                    for q in parts:
                        fixed.append({**l, "box": list(q[:4]), "cut": True, "_redo": True})
                    n += 1
                    continue
            fixed.append(l)
        for l in fixed:
            if l.pop("_redo", False):
                a, b, c, e = l["box"]
                lid = f"{pid}_{a}_{b}_{c}_{e}"
                f = os.path.join(d, lid + ".png")
                crop = picture()[b:e, a:c]
                pic = pic_hash(crop)
                if not os.path.exists(f):
                    Image.fromarray(crop).save(f)
                l.update(id=lid, png=f, pic=pic)
            out.append(l)
    # (each area's lines numbered again, top to bottom)
    k = defaultdict(int)
    for l in sorted(out, key=lambda l: (l["page"], l["region"], l["box"][1], -l["box"][2])):
        l["line"] = k[(l["page"], l["region"])]
        k[(l["page"], l["region"])] += 1
    if st is not None:
        st["mended"] = n
    return out


# ---------------------------------------------------------------- the engines and the cache of their readings
def engine_settings(pr, eng):
    fam = eng.split(":")[0]
    s = dict(pr["engines"].get(fam, {}))
    more = s.pop("models", None) or {}
    if fam == "kraken" and ":" in eng:                        # (kraken:<name>: a second model, by its name)
        name = eng.split(":", 1)[1]
        if name not in more:
            raise SystemExit(f"{eng}: no such model under engines / kraken / models in the project file")
        s["model"] = more[name]
    for k in ("tessdata", "model", "python"):
        if s.get(k):
            s[k] = pr.path(s[k])
    return s


def out_file(pr, printing, eng):
    return os.path.join(pr.work, "ocr", f"{printing}_{eng.replace(':', '_')}.json")


def cache_dir(pr):
    return os.path.join(pr.work, "ocr_cache")


def file_id(pr, path):
    """What a model file (or folder) is, by its contents: the same model copied elsewhere is the same.  The sums
    are remembered by path, size and time (work/ocr_cache/files.json), so a big model is summed once."""
    if not path or not os.path.exists(path):
        return path
    memo_f = os.path.join(cache_dir(pr), "files.json")
    memo = json.load(open(memo_f, encoding="utf8")) if os.path.exists(memo_f) else {}
    files = [path] if os.path.isfile(path) else sorted(
        os.path.join(r, f) for r, ds, fs in os.walk(path) for f in fs
        if not any(part.startswith(".") for part in os.path.relpath(os.path.join(r, f), path).split(os.sep)))
    h = hashlib.sha1()
    for f in files:
        stt = os.stat(f)
        k = f"{os.path.abspath(f)}|{stt.st_size}|{stt.st_mtime_ns}"
        if k not in memo:
            s = hashlib.sha1()
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    s.update(chunk)
            memo[k] = s.hexdigest()
        h.update((os.path.relpath(f, path) if f != path else "").encode() + memo[k].encode())
    os.makedirs(cache_dir(pr), exist_ok=True)
    json.dump(memo, open(memo_f, "w", encoding="utf8"), indent=0)
    return h.hexdigest()[:16]


def engine_version(pr, eng):
    """(mark, what it is made of) of an engine as it reads: the engine and its options, its code's reading version
    (engines.READS), and its model's (and Tesseract's) contents.  Nothing else: a change to the rest of the program,
    or to where a model is kept, keeps the cache.  Any other setting in the project's "engines" (e.g. "version": 2,
    to read everything again after updating an engine's library) is part of it."""
    from .engines import READS
    fam = eng.split(":")[0]
    about = {"engine": eng, "reads": READS.get(fam, 1)}
    for k, v in sorted(engine_settings(pr, eng).items()):
        if k in ("python", "threads"):
            continue
        if k == "tessdata":
            about["model"] = file_id(pr, os.path.join(v, eng.split(":")[1] + ".traineddata"))
        elif k in ("model", "tesseract"):
            about[k] = file_id(pr, v)
        else:
            about[k] = v
    return hashlib.sha1(json.dumps(about, sort_keys=True).encode()).hexdigest()[:12], about


def cache_file(pr, eng, ver):
    return os.path.join(cache_dir(pr), f"{eng.replace(':', '_')}-{ver}.json")


def load_cache(pr, eng, ver):
    f = cache_file(pr, eng, ver)
    return json.load(open(f, encoding="utf8"))["read"] if os.path.exists(f) else {}


def save_cache(pr, eng, ver, about, cache):
    f = cache_file(pr, eng, ver)
    tmp = f + ".tmp"
    json.dump({"engine": eng, "about": about, "read": cache}, open(tmp, "w", encoding="utf8"), ensure_ascii=False)
    os.replace(tmp, f)


def seed_cache(pr, log=print):
    """Once, for a project read before the cache was kept by picture: its readings (work/ocr/<printing>_<engine>.json,
    kept by line id) go into the cache by their line pictures (work/lines/<id>.png), so nothing is read again."""
    marker = os.path.join(cache_dir(pr), "seeded.json")
    if os.path.exists(marker):
        return
    os.makedirs(cache_dir(pr), exist_ok=True)
    pics, n = {}, 0
    for p in pr["printings"]:
        for eng in p.get("engines", []):
            f = out_file(pr, p["key"], eng)
            if not os.path.exists(f):
                continue
            texts = json.load(open(f, encoding="utf8"))
            cf = f[:-5] + ".conf.json"
            confs = json.load(open(cf, encoding="utf8")) if os.path.exists(cf) else {}
            ver, about = engine_version(pr, eng)
            cache = load_cache(pr, eng, ver)
            for lid, t in texts.items():
                if lid not in pics:
                    png = os.path.join(pr.work, "lines", lid + ".png")
                    pics[lid] = pic_hash(np.array(Image.open(png).convert("L"))) if os.path.exists(png) else None
                if pics[lid] and pics[lid] not in cache:
                    cache[pics[lid]] = [t, confs.get(lid)]
                    n += 1
            save_cache(pr, eng, ver, about, cache)
    json.dump({"readings_kept": n}, open(marker, "w"))
    if n:
        log(f"  {n} earlier readings kept in the cache by their line pictures")


def read_lines(pr, eng, todo, log=print):
    """Run one engine (in its own Python) over [(pic, png)] -> {pic: [text, words with confidences or None]}."""
    s = engine_settings(pr, eng)
    py = s.pop("python", None) or sys.executable
    d = os.path.join(pr.work, "ocr")
    lst, out = os.path.join(d, "to_read.json"), os.path.join(d, "read_now.json")
    for f in (out, out[:-5] + ".conf.json"):
        if os.path.exists(f):
            os.remove(f)
    json.dump([list(x) for x in todo], open(lst, "w", encoding="utf8"), ensure_ascii=False)
    r = subprocess.run([py, os.path.join(HERE, "engines.py"), eng, lst, out, json.dumps(s)],
                       capture_output=True, text=True, encoding="utf8", errors="replace",
                       env={**os.environ, "PYTHONIOENCODING": "utf8"})
    if r.returncode != 0 or not os.path.exists(out):
        log(f"  {eng} FAILED: " + r.stderr[-800:])
        return {}
    texts = json.load(open(out, encoding="utf8"))
    cf = out[:-5] + ".conf.json"
    confs = json.load(open(cf, encoding="utf8")) if os.path.exists(cf) else {}
    return {k: [t, confs.get(k)] for k, t in texts.items()}


def run_engines(pr, lines, log=print, reader=None):
    """Read every line not yet read with the same picture by the same engine and model (the cache,
    work/ocr_cache/<engine>-<version>.json: {picture mark: [text, words with confidences]}); then write each
    printing's readings of its lines now (work/ocr/<printing>_<engine>.json and .conf.json), from the cache.
    -> {printing: {engine: {"read": lines read now, "cached": lines from the cache}}} (also work/ocr/last_reads.json)."""
    reader = reader or read_lines
    os.makedirs(os.path.join(pr.work, "ocr"), exist_ok=True)
    seed_cache(pr, log)
    counts = {}
    for p in pr["printings"]:
        ls = [l for l in lines if l["printing"] == p["key"] and not l["big"]]
        for eng in p.get("engines", []):
            ver, about = engine_version(pr, eng)
            cache = load_cache(pr, eng, ver)
            todo = {}
            for l in ls:
                if l["pic"] not in cache:
                    todo.setdefault(l["pic"], l["png"])
            if todo:
                cache.update(reader(pr, eng, sorted(todo.items()), log))
                save_cache(pr, eng, ver, about, cache)
            texts, confs = {}, {}
            for l in ls:
                if l["pic"] in cache:
                    t, c = cache[l["pic"]]
                    texts[l["id"]] = t
                    if c is not None:
                        confs[l["id"]] = c
            f = out_file(pr, p["key"], eng)
            json.dump(texts, open(f, "w", encoding="utf8"), ensure_ascii=False)
            cf = f[:-5] + ".conf.json"
            if confs:
                json.dump(confs, open(cf, "w", encoding="utf8"), ensure_ascii=False)
            elif os.path.exists(cf):
                os.remove(cf)
            missing = sum(l["pic"] not in cache for l in ls)
            counts.setdefault(p["key"], {})[eng] = {"read": len(todo), "cached": len(ls) - len(todo)}
            log(f"  {p['key']} {eng}: {len(todo)} lines read, {len(ls) - len(todo)} from the cache"
                + (f"; {missing} NOT READ" if missing else ""))
    json.dump(counts, open(os.path.join(pr.work, "ocr", "last_reads.json"), "w"), indent=1)
    return counts


def readings(pr, printing):
    """{engine: ({line id: text}, {line id: [[word, conf, box?]]})} of one printing."""
    out = {}
    for eng in pr.printing(printing).get("engines", []):
        f = out_file(pr, printing, eng)
        if os.path.exists(f):
            c = f[:-5] + ".conf.json"
            out[eng] = (json.load(open(f, encoding="utf8")),
                        json.load(open(c, encoding="utf8")) if os.path.exists(c) else {})
    return out
