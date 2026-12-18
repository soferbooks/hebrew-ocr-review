"""Step 2: cut every area into lines and read each line with the printing's OCR engines.

Lines: the area's picture is made black and white (Otsu); rows with ink make a line, a thin run of ink (dots, nikud,
a geresh above) joins the line next to it; a line of much larger letters (e.g. the main text the commentary is
printed around) is marked 'big' and not read.  Each line is saved as a picture (work/lines/<id>.png; the id is the
page and the line's box, so an unchanged area keeps its lines and their readings).

Engines: the project file's "engines" says, for each engine family, which Python runs it and its settings:
  "engines": {"tess": {"python": ..., "tessdata": ..., "tesseract": ...},
              "kraken": {"python": ..., "model": ...}, "paddle": {"python": ..., "model": ...}}
Results: work/ocr/<printing>_<engine>.json {line id: text} and .conf.json; work/lines.json.
"""
import json
import os
import subprocess
import sys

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
    lo, hi = 15, min(n // 4, 400)
    if hi <= lo + 2:
        return None
    peaks = [k for k in range(lo, hi) if ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1] and ac[k] > 0.25]
    if not peaks:
        return None
    best = max(peaks, key=lambda k: ac[k])
    first = next((k for k in peaks if ac[k] >= 0.7 * ac[best]), best)
    return int(first)


def segment(gray, box):
    """Lines of one area: [(x0, y0, x1, y1, big, cut)] in page pixels (cut: cut from lines that touched)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    a = gray[y0:y1, x0:x1]
    if a.size == 0:
        return []
    t, _ = cv2.threshold(a, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = a < (t if 40 < t < 220 else 128)          # (a page already black and white: Otsu gives 0)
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
    pitch = line_pitch(prof)
    if pitch and pitch < 0.8 * med:
        med = pitch
        hm = min(hm, pitch)
    # lines that touch (a dark scan, tall letters reaching the next line) make one tall run: cut it at the rows with
    # least ink, where each piece is an ordinary line's height
    prof_s = np.convolve(prof, np.ones(3) / 3, mode="same")
    split = []
    for b, e in runs:
        cur, n0 = b, len(split)
        while e - cur > 1.6 * med:
            lo, hi = cur + int(0.7 * med), min(e - int(0.6 * med), cur + int(1.35 * med))
            if hi <= lo:
                break
            y = lo + int(np.argmin(prof_s[lo:hi]))
            body = prof_s[cur:e]
            if prof_s[y] > 0.35 * np.median(body[body > 0]):
                break                            # no valley: one line of larger letters
            split.append([cur, y, True])
            cur = y
        split.append([cur, e, len(split) > n0])
    runs = split
    out = []
    for b, e, cut in runs:
        if e - b < 0.45 * hm or e - b < 0.3 * med:     # (a printed rule, a speck: no line of letters)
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


def make_lines(pr, regions, pages):
    d = os.path.join(pr.work, "lines")
    os.makedirs(d, exist_ok=True)
    lines = []
    for p in pages:
        regs = regions[p["id"]]["regions"]
        if not regs:
            continue
        gray = np.array(Image.open(p["png"]).convert("L"))
        for ri, r in enumerate(regs):
            g = whiten_outside(gray, r)
            for k, (a, b, c, e, big, cut) in enumerate(segment(g, r["box"])):
                lid = f"{p['id']}_{a}_{b}_{c}_{e}"
                f = os.path.join(d, lid + ".png")
                if g is not gray or not os.path.exists(f):     # (a shape's lines are always made again)
                    Image.fromarray(g[b:e, a:c]).save(f)
                lines.append({"id": lid, "page": p["id"], "printing": p["printing"], "region": ri, "line": k,
                              "box": [a, b, c, e], "big": bool(big), "cut": bool(cut), "png": f})
    json.dump(lines, open(os.path.join(pr.work, "lines.json"), "w", encoding="utf8"), ensure_ascii=False)
    return lines


def engine_settings(pr, eng):
    fam = eng.split(":")[0]
    s = dict(pr["engines"].get(fam, {}))
    for k in ("tessdata", "model", "python"):
        if s.get(k):
            s[k] = pr.path(s[k])
    return s


def out_file(pr, printing, eng):
    return os.path.join(pr.work, "ocr", f"{printing}_{eng.replace(':', '_')}.json")


def run_engines(pr, lines, log=print):
    os.makedirs(os.path.join(pr.work, "ocr"), exist_ok=True)
    for p in pr["printings"]:
        items = [[l["id"], l["png"]] for l in lines if l["printing"] == p["key"] and not l["big"]]
        if not items:
            continue
        lst = os.path.join(pr.work, "ocr", f"list_{p['key']}.json")
        json.dump(items, open(lst, "w", encoding="utf8"), ensure_ascii=False)
        for eng in p.get("engines", []):
            s = engine_settings(pr, eng)
            py = s.pop("python", None) or sys.executable
            r = subprocess.run([py, os.path.join(HERE, "engines.py"), eng, lst, out_file(pr, p["key"], eng), json.dumps(s)],
                               capture_output=True, text=True, encoding="utf8", errors="replace",
                               env={**os.environ, "PYTHONIOENCODING": "utf8"})
            tail = (r.stdout.strip().splitlines() or [""])[-1]
            log(f"  {p['key']} {eng}: {tail}" + ("" if r.returncode == 0 else " FAILED: " + r.stderr[-800:]))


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
