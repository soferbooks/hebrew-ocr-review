"""Step 1: the areas of each page to read, for every printing.

Modes (the printing's "areas" in the project file):
  heading  the PDF's text layer has the text's own heading ("heading_key", a word of it, e.g. "שאנץ"); the area is the
           column of lines under it, down to another heading ("stop_headings": words a heading starts with) or a
           white band.  A heading with "(" or "continued" words after the key ("cont_words") is a continuation: read
           after the plain one on that page.
  match    the page is read once by Tesseract (one model, "tsv_model"); each line piece, with the lines around it, is
           matched (word pairs) against the reference printing's text (from its areas' text layer) and against other
           texts printed on such pages ("known_texts": a folder of .txt files; "main_text": a .txt whose word pairs
           are left aside, e.g. the text all of them quote).  Pieces that are the text are gathered into columns.
  file     the areas come from a file made by another program ("file": {page id: [{"box": [l, t, r, b], "note": ..., "poly": ...}]},
           in pixels of the page pictures, in reading order; a region may also have "row": true (it is one printed row, read as it stands) and "poly": [[x, y], ...], a traced shape
           inside its box: only what is inside the shape is read): for a layout this program does not find by itself.
           With "columns": false they are used as they are (not cut into columns or joined), and so are the user's own
                    boxes on those pages: in the order given, with no overlap settled (the file gives them clean).
  parts    you click the part you want on one page (work/parts/parts.html, or draw its box in the editor) and it is
           found on all the others; every page you put right is one example more (parts.py; needs scikit-learn).
  manual   nothing is found: the areas are drawn in the editor.
Then the user's own boxes (regions_edited*.json, from the editor or the review page) replace the program's on each
page they changed; every area is cut into its columns and overlaps are settled (columns.py).
Option "snap_lines": true (with "snap_stops": a file of boxes not to grow into): the program's boxes are grown at top
and bottom to take in whole lines, and their sides moved out where they cut line ends (snap.py).

Output: work/regions_auto.json, regions.json, regions_data.js (for editor.html), overview.html, work/thumbs/.
"""
import csv
import glob
import hashlib
import html
import json
import os
import re
import shutil
import statistics
import subprocess
from collections import defaultdict

import numpy as np
from PIL import Image

from . import columns as C
from .pages import page_lines, page_numbers

NIK = re.compile("[֑-ׇ]")
HEBW = re.compile("[א-ת]+")
FINALS = str.maketrans("ךםןףץ", "כמנפצ")
EDITED_NAME = "regions_edited"
HERE = os.path.dirname(os.path.abspath(__file__))


def mkey(w):
    """A loose key for finding a text: letters only, no final forms, no ו or י (added or left out freely)."""
    k = "".join(HEBW.findall(NIK.sub("", w))).translate(FINALS)
    return k.replace("ו", "").replace("י", "") or k


def ngrams(ws, n=2):
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


# ---------------------------------------------------------------- heading mode
def heading_areas(pr, p, pages, ink_of):
    """{page id: [ {box, note} ]} and {page id: text layer lines}."""
    a = p["areas"]
    key = a["heading_key"]
    stops = tuple(s.replace(" ", "") for s in a.get("stop_headings", []))
    cont_words = a.get("cont_words", ["(", "המש"])
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pr.path(p["pdf"]))
    out, layer = {}, {}
    for pg in pages:
        lines = page_lines(pdf, pg["pdf_page"] - 1, p.get("dpi", 400))
        layer[pg["id"]] = lines
        ink = ink_of(pg)
        if not lines:
            out[pg["id"]] = []
            continue
        lh = statistics.median(l["box"][3] - l["box"][1] for l in lines)
        regs = []
        for h in lines:
            t = NIK.sub("", h["text"])
            if key not in t.replace(" ", "") or len(h["words"]) > 5:
                continue
            after = t.replace(" ", "").split(key, 1)[1]
            cont = any(c in after for c in cont_words)
            hx = (h["box"][0] + h["box"][2]) / 2
            hb = h["box"][3]
            below = [l for l in lines if hb - 2 < l["box"][1] < hb + 8 * lh and l["box"][0] - 5 <= hx <= l["box"][2] + 5
                     and l is not h]
            if not below:
                continue
            x0 = statistics.median(sorted(l["box"][0] for l in below)[:max(1, len(below) // 2)])
            x1 = statistics.median(sorted(l["box"][2] for l in below)[-max(1, len(below) // 2):])
            width = x1 - x0
            stop = ink.shape[0]
            for l in sorted(lines, key=lambda l: l["box"][1]):
                if l["box"][1] <= hb + lh or l is h:
                    continue
                cx = (l["box"][0] + l["box"][2]) / 2
                tt = NIK.sub("", l["text"]).replace(" ", "")
                if x0 - 0.1 * width <= cx <= x1 + 0.1 * width and len(l["words"]) <= 3 and tt.startswith(stops or ("\0",)):
                    stop = l["box"][1]
                    break
            prof = ink[:, max(0, int(x0)):int(x1)].sum(1)
            top = int(hb + 0.3 * lh)
            y, last_ink, end = top, top, top
            while y < stop:
                if prof[y] > 2:
                    last_ink = end = y
                elif y - last_ink > 2.2 * lh:
                    break
                y += 1
            inside = [l for l in lines if top <= (l["box"][1] + l["box"][3]) / 2 <= end
                      and x0 <= (l["box"][0] + l["box"][2]) / 2 <= x1 and l["box"][2] - l["box"][0] < 1.5 * width]
            if inside:
                x0 = max(x0 - 0.3 * width, min([x0] + [l["box"][0] for l in inside]))
                x1 = min(x1 + 0.3 * width, max([x1] + [l["box"][2] for l in inside]))
            pad = 0.35 * lh
            if end - top < lh:
                continue
            regs.append({"box": [round(v) for v in (x0 - pad, top, x1 + pad, end + pad)], "heading": h["text"], "cont": cont})
        regs.sort(key=lambda r: (r["cont"], -r["box"][2]))
        out[pg["id"]] = [{"box": r["box"], "note": 'under the heading "' + r["heading"].strip() + '"'} for r in regs]
    return out, layer


# ---------------------------------------------------------------- match mode
def ocr_page(pr, pg, model):
    """Tesseract's reading of a whole page (TSV, cached in work/tsv) -> blocks of lines of words with boxes."""
    os.makedirs(os.path.join(pr.work, "tsv"), exist_ok=True)
    out = os.path.join(pr.work, "tsv", pg["id"] + ".tsv")
    tess = pr["engines"]["tess"]
    if not os.path.exists(out):
        r = subprocess.run([tess.get("tesseract", "tesseract"), pg["png"], "stdout", "--tessdata-dir",
                            pr.path(tess["tessdata"]), "-l", model, "--psm", "3", "-c", "tessedit_create_tsv=1"],
                           capture_output=True)
        open(out, "w", encoding="utf8").write(r.stdout.decode("utf8"))
    blocks = {}
    for r in csv.DictReader(open(out, encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["level"] != "5" or not (r.get("text") or "").strip():
            continue
        x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
        ln = blocks.setdefault(int(r["block_num"]), {}).setdefault((int(r["par_num"]), int(r["line_num"])), [])
        ln.append({"t": r["text"], "box": (x, y, x + w, y + h)})
    lines = []
    for b, ls in sorted(blocks.items()):
        for _, ws in sorted(ls.items()):
            lines.append({"words": ws, "box": _box(ws)})
    return lines


def _box(ws):
    return (min(w["box"][0] for w in ws), min(w["box"][1] for w in ws),
            max(w["box"][2] for w in ws), max(w["box"][3] for w in ws))


def line_pieces(lines):
    """Lines read straight across two columns with a narrow gutter are cut where word gaps (or line ends) line up on
    several lines in a row (a river inside one column never has lines ending in it).  -> (pieces, line height)."""
    for l in lines:
        l["words"].sort(key=lambda w: w["box"][0])
    if not lines:
        return [], 20
    lh = statistics.median(l["box"][3] - l["box"][1] for l in lines)
    yc = {i: (l["box"][1] + l["box"][3]) / 2 for i, l in enumerate(lines)}
    elems = []
    for i in sorted(range(len(lines)), key=lambda i: yc[i]):
        ws = lines[i]["words"]
        gaps = [(ws[k]["box"][2], ws[k + 1]["box"][0]) for k in range(len(ws) - 1)]
        widths = [b - a for a, b in gaps if b > a]
        med = statistics.median(widths) if widths else 0
        for k, (a, b) in enumerate(gaps):
            if b - a >= max(4, 0.25 * lh):
                elems.append(("gap", i, k, a, b, (b - a) >= 1.7 * med))
        elems.append(("end", i, -1, lines[i]["box"][0] - 0.4 * lh, lines[i]["box"][0], False))
        elems.append(("end", i, -1, lines[i]["box"][2], lines[i]["box"][2] + 0.4 * lh, False))
    page_w = max(l["box"][2] for l in lines) - min(l["box"][0] for l in lines)
    cuts, used = set(), set()
    elems.sort(key=lambda e: yc[e[1]])
    for s, e in enumerate(elems):
        if s in used:
            continue
        chain, lo, hi, cur_y, lines_in = [s], e[3], e[4], yc[e[1]], {e[1]}
        for t in range(s + 1, len(elems)):
            f = elems[t]
            if yc[f[1]] - cur_y > 2.2 * lh:
                break
            if f[1] in lines_in or yc[f[1]] - cur_y < 0.5 * lh:
                continue
            nlo, nhi = max(lo, f[3]), min(hi, f[4])
            if nhi - nlo >= 2:
                chain.append(t)
                lines_in.add(f[1])
                lo, hi, cur_y = nlo, nhi, yc[f[1]]
        ngap = sum(elems[c][0] == "gap" for c in chain)
        wide = [c for c in chain if elems[c][0] == "gap" and elems[c][5]
                and lines[elems[c][1]]["box"][2] - lines[elems[c][1]]["box"][0] > 0.5 * page_w]
        if (ngap >= 1 and len(chain) - ngap >= 2 and len(chain) >= 4) or len(wide) >= 4:
            for c in chain:
                used.add(c)
                if elems[c][0] == "gap":
                    cuts.add((elems[c][1], elems[c][2]))
    out = []
    for i, l in enumerate(lines):
        cur = []
        for k, w in enumerate(l["words"]):
            cur.append(w)
            if (i, k) in cuts:
                out.append(cur)
                cur = []
        if cur:
            out.append(cur)
    return [{"words": sorted(ws, key=lambda w: -w["box"][2]), "box": _box(ws)} for ws in out], lh


def load_texts(folder):
    """{name: set of word pairs} of every .txt in a folder."""
    out = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        ws = [k for k in (mkey(w) for w in open(f, encoding="utf8").read().split()) if k]
        out[os.path.splitext(os.path.basename(f))[0]] = ngrams(ws)
    return out


def reference_words(pr, ref, pages, auto, layers, edited=None):
    """The reference printing's text (its text layer's words inside its areas): a person's boxes where there are any, else the
    areas as the layout rules make them (the first guess alone can stop in the middle of the text)."""
    from . import rules
    pgs = [g for g in pages if g["printing"] == ref["key"]]
    final = merge({g["id"]: list(auto.get(g["id"], [])) for g in pgs}, edited)
    if rules.settings(pr, ref):
        rules.apply(pr, pgs, final, layers, lambda *x: None, write=False)
    words = []
    for g in pgs:
        for r in final[g["id"]]["regions"]:
            b = r["box"]
            for l in layers.get(g["id"], []):
                if b[0] <= (l["box"][0] + l["box"][2]) / 2 <= b[2] and b[1] <= (l["box"][1] + l["box"][3]) / 2 <= b[3]:
                    words += [w["t"] for w in l["words"]]
    return words


SURE, CHANCE = 75, 60         # (of 100: a line whose letters stand so in the reference is its; one under CHANCE is no better than any line)


def letters_of_file(f):
    """A text file's letters in one string (final letters as plain ones), for letter_scores."""
    return "".join(filter(None, (mkey(w) for w in open(f, encoding="utf8").read().split())))


def letter_scores(us, ref, others, sure=SURE, chance=CHANCE):
    """Each line's letters looked for in the reference text letter by letter (rapidfuzz), which a badly read line still
    passes when hardly a whole word of it was read right.  A line found there, and not better in another text, is the
    text; one found no better than by chance is not."""
    from rapidfuzz import fuzz
    for u in us:
        t = "".join(u["own"])
        if len(t) < 12 or u["big"]:
            continue
        q = fuzz.partial_ratio(t, ref)
        if q < chance:
            u["is"] = False
        elif q >= sure and q > max((fuzz.partial_ratio(t, o) for o in others), default=0):
            u["is"], u["main"] = True, False


def match_areas(pr, p, pages, reference_words, check):
    """Areas of the text on each page: its line pieces that match the reference text better than any other text."""
    a = p["areas"]
    model = a.get("tsv_model", "heb")
    main = load_texts(os.path.dirname(pr.path(a["main_text"]))).get(
        os.path.splitext(os.path.basename(a["main_text"]))[0], set()) if a.get("main_text") else set()
    known = load_texts(pr.path(a["known_texts"])) if a.get("known_texts") else {}
    vbi = ngrams([k for k in (mkey(w) for w in reference_words) if k])
    # the other texts printed on these pages (not those that only quote the text: those match it too)
    strong, both = defaultdict(int), defaultdict(int)
    pieces_of = {}
    for pg in pages:
        segs, lh = line_pieces(ocr_page(pr, pg, model))
        pieces_of[pg["id"]] = (segs, lh)
        for s in segs:
            ws = [k for k in (mkey(w["t"]) for w in s["words"]) if k]
            bi = ngrams(ws) - main
            if len(ws) < 5 or not bi:
                continue
            sc = {n: len(bi & K) / len(bi) for n, K in known.items()}
            if not sc:
                continue
            b = max(sc, key=sc.get)
            if sc[b] >= 0.6:
                strong[b] += 1
                both[b] += len(bi & vbi) / len(bi) >= 0.2
    others = {n: known[n] for n in strong if strong[n] >= 20 and both[n] < strong[n] / 3}
    ref_letters = "".join(k for k in (mkey(w) for w in reference_words) if k)
    beside = [letters_of_file(os.path.join(pr.path(a["known_texts"]), n + ".txt")) for n in others]
    if a.get("main_text"):
        beside.append(letters_of_file(pr.path(a["main_text"])))
    out = {}
    for pg in pages:
        segs, lh = pieces_of[pg["id"]]
        us = []
        for s in segs:
            hs = sorted(w["box"][3] - w["box"][1] for w in s["words"])
            us.append({"own": [k for k in (mkey(w["t"]) for w in s["words"]) if k], "box": s["box"],
                       "h": hs[len(hs) // 2] if hs else 0})
        if not us:
            out[pg["id"]] = []
            check[pg["id"]] = {"pieces": 0}
            continue
        hmed = statistics.median([u["h"] for u in us if len(u["own"]) >= 3] or [1])
        for u in us:
            yc = (u["box"][1] + u["box"][3]) / 2
            nb = []
            for v in us:
                if v is u:
                    continue
                dy = (v["box"][1] + v["box"][3]) / 2 - yc
                ox = min(u["box"][2], v["box"][2]) - max(u["box"][0], v["box"][0])
                if abs(dy) <= 2.6 * lh and ox >= 0.5 * min(u["box"][2] - u["box"][0], v["box"][2] - v["box"][0]):
                    nb.append((abs(dy), v))
            u["nb"] = [v for _, v in sorted(nb, key=lambda x: x[0])[:4]]
        for u in us:
            bi = ngrams(u["own"])
            for v in u["nb"]:
                bi |= ngrams(v["own"])
            wn = bi - main or bi
            u["score"] = len(wn & vbi) / len(wn) if wn else 0.0
            u["other"] = max((len(wn & b) / len(wn) for b in others.values()), default=0.0) if wn else 0.0
            u["big"] = u["h"] >= 1.3 * hmed
            # the main text itself (not much larger in some printings): more of its word pairs are the main text's
            # than the reference's (a commentary quotes the main text only in its opening words)
            u["main"] = bool(main) and len(bi) >= 4 and len(bi & main) / len(bi) >= 0.4 and \
                len(bi & main) > 1.5 * len(bi & vbi)
            u["is"] = not u["big"] and not u["main"] and len(u["own"]) >= 1 and u["score"] >= 0.12 and u["score"] > u["other"]
        letter_scores(us, ref_letters, beside)
        for u in us:
            nb = u["nb"][:2]
            if not u["is"] and not u["big"] and not u["main"] and len(nb) == 2 and all(v["is"] for v in nb) and u["other"] < 0.3:
                u["is2"] = True
        for u in us:
            if u.get("is2"):
                u["is"] = True
            if u["is"] and len(u["own"]) <= 3 and not any(v["is"] for v in u["nb"]):
                u["is"] = False
        cols, tol = [], 1.2 * lh
        for u in sorted((u for u in us if u["is"]), key=lambda u: u["box"][1]):
            best = None
            for c in cols:
                gap = u["box"][1] - c[-1]["box"][3]
                if not -0.6 * lh < gap < 2.5 * lh:
                    continue
                cx0 = statistics.median(x["box"][0] for x in c)
                cx1 = statistics.median(x["box"][2] for x in c)
                right = abs(u["box"][2] - cx1) <= tol
                if right and (abs(u["box"][0] - cx0) <= tol or u["box"][0] > cx0) and (best is None or gap < best[0]):
                    best = (gap, c)
            if best:
                c = best[1]
                # (one line that starts further in is a paragraph's last; two in a row, the column has narrowed: a
                # column of its own - one box over both would cut the wider lines or take in the text beside)
                left = statistics.median(x["box"][0] for x in c)
                if len(c) > 1 and u["box"][0] > left + tol and c[-1]["box"][0] > left + tol and \
                        abs(u["box"][0] - c[-1]["box"][0]) <= tol:
                    cols.append([c.pop(), u])
                else:
                    c.append(u)
            else:
                cols.append([u])
        free = [u for u in us if not u["is"] and not u["big"] and not u["main"] and u["other"] < 0.3]
        for c in cols:
            grew = True
            while grew:
                grew = False
                cx0 = statistics.median(x["box"][0] for x in c)
                cx1 = statistics.median(x["box"][2] for x in c)
                top, bot = min(x["box"][1] for x in c), max(x["box"][3] for x in c)
                for u in free:
                    if u.get("taken"):
                        continue
                    near = -1.5 * lh < u["box"][1] - bot < 1.5 * lh or -1.5 * lh < top - u["box"][3] < 1.5 * lh
                    if near and abs(u["box"][2] - cx1) <= tol and (abs(u["box"][0] - cx0) <= tol or u["box"][0] > cx0):
                        u["taken"] = True
                        c.append(u)
                        grew = True
        # (a paragraph's last line left on its own, now that the column has grown down to it: the column's)
        for d in [d for d in cols if len(d) == 1]:
            u = d[0]["box"]
            for c in cols:
                if c is not d and len(c) > 1 and -0.6 * lh < u[1] - max(x["box"][3] for x in c) < 1.5 * lh and \
                        abs(u[2] - statistics.median(x["box"][2] for x in c)) <= tol and \
                        u[0] > statistics.median(x["box"][0] for x in c) - tol:
                    c.append(d.pop())
                    break
        cols = [c for c in cols if c]
        regs = []
        for c in cols:
            nw = sum(len(u["own"]) for u in c)
            if nw < 8:
                continue
            x0 = statistics.median(u["box"][0] for u in c)
            x1 = statistics.median(u["box"][2] for u in c)
            x0 = min([x0] + [u["box"][0] for u in c if u["box"][0] > x0 - tol])
            x1 = max([x1] + [u["box"][2] for u in c if u["box"][2] < x1 + tol])
            pad = 0.4 * lh
            box = [x0 - pad, min(u["box"][1] for u in c) - pad, x1 + pad, max(u["box"][3] for u in c) + pad]
            regs.append({"box": [round(v) for v in box], "note": f"{nw} words matched the reference text"})
        merged = []
        for r in sorted(regs, key=lambda r: r["box"][1]):
            for m in merged:
                a_, b_ = m["box"], r["box"]
                if abs(a_[0] - b_[0]) < 2 * tol and abs(a_[2] - b_[2]) < tol and -lh < b_[1] - a_[3] < 4 * lh:
                    m["box"] = [min(a_[0], b_[0]), min(a_[1], b_[1]), max(a_[2], b_[2]), max(a_[3], b_[3])]
                    break
            else:
                merged.append(r)
        out[pg["id"]] = merged
        bigs = [u for u in us if len(u["own"]) >= 4]
        check[pg["id"]] = {"pieces": len(bigs), "best_match": round(max((u["score"] for u in bigs), default=0), 2),
                           "pieces_of_other_texts": sum(u["other"] >= 0.3 for u in bigs)}
    return out


# ---------------------------------------------------------------- the user's boxes, columns, outputs
def edited_file(pr):
    """The user's boxes: regions_edited.json in the project folder, else the newest regions_edited*.json in
    Downloads (where the editor's Save puts it)."""
    here = os.path.join(pr.folder, EDITED_NAME + ".json")
    if os.path.exists(here):
        return here
    dl = sorted(glob.glob(os.path.join(os.path.expanduser("~"), "Downloads", EDITED_NAME + "*.json")), key=os.path.getmtime)
    dl = [f for f in dl if json.load(open(f, encoding="utf8")).get("project") in (pr["key"], None)]
    return dl[-1] if dl else None


def shape(r, note=None):
    """A region as kept: its box, its note, and its "poly" (a traced shape, [[x, y], ...] in page pixels) when it has one."""
    out = {"box": [round(v) for v in r["box"]]}
    if note is not None:
        out["note"] = note
    poly = r.get("poly")
    if poly and len(poly) >= 3:
        out["poly"] = [[round(x), round(y)] for x, y in poly]
    if r.get("row"):                       # (one printed row, as its maker measured it: never cut into lines again)
        out["row"] = True
    return out


def merge(auto, edited):
    out = {}
    for pid, regs in auto.items():
        e = (edited or {}).get("pages", {}).get(pid)
        if e is not None and e.get("edited"):
            none = bool(e.get("none_here"))
            # (a box put in the edits file by a program, not drawn by the user, says so in its own "note")
            out[pid] = {"regions": [] if none else [shape(r, r.get("note") or "drawn by hand")
                                                    for r in e.get("regions", [])],
                        "none_here": none, "edited": True}
        else:
            out[pid] = {"regions": regs, "none_here": False, "edited": False}
    return out


def as_last_time(pr, final):
    """Pages whose hand-drawn boxes are the very areas the last run wrote (a save from the review page or the editor
    sends a page's areas as they were shown, already cut into columns): kept as they are, not cut again (cutting the
    cut boxes again can come out otherwise, e.g. a wide strip of lines over a column cut down the middle)."""
    f = os.path.join(pr.folder, "regions.json")
    if not os.path.exists(f):
        return set()
    last = json.load(open(f, encoding="utf8")).get("pages", {})
    same = set()
    for pid, v in final.items():
        was = last.get(pid)
        if v["edited"] and v["regions"] and was and \
                [r["box"] for r in v["regions"]] == [[round(x) for x in r["box"]] for r in was.get("regions", [])]:
            same.add(pid)
    return same


def columns_only(pr, final, keep=()):
    """Each page's areas -> one box per column (columns.py); pages in keep (boxes from an areas file that are columns
    already, in reading order; their hand-drawn boxes too) are left as they are."""
    for pid, f in final.items():
        if not f["regions"] or pid in keep:       # (columns: false: the user's boxes too are used as drawn, in his order)
            continue
        gray = np.array(Image.open(os.path.join(pr.work, "pages", pid + ".png")).convert("L"))
        shapes = [r for r in f["regions"] if r.get("poly")]      # a traced shape is read as drawn: never split or joined
        plain = [r for r in f["regions"] if not r.get("poly")]
        notes = {tuple(r["box"]): r.get("note") for r in plain}
        boxes = sorted(C.final_areas(gray, [r["box"] for r in plain]), key=C.order_key) if plain else []
        f["regions"] = sorted([{"box": b, "note": notes.get(tuple(b)) or "one column"} for b in boxes] + shapes,
                              key=lambda r: C.order_key(r["box"]))


def areas_version(final):
    """A short mark of the areas as written: a change kept in the browser is used only for the same areas."""
    return hashlib.sha1(json.dumps({p: f["regions"] for p, f in sorted(final.items())}, sort_keys=True)
                        .encode()).hexdigest()[:10]


def log_edits(pr, pages, auto, edited, src):
    """Every page the user changed, kept as learning data (learning/region_edits.jsonl), once."""
    learn = os.path.join(pr.folder, "learning")
    os.makedirs(learn, exist_ok=True)
    f = os.path.join(learn, "region_edits.jsonl")
    seen = set()
    if os.path.exists(f):
        for line in open(f, encoding="utf8"):
            try:
                seen.add(json.loads(line)["hash"])
            except Exception:
                pass
    byid = {p["id"]: p for p in pages}
    with open(f, "a", encoding="utf8") as out:
        for pid, e in (edited.get("pages") or {}).items():
            if not e.get("edited") or pid not in byid:
                continue
            p = byid[pid]
            pp = pr.printing(p["printing"])
            rec = {"project": pr["key"], "page": pid, "image": os.path.relpath(p["png"], pr.folder).replace("\\", "/"),
                   "source": p["src"], "kind": pp.get("label", pp["key"]) + (", " + pp["script"] if pp.get("script") else ""),
                   "program_boxes": [r["box"] for r in auto.get(pid, [])],
                   "edited_boxes": [[round(v) for v in r["box"]] for r in e.get("regions", [])],
                   "none_here": bool(e.get("none_here")), "saved": edited.get("saved"),
                   "from_file": os.path.basename(src)}
            h = hashlib.sha1(json.dumps([pid, rec["program_boxes"], rec["edited_boxes"], rec["none_here"]]).encode()).hexdigest()
            if h not in seen:
                rec["hash"] = h
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                seen.add(h)


def thumbs(pr, pages):
    d = os.path.join(pr.work, "thumbs")
    os.makedirs(d, exist_ok=True)
    W0 = pr["thumb_width"]
    info = {}
    for p in pages:
        f = os.path.join(d, p["id"] + ".jpg")
        im = Image.open(p["png"])
        W, H = im.size
        if not os.path.exists(f):
            t = im.convert("L")
            t.thumbnail((W0, int(W0 * H / W) + 1))
            t.save(f, quality=80)
        info[p["id"]] = (W, H)
    return info


def write_outputs(pr, pages, auto, final, sizes):
    json.dump(auto, open(os.path.join(pr.work, "regions_auto.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    json.dump({"about": "The areas read on each page, in pixels of the page pictures in work/pages (left, top, right, "
                        "bottom); pages changed by hand have \"edited\": true.", "pages": final},
              open(os.path.join(pr.folder, "regions.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    data = []
    for p in pages:
        W, H = sizes[p["id"]]
        data.append({"id": p["id"], "label": p["label"], "img": f"{os.path.basename(pr.work)}/thumbs/{p['id']}.jpg",
                     "w": W, "h": H, "regions": [shape(r) for r in final[p["id"]]["regions"]],
                     "auto": [shape(r) for r in auto[p["id"]]],
                     "none_here": final[p["id"]]["none_here"], "edited": final[p["id"]]["edited"],
                     "flags": final[p["id"]].get("flags", [])})
    proj = {"key": pr["key"], "title": pr.get("title", pr["key"]) + " - the areas to read",
            "name": pr.get("name", "the text"), "version": areas_version(final)}
    open(os.path.join(pr.folder, "regions_data.js"), "w", encoding="utf8").write(
        "// written by hebrew_ocr_review (areas) - the pages and their areas, for editor.html\nwindow.PROJECT = "
        + json.dumps(proj, ensure_ascii=False) + ";\nwindow.PAGES = " + json.dumps(data, ensure_ascii=False) + ";\n")
    shutil.copy(os.path.join(HERE, "web", "editor.html"), os.path.join(pr.folder, "editor.html"))
    cards = []
    for d in data:
        k = 260 / d["w"]
        boxes = "".join(f'<div class="b" style="left:{r["box"][0] * k:.0f}px;top:{r["box"][1] * k:.0f}px;'
                        f'width:{(r["box"][2] - r["box"][0]) * k:.0f}px;height:{(r["box"][3] - r["box"][1]) * k:.0f}px"></div>'
                        for r in d["regions"])
        # boxes that break the layout rules (rules.py): dashed, with the rule's number
        boxes += "".join(f'<div class="fl" title="{html.escape(q["why"])}" style="left:{q["box"][0] * k:.0f}px;'
                         f'top:{q["box"][1] * k:.0f}px;width:{(q["box"][2] - q["box"][0]) * k:.0f}px;'
                         f'height:{(q["box"][3] - q["box"][1]) * k:.0f}px">{q["rule"]}</div>' for q in d["flags"])
        tag = " <b>(nothing to read)</b>" if d["none_here"] else (" <b>(edited)</b>" if d["edited"] else "")
        tag += "" if d["regions"] or d["none_here"] else ' <b style="color:#b00">(nothing found)</b>'
        tag += f' <b style="color:#06c">({len(d["flags"])} against the layout rules)</b>' if d["flags"] else ""
        cards.append(f'<div class="c"><div class="p" style="width:260px;height:{d["h"] * k:.0f}px">'
                     f'<img src="{d["img"]}" width="260">{boxes}</div><div>{d["label"]}{tag}</div></div>')
    open(os.path.join(pr.folder, "overview.html"), "w", encoding="utf8").write(
        '<!DOCTYPE html><html><head><meta charset="utf-8"><title>The areas - all pages</title><style>'
        "body{font-family:Arial,sans-serif;margin:16px}.c{display:inline-block;vertical-align:top;margin:6px;"
        "width:262px;font-size:13px}.p{position:relative;border:1px solid #999}.p img{display:block}"
        ".b{position:absolute;border:2px solid #e00;background:rgba(255,0,0,.12)}"
        ".fl{position:absolute;border:2px dashed #06c;color:#06c;font-size:11px;font-weight:bold}</style></head><body>"
        f"<h2>The areas read as {proj['name']}, every page</h2><p>To change them open "
        '<a href="editor.html">editor.html</a>. Blue dashed: a box against the layout rules (its rule\'s number; '
        "work/layout_flags.json says why).</p>" + "".join(cards) + "</body></html>")


def run(pr, pages, log=print):
    """Find, merge and write the areas.  -> (final areas, text layers {page id: lines})."""
    ink_cache = {}

    def ink_of(pg):
        if pg["id"] not in ink_cache:
            ink_cache.clear()
            ink_cache[pg["id"]] = np.array(Image.open(pg["png"]).convert("L")) < 128
        return ink_cache[pg["id"]]

    auto, layers, check = {}, {}, {}
    ef = edited_file(pr)
    edited = json.load(open(ef, encoding="utf8")) if ef else None
    order = sorted(pr["printings"], key=lambda p: p["areas"]["mode"] == "match")   # (a reference is found first)
    for p in order:
        pgs = [g for g in pages if g["printing"] == p["key"]]
        mode = p["areas"]["mode"]
        if mode == "heading":
            got, lay = heading_areas(pr, p, pgs, ink_of)
            auto.update(got)
            layers.update(lay)
        elif mode == "match":
            ref = pr.printing(p["areas"]["reference"])
            words = reference_words(pr, ref, pages, auto, layers, edited)
            if p["areas"].get("reference_text"):
                words += open(pr.path(p["areas"]["reference_text"]), encoding="utf8").read().split()
            auto.update(match_areas(pr, p, pgs, words, check))
        elif mode == "file":
            given = json.load(open(pr.path(p["areas"]["file"]), encoding="utf8"))
            given = given.get("pages", given)
            auto.update({g["id"]: [shape(r, r.get("note", "from the areas file"))
                                   for r in given.get(g["id"], [])] for g in pgs})
        elif mode == "parts":
            from . import parts
            auto.update(parts.find(pr, p, pgs, edited, log))
        else:
            auto.update({g["id"]: [] for g in pgs})
        if p.get("text_layer") and mode != "heading":
            import pypdfium2 as pdfium
            pdf = pdfium.PdfDocument(pr.path(p["pdf"]))
            for g in pgs:
                layers[g["id"]] = page_lines(pdf, g["pdf_page"] - 1, p.get("dpi", 400))
    final = merge(auto, edited)
    keep = {g["id"] for g in pages if pr.printing(g["printing"])["areas"].get("columns") is False}
    keep |= as_last_time(pr, final)
    # "layout_rules" (rules.py): the areas of a Vilna-style page made by its rules (the program's) or checked (drawn
    # by hand); those pages' boxes are used as they are: no columns cut, no snapping
    from . import rules
    ruled = rules.apply(pr, pages, final, layers, log)
    keep |= ruled
    from . import footnotes            # (the printer's footnotes the rules found: read as their own text)
    footnotes.make(pr, layers, log)
    columns_only(pr, final, keep)
    from . import snap                 # ("snap_lines": the boxes grown to whole lines at top and bottom: snap.py)
    snap.apply(pr, pages, final, log, skip=ruled)
    if edited:
        log_edits(pr, pages, auto, edited, ef)
    write_outputs(pr, pages, auto, final, thumbs(pr, pages))
    json.dump({pid: c for pid, c in check.items() if not auto.get(pid)},
              open(os.path.join(pr.work, "pages_with_nothing_found.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    json.dump(layers, open(os.path.join(pr.work, "text_layer.json"), "w", encoding="utf8"), ensure_ascii=False)
    log(f"areas: {sum(len(f['regions']) for f in final.values())} on {len(final)} pages; edits from {ef or '(none)'}")
    return final, layers
