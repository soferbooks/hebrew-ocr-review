"""Layout rules for a page of the Vilna kind (the main text in the middle, the commentaries around it).

Turned on for a printing by "layout_rules" in the project file (below).  The areas found by the program (any mode)
are only the first guess; the page's own layout (layout.py: every line, column and block of the page, read once)
decides the boxes:

1. The middle block is always the main text: it is never read as a commentary - nor a line in the main text's
   letters (larger than the commentary's) over the middle's width, set close to a commentary's line (flagged).
2. A commentary is one continuous area in each column: never broken into separate boxes within one column (a few
   lines the first guess missed inside the column are taken in).
3. It may wrap: down one side, across the bottom, up the other side: read as one text in that order.  A side column
   that runs to its end goes on in the block right under it (wider, across the foot); the pieces are read in the
   order the text runs (a piece that goes on from the page before, at a column's top, first; then right before
   left).
4. Columns side by side (two at the foot) are read each on its own, never across.
5. A commentary is found by its heading ("heading": a word of it, e.g. "שאנץ") and runs until the next heading
   ("stops": words other texts' headings start with, e.g. "עיןמשפט").  A block under another text's heading is
   never this commentary.  The Vilna sets the commentary's heading again at the head of its part on every page (what
   goes on from the page before comes right under it): on a page where the heading was found, a run of boxes that
   neither holds it nor goes on from such a run (below its end, or beside it across the foot) is another text - the
   עין משפט's entries going on down their column - and is not read (flagged).  A full line of three words or more
   across the column is never another text's heading.  A heading's words
   are found on their row, even when set apart ("עין  משפט"), never across a column's gutter.  (The headings' words come from the PDF's text layer, or the page's Tesseract reading in
   work/tsv, when there is one; without words only the program's first guess and the page's shape are used.)
6. Read wide, trim after: every box is made of whole lines of the page (never cutting through one).  A column runs
   from its heading (taken in) to its end as one box; a line inside the column's own width is the column's, whatever
   its letters measure.  A line run across a column's gutter (the main text's last line set close to the column's)
   counts only in the column's width.
   The printer's footnotes are never the commentary: the lines in the page's lower third set apart from the text
   above (a rule over them, or more white than between the column's lines), whose first word is a mark - a letter
   or two and a bracket, "א)" - and the lines under them in their width; and a row across the foot in three short
   pieces or more.  They are kept apart (work/footnote_areas.json) and read as their own text (footnotes.py).
7. A box that breaks rules 1-4 is flagged for a person (work/layout_flags.json, the overview and the editor) and not
   used.  Boxes drawn by hand are kept as drawn, but checked and flagged the same way.

Project file, in a printing (or at the top, for every printing): "layout_rules": {"style": "vilna", "heading": ["שאנץ"], "stops": ["עיןמשפט", ...]}
("heading" and "stops" default to the printing's areas' "heading_key" and "stop_headings", or the anchor's;
"tsv_model": the Tesseract model that reads a page for its headings' words when it has no text layer, default "heb").
Nothing here is about one book.
"""
import csv
import json
import os
import re

import numpy as np
from PIL import Image

from .layout import Page

NIK = re.compile("[\u0591-\u05c7]")
HEB = re.compile("[^א-ת]")
VERSION = 1
DEBUG = False


def letters(s):
    return HEB.sub("", NIK.sub("", s or ""))


def is_hand(r):
    """A box drawn by a person (in the editor, the review page, or a file of boxes he drew)."""
    n = (r.get("note") or "").lower()
    return bool(r.get("hand")) or "drawn by" in n and "program" not in n


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _xov(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


def _yov(a, b):
    return max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _inside(l, box):
    x0, y0, x1, y1 = l["box"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def same_column_loose(a, b):
    """In one column: they overlap sideways by most of the narrower (a heading is narrower than its column)."""
    return _xov(a, b) >= 0.6 * min(a[2] - a[0], b[2] - b[0])


def same_column(a, b):
    """One column (one above the other): they overlap sideways by most of the narrower, of like width."""
    na, nb = a[2] - a[0], b[2] - b[0]
    return _xov(a, b) >= 0.6 * min(na, nb) and min(na, nb) >= 0.6 * max(na, nb)


# ---------------------------------------------------------------- the headings' words
def tsv_words(path):
    out = []
    if not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path, encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r.get("level") == "5" and (r.get("text") or "").strip():
            x, y, w, h = (int(r[k]) for k in ("left", "top", "width", "height"))
            out.append({"t": r["text"], "box": [x, y, x + w, y + h]})
    return out


def page_words(pr, pid, layers):
    """The page's words with their boxes, from two readers: Tesseract's reading of the page picture (work/tsv), and
    the PDF's text layer (whose boxes can be a little off: it was made on another picture).  -> (tsv, layer)."""
    return (tsv_words(os.path.join(pr.work, "tsv", pid + ".tsv")),
            [w for ln in (layers or {}).get(pid) or [] for w in ln.get("words", [])])


def headings_of(P, words, keys, stops):
    """The headings found by either reader (words: (tsv words, text layer words), or one list).  A heading only the
    text layer has must look like one: larger letters than the lines around it, or a line short of its column."""
    if words and isinstance(words, tuple):
        tsv, layer = words
    else:
        tsv, layer = list(words or []), []
    heads = heading_lines(P, tsv, keys, stops) if tsv else {}
    for i, kind in (heading_lines(P, layer, keys, stops) if layer else {}).items():
        if i in heads:
            continue
        l = P.lines[i]
        near = [m["xh"] for m in P.lines if m is not l and m["slot"] == l["slot"]
                and abs(m["box"][1] - l["box"][1]) < 6 * P.lh and m["xh"] > 0]
        big = near and l["xh"] >= 1.15 * float(np.median(near))
        sw = l["slot"][1] - l["slot"][0]
        short = sw > 0 and (l["box"][2] - l["box"][0]) < 0.85 * sw
        if big or short:
            heads[i] = kind
    return heads


def _has(t, k):
    """t holds the heading k: exactly, or (a heading of 8 letters or more) with a letter or two misread."""
    if k in t:
        return True
    if len(k) < 8 or len(t) < len(k) - 2:
        return False
    from rapidfuzz import fuzz
    return fuzz.partial_ratio(k, t) >= 80


def _starts(t, s):
    if t.startswith(s) or s in t[:len(s) + 2]:
        return True
    if len(s) < 6:
        return False
    from rapidfuzz import fuzz
    return fuzz.ratio(s, t[:len(s)]) >= 80


def heading_like(P, l, nwords):
    """Another text's heading is a short line: three words at most, or well short of its column (a full line of text
    that happens to start with like letters is none)."""
    sw = l["slot"][1] - l["slot"][0]
    return nwords <= 3 or (sw > 0 and l["box"][2] - l["box"][0] < 0.8 * sw)


def heading_lines(P, words, keys, stops):
    """{line index: "own" | "stop"}: the lines holding a short row of words (up to 5) whose letters hold the
    commentary's heading word or start with another text's heading.  The rows are made of the readers' words, not
    the page's lines: a heading's words set apart ("עין  משפט") or a heading touching the line under it still make
    one row."""
    keys = [letters(k) for k in keys if letters(k)]
    stops = [letters(s) for s in stops if letters(s)]
    lh = P.lh
    line_of = {}
    for n, w in enumerate(words):
        for l in P.lines:
            if _inside({"box": w["box"]}, l["box"]):
                line_of[n] = l["i"]
                break
    ws = [n for n in line_of]

    parts = [pt for gg in (getattr(P, "long_gutters", None) or []) for pt in gg["parts"]]

    def gutter_between(A, B):
        """A long gutter (the white between columns) between two words of a row: they are of two columns."""
        g0, g1 = (A[2], B[0]) if A[2] <= B[0] else (B[2], A[0])
        y = (max(A[1], B[1]) + min(A[3], B[3])) / 2
        return any(x0 < g1 and x1 > g0 and y0 <= y <= y1 for x0, x1, y0, y1 in parts)

    # rows: words on one row (overlapping in height), at most a line's height apart
    row_of = {n: [n] for n in ws}
    ws.sort(key=lambda n: words[n]["box"][1])
    for ia, a in enumerate(ws):
        for b in ws[ia + 1:]:
            A, B = words[a]["box"], words[b]["box"]
            if B[1] > A[3]:
                break                                # (sorted by top: none further down shares a row)
            if row_of[a] is row_of[b]:
                continue
            if _yov(A, B) >= 0.5 * min(A[3] - A[1], B[3] - B[1]) and max(B[0] - A[2], A[0] - B[2]) <= 1.0 * lh \
                    and not gutter_between(A, B):
                r = row_of[a] + [k for k in row_of[b] if k not in row_of[a]]
                for k in r:
                    row_of[k] = r
    rows = []
    for n in ws:
        if row_of[n] not in rows:
            rows.append(row_of[n])

    def text(r):
        return "".join(letters(words[n]["t"]) for n in sorted(r, key=lambda n: -words[n]["box"][2]))

    def box(r):
        return _union([words[n]["box"] for n in r])

    def short(r):
        """Another text's heading is a short row, alone on its row of the column: three words at most, or well short
        of its column (a row of a full line that happens to start with like letters is none)."""
        l = P.lines[line_of[r[0]]]
        b = box(r)
        s0, s1 = l["slot"]
        rs = set(r)
        for n in ws:
            if n in rs:
                continue
            c = words[n]["box"]
            cx, cy = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
            if s0 <= cx <= s1 and b[1] <= cy <= b[3]:
                return False                         # (other words on its row in the column: part of a line)
        if len(r) >= 3 and s1 - s0 > 0 and b[2] - b[0] >= 0.9 * (s1 - s0):
            return False                             # (three words or more across the whole column: a line of text)
        if len(r) <= 3:
            return True
        return s1 - s0 > 0 and b[2] - b[0] < 0.8 * (s1 - s0)

    out = {}

    def mark(r, kind):
        for n in r:
            out[line_of[n]] = kind

    done = set()
    for r in rows:
        if len(r) > 5:
            continue
        t = text(r)
        if keys and any(_has(t, k) for k in keys):
            mark(r, "own"), done.add(id(r))
        elif stops and any(_starts(t, s) for s in stops) and short(r):
            mark(r, "stop"), done.add(id(r))
    # a heading set on two short rows (הגהות / הב"ח, עין משפט / נר מצוה): the two read together
    for r in rows:
        if id(r) in done or len(r) > 3:
            continue
        a = box(r)
        for v in rows:
            b = box(v)
            if v is r or id(v) in done or len(v) > 3 or not (0 <= b[1] - a[3] <= 0.8 * lh) or _xov(a, b) <= 0:
                continue
            t = text(r) + text(v)
            if keys and any(_has(t, k) for k in keys):
                mark(r + v, "own")
            elif stops and any(_starts(t, s) for s in stops):
                mark(r + v, "stop")
    return out


FOOT_MARK = re.compile(r"^[^\w\s]?\w{1,2}[()]")
ALEF_BET = "אבגדהוזחטיכלמנסעפצקרשת"


def footnote_lines(P, words):
    """The printer's notes at a column's or the page's foot (in the Vilna Shas, under a text - the commentary, the
    mishnah, the ראב"ד - each starting "א)", answering a mark in that text): [{line index} per block of notes].  A
    note starts at a line in the page's lower third, set apart from the line above it (not touching it), whose first
    word is a letter or two and a bracket; it and the lines under it in its width are notes.  At the very foot (no
    line of Hebrew under it) a note's row runs across the page, over the columns' gutters.  A row with no mark is the
    text above it, never a note."""
    if words and isinstance(words, tuple):
        lists = [list(w or []) for w in words]
    else:
        lists = [list(words or [])]
    lh = P.lh
    body = P.body
    low = body[1] + 0.66 * (body[3] - body[1])
    mid = body[1] + 0.33 * (body[3] - body[1])
    out, blocks = set(), []
    heb = re.compile("[א-ת]")
    hebrew = set()                                   # (the lines with Hebrew words: a page's English line is none)
    for o in P.lines:
        ts = [w["t"] for ws in lists for w in ws if _inside({"box": w["box"]}, o["box"])]
        if not ts or any(heb.search(t) for t in ts):
            hebrew.add(o["i"])                       # (a line no reader read: kept as it is)
    letters = []

    def scan(test):
        for l in P.lines:
            b = l["box"]
            # (in the page's lower third; higher up - a column ending at the middle of the page, its notes under it -
            # only under a printed rule)
            if b[1] < mid or l["i"] in out:
                continue
            first = []
            for ws in lists:
                ins = [w for w in ws if _inside({"box": w["box"]}, b)]
                if ins:
                    first.append(max(ins, key=lambda w: w["box"][2]))
            mk = [w for w in first if test(w["t"]) and w["box"][2] >= b[2] - 0.8 * lh]
            if not mk:
                continue
            col = sorted([o for o in P.lines if _xov(o["box"], b) >= 0.5 * min(o["box"][2] - o["box"][0], b[2] - b[0])],
                         key=lambda o: o["box"][1])
            text = [o["box"] for o in col if not o["rule"]]
            gaps = [c[1] - a[3] for a, c in zip(text, text[1:]) if 0 < c[1] - a[1] < 2 * lh]
            usual = float(np.median(gaps)) if gaps else 0.0
            above = [o["box"] for o in col if o is not l and not o["rule"] and o["box"][1] < b[1]
                     and b[1] - o["box"][3] < 3 * lh]
            ruled = False
            if above:
                top = max(a[3] for a in above)
                ruled = any(o["rule"] and top - 2 <= (o["box"][1] + o["box"][3]) / 2 <= b[1] + 2 for o in col)
                # (set apart: a rule over it, or more white above it than between the column's lines - a mishnah's
                # number "ג)" opening a comment inside the text is not)
                if not ruled and b[1] - top - usual < 0.3 * lh:
                    continue
            else:
                ruled = any(o["rule"] and b[1] - 4 * lh <= (o["box"][1] + o["box"][3]) / 2 <= b[1] + 2 for o in col)
            if b[1] < low and not ruled:
                continue
            block = {l["i"]}
            parts = [pt for gg in (getattr(P, "long_gutters", None) or []) for pt in gg["parts"]]
            for o in P.lines:                            # (its row: the line's pieces cut at a word gap, in its column)
                ob = o["box"]
                g0, g1 = (ob[2], b[0]) if ob[2] <= b[0] else (b[2], ob[0])
                cy = (b[1] + b[3]) / 2
                # (a mark standing alone at the line's start may be set a little apart from its note's words)
                room = 1.5 * lh if b[2] - b[0] < 2 * lh else 0.5 * lh
                if _yov(ob, b) >= 0.5 * min(ob[3] - ob[1], b[3] - b[1]) and g1 - g0 <= room and \
                        not any(x0 < g1 + 2 and x1 > g0 - 2 and y0 <= cy <= y1 for x0, x1, y0, y1 in parts):
                    b = _union([b, ob])
            if not any(o["i"] in hebrew and o["box"][1] > b[3] - 0.3 * lh for o in P.lines if o is not l
                       and o["box"][1] > b[1] + 0.5 * lh):
                # (at the very foot: the note's row runs on across the page)
                for o in P.lines:
                    ob = o["box"]
                    if o["i"] in hebrew and _yov(ob, b) >= 0.5 * min(ob[3] - ob[1], b[3] - b[1]):
                        b = _union([b, ob])
            # (the notes go on under it, one line after the other, within its width - the commentary's lines across
            # the foot under them are wider)
            # (the column's own width, from its lines over the notes: a justified note line's last word set far apart,
            # or a full note line under a short first one, is still in it)
            over = [o["box"] for o in col if not o["rule"] and o["box"][3] <= b[1] + 0.3 * lh][-6:]
            left = min(b[0], float(np.median([o[0] for o in over]))) if over else b[0]
            wide = [left, b[1], b[2], b[3]]
            last = b
            for o in sorted(P.lines, key=lambda o: o["box"][1]):
                ob = o["box"]
                if ob[1] >= b[1] - 0.3 * lh and ob[0] >= left - 1.5 * lh and ob[2] <= b[2] + lh \
                        and ob[1] - last[3] <= 1.3 * lh and _xov(ob, wide) > 0:
                    block.add(o["i"])
                    last = [last[0], last[1], last[2], max(last[3], ob[3])]
            # (notes stand under a side column, or in a line or three at the very foot: a block across the middle is
            # another text's paragraphs, one opening with a number)
            bb = _union([P.lines[i]["box"] for i in block])
            under = [o for o in P.lines if o["i"] not in block and o["i"] in hebrew and o["box"][1] > bb[3]
                     and _xov(o["box"], bb) > 0 and o["box"][3] - o["box"][1] >= 0.5 * lh]
            if bb[2] - bb[0] > 0.3 * P.W and (under or bb[3] - bb[1] > 3.5 * lh):
                continue                                 # (wide: only a line or three at the very foot)
            block = {i for i in block if i in hebrew}
            out.update(block)
            blocks.append(block)
            letters.append(mk[0]["t"].lstrip("([")[:1])

    scan(lambda t: bool(FOOT_MARK.match(t)))
    # (the notes' marks run א ב ג ... on a page: a letter missing before the last one found is a mark the readers
    # took its bracket for a letter in - "אן" for "א)" - looked for again, that letter only)
    last = max((ALEF_BET.index(c) for c in letters if c in ALEF_BET), default=-1)
    missing = [c for c in ALEF_BET[:last] if c not in letters]
    if missing:
        scan(lambda t: bool(re.match(r"^[(\[]?([" + "".join(missing) + r"])[)(\]\[<>ןו'׳]$", t)))
    return blocks


# ---------------------------------------------------------------- one page
def check_page(gray, regions, words=(), keys=(), stops=(), P=None, cut_columns=False):
    """-> (the page's areas as they are to be read, [flag], about).  regions: [{"box", "note", ...}] in their order.
    Boxes drawn by hand are kept as drawn (only flagged); the program's are made again from the page's blocks."""
    P = P or Page(gray)
    heads = headings_of(P, words, keys, stops)
    if heads:
        P.reblock(heads)
    lh = P.lh
    blocks = P.blocks
    for b in blocks:
        b["own"] = any(heads.get(l["i"]) == "own" for l in b["lines"])
        b["stop"] = any(heads.get(l["i"]) == "stop" for l in b["lines"])
        b["mid"] = P.in_middle(b["box"]) >= 0.5
    # each text block: what heading stands over it (its own, another text's, or none): the nearest heading above
    # it in its column, or beside its first lines (a page number or a mark set beside the heading starts the block),
    # with no other block of text between
    for b in blocks:
        b["under"] = None
        if b["kind"] != "text":
            continue
        bx = b["box"]
        best = None
        for h in blocks:
            if not (h["own"] or h["stop"]) or h is b:
                continue
            hb = h["box"]
            hw = hb[2] - hb[0]
            if _xov(hb, bx) < 0.5 * min(hw, bx[2] - bx[0]):
                continue
            cy = (hb[1] + hb[3]) / 2
            if not (cy <= bx[1] + 2 * lh and bx[1] - hb[3] <= 3 * lh) or cy > bx[3]:
                continue
            if best is None or hb[3] > best["box"][3]:
                best = h
        if best is not None:
            between = [o for o in blocks if o["kind"] == "text" and o is not b and len(o["lines"]) >= 2
                       and o["box"][1] >= best["box"][3] - 0.3 * lh and o["box"][3] <= bx[1] + 0.3 * lh
                       and _xov(o["box"], bx) >= 0.5 * min(o["box"][2] - o["box"][0], bx[2] - bx[0])]
            if not between:
                b["under"] = "own" if best["own"] else "stop"
    # another text's corner (עין משפט: short entries one under the other, under its heading) goes on down its
    # column: a short block (five lines at most) right under it, in its column, with no heading of its own, is of it
    grew = True
    while grew:
        grew = False
        for b in blocks:
            if b["kind"] != "text" or b["under"] or b["own"] or b["stop"] or len(b["lines"]) > 5:
                continue
            for c in blocks:
                if (c["stop"] or c["under"] == "stop") and c is not b and same_column_loose(c["box"], b["box"]) \
                        and -0.5 * lh <= b["box"][1] - c["box"][3] <= 3 * lh:
                    b["under"] = "stop"
                    grew = True
                    break
    note_blocks = footnote_lines(P, words)
    notes = set().union(*note_blocks) if note_blocks else set()
    low_third = P.body[1] + 0.66 * (P.body[3] - P.body[1])
    flags = []
    hand = [r for r in regions if is_hand(r)]
    plain = [r for r in regions if not is_hand(r) and not r.get("poly")]
    shapes = [r for r in regions if r.get("poly") and not is_hand(r)]

    def flag(box, rule, why, used):
        flags.append({"box": [int(v) for v in box], "rule": rule, "why": why, "used": used})

    # ---- boxes drawn by hand: kept, checked
    if hand:
        gutters = P._narrow_gutters()
        for r in hand:
            box = r["box"]
            if P.in_middle(box) >= 0.5:
                flag(box, 1, "in the middle block (the main text)", True)
            under = [b for b in blocks if b["kind"] == "text" and b["under"] == "stop"
                     and sum(_inside(l, box) for l in b["lines"]) >= max(2, 0.5 * len(b["lines"]))]
            if under:
                if DEBUG:
                    print("rule 5 (hand):", box, [(b["box"], len(b["lines"])) for b in under])
                flag(box, 5, "takes in a block under another text's heading", True)
            # rule 4: two columns side by side in one box: a gutter runs down inside it (not at its edges) for most
            # of its height (not where the boxes are cut into their columns afterwards: cut_columns)
            if not cut_columns and box[3] - box[1] >= 3 * lh:
                for gg in gutters:
                    inside = [q for q in gg["parts"] if q[0] > box[0] + lh and q[1] < box[2] - lh]
                    run = sum(max(0, min(q[3], box[3]) - max(q[2], box[1])) for q in inside)
                    if run >= 0.6 * (box[3] - box[1]):
                        flag(box, 4, "reads across two columns side by side", True)
                        break
        for i, r in enumerate(hand):
            for s in hand[i + 1:]:
                a, b = r["box"], s["box"]
                if same_column(a, b) and _yov(a, b) <= 0:
                    lo, hi = (a, b) if a[1] < b[1] else (b, a)
                    # (two lines or more of text of that column between them, in no box)
                    between = [l for l in P.lines if not l["rule"] and same_column(l["box"], lo)
                               and l["box"][1] >= lo[3] - 0.5 * lh and l["box"][3] <= hi[1] + 0.5 * lh
                               and not any(_inside(l, q["box"]) for q in hand)]
                    if len(between) >= 2:
                        flag(hi, 2, "a second box in the same column, with other text between", True)
        flags += areas_running_into_notes(regions, [P.lines[i]["box"] for i in notes])
        return regions, flags, {"blocks": len(blocks), "middle": P.middle and P.middle["box"], "kept_as_drawn": True,
                                "footnotes": note_blocks_of(P, note_blocks, regions)}

    # ---- the program's boxes: the blocks they cover, then the rules
    def big(b):
        """A block wider than half the page and more than ten lines (or a quarter of the page) tall: the main text,
        whatever the middle was found to be (a commentary going on across the foot is a few lines)."""
        bb = b["box"]
        return bb[2] - bb[0] > 0.5 * P.W and (len(b["lines"]) > 10 or bb[3] - bb[1] > 0.25 * P.H)

    cov = {}
    for b in blocks:
        n = sum(1 for l in b["lines"] if any(_inside(l, r["box"]) for r in plain))
        cov[b["i"]] = n / max(1, len(b["lines"]))
    sel = set()
    for b in blocks:
        if b["kind"] != "text":
            continue
        if b["mid"] or big(b):
            b["mid"] = True
            if cov[b["i"]] > 0:
                flag(b["box"], 1, "in the middle block (the main text): not read", False)
            continue
        if b["under"] == "stop" or b["stop"]:
            if cov[b["i"]] >= 0.35:
                flag(b["box"], 5, "under another text's heading: not read", False)
            continue
        if b["under"] == "own" or cov[b["i"]] >= 0.35:
            sel.add(b["i"])
        elif cov[b["i"]] > 0:
            # a box that takes only a little of a block (of another text): not read, unless that block is
            # part of a column already taken (below)
            pass
    byi = {b["i"]: b for b in blocks}

    banned = set()                       # (blocks left out by rule 2 are never taken again)


    def free(b):
        return b["kind"] == "text" and not b["mid"] and b["under"] != "stop" and not b["stop"] and b["i"] not in sel \
            and b["i"] not in banned

    # pieces of one column split by a river of word gaps (side by side, a narrow gap, one of them narrow; two
    # columns side by side are each about half): taken together
    def narrow_mate(a, b):
        wa, wb = a["box"][2] - a["box"][0], b["box"][2] - b["box"][0]
        gap = max(b["box"][0] - a["box"][2], a["box"][0] - b["box"][2])
        return min(wa, wb) <= 0.4 * (wa + wb) or gap < 0.45 * lh

    def river_mates():
        grew = False
        for i in list(sel):
            a = byi[i]
            for b in blocks:
                if free(b) and _yov(a["box"], b["box"]) >= 0.5 * min(a["box"][3] - a["box"][1], b["box"][3] - b["box"][1]):
                    gap = max(b["box"][0] - a["box"][2], a["box"][0] - b["box"][2])
                    if gap < 0.8 * lh and cov[b["i"]] > 0 and narrow_mate(a, b):
                        sel.add(b["i"])
                        grew = True
        return grew

    while river_mates():
        pass
    # rule 2: within a column, what lies between two taken blocks is taken too (unless it is another text: then the
    # part away from the heading is left out, flagged)
    changed = True
    while changed:
        changed = False
        cols = sorted((byi[i] for i in sel), key=lambda b: b["box"][1])
        for ai, a in enumerate(cols):
            for c in cols[ai + 1:]:
                if not same_column(a["box"], c["box"]) or c["box"][1] < a["box"][3] - 0.5 * lh:
                    continue
                m = P.middle and P.middle["box"]
                if m and _xov(m, a["box"]) > 0 and m[1] < c["box"][1] and m[3] > a["box"][3]:
                    continue                     # (across the top and across the foot, the middle between: a wrap)
                mid = [b for b in blocks if b["i"] not in sel
                       and _xov(b["box"], a["box"]) >= 0.7 * (b["box"][2] - b["box"][0])
                       and b["box"][1] >= a["box"][3] - 0.5 * lh and b["box"][3] <= c["box"][1] + 0.5 * lh]
                other = [b for b in mid if b["stop"] or b["mid"] or b.get("thin") or (b["kind"] == "text" and len(b["lines"]) >= 2
                                                                    and (b["under"] == "stop" or cov[b["i"]] == 0))]
                if other:
                    # two parts of one column with another text between: keep the one under the heading (else the
                    # larger one)
                    def weight(b):
                        return (b["under"] == "own" or b["own"], cov[b["i"]] * len(b["lines"]))
                    drop = a if weight(a) < weight(c) else c
                    if DEBUG:
                        print("rule 2:", a["box"], c["box"], [(o["box"], o["kind"], o["under"], cov[o["i"]]) for o in other])
                    sel.discard(drop["i"])
                    banned.add(drop["i"])
                    flag(drop["box"], 2, "a second part in the same column, with other text between: not read", False)
                    changed = True
                    break
                for b in mid:
                    if free(b):
                        sel.add(b["i"])
                        changed = True
            if changed:
                break
    # rule 5: a commentary runs down its column until the next heading: the block right under a taken one, inside
    # its width, is taken too, unless a rule, a heading or a blank of more than two lines comes between
    def stopper_between(a, b):
        return any(o["kind"] in ("rule", "heading") and o["box"][1] >= a["box"][3] - 0.5 * lh
                   and o["box"][3] <= b["box"][1] + 0.5 * lh and _xov(o["box"], a["box"]) > 0 for o in blocks)
    grew = True
    while grew:
        grew = False
        for i in list(sel):
            a = byi[i]
            for b in blocks:
                if not free(b) or not (-0.6 * lh <= b["box"][1] - a["box"][3] <= 2.2 * lh):
                    continue
                if b["box"][0] < a["box"][0] - 0.5 * lh or b["box"][2] > a["box"][2] + 0.5 * lh:
                    continue
                if stopper_between(a, b):
                    continue
                sel.add(b["i"])
                grew = True
    text_w = float(np.percentile([l["box"][2] for l in P.lines], 98) - np.percentile([l["box"][0] for l in P.lines], 2)) \
        if P.lines else P.W
    # (the text goes on across the foot below the main text: a block on the main text's rows, under the middle, is
    # not that)
    mids = [b for b in blocks if b["kind"] == "text" and b["mid"]]
    mid_x = P.middle["box"] if P.middle else None

    def below_main(b):
        if not mids or not mid_x or _xov(b["box"], mid_x) <= 0:
            return True
        return b["box"][1] >= max(m["box"][3] for m in mids) - 0.5 * lh

    # rule 3: a side column that runs to its end goes on in the block right under it (wider: across the foot)
    grew = True
    while grew:
        grew = False
        for i in sorted(sel, key=lambda i: byi[i]["box"][3]):
            a = byi[i]
            if a["box"][2] - a["box"][0] > 0.3 * text_w:
                continue                         # (only a side column wraps)
            under = [b for b in blocks if free(b) and not big(b) and below_main(b)
                     and -1.2 * lh <= b["box"][1] - a["box"][3] <= 1.8 * lh
                     and _xov(a["box"], b["box"]) >= 0.8 * (a["box"][2] - a["box"][0])
                     and (b["box"][2] - b["box"][0]) >= 1.5 * (a["box"][2] - a["box"][0])]
            # (nothing else of the column under it first)
            rest = [b for b in blocks if b is not a and b["kind"] == "text" and same_column(b["box"], a["box"])
                    and 0 <= b["box"][1] - a["box"][3] <= 1.8 * lh]
            # (one block, or pieces of one strip: each over the others' width)
            one = under and all(_xov(u["box"], v["box"]) >= 0.8 * min(u["box"][2] - u["box"][0], v["box"][2] - v["box"][0])
                                for u in under for v in under)
            if one and not rest:
                for u in under:
                    sel.add(u["i"])
                    u["wrap"] = True
                grew = True
                break
        while river_mates():
            grew = True
    # rule 2: a line of larger letters inside the column (a dibbur's first words, set large) that is no heading of
    # any text by its words, with the column taken above and below it: part of the column
    plainh = [h for h in blocks if h["kind"] == "heading" and not h["own"] and not h["stop"]]

    def near_below(a, b):
        return same_column_loose(a["box"], b["box"]) and -0.5 * lh <= b["box"][1] - a["box"][3] <= 2.2 * lh

    for h in sorted(plainh, key=lambda h: h["box"][1]):
        if h["i"] in sel or not any(near_below(byi[i], h) for i in sel):
            continue
        run, k = [h], h                       # (two lines of large letters one under the other: one run)
        while True:
            nx = [g for g in plainh if g is not k and g not in run and near_below(k, g)]
            if not nx:
                break
            k = min(nx, key=lambda g: g["box"][1])
            run.append(k)
        if any(near_below(run[-1], byi[i]) for i in sel):
            sel.update(g["i"] for g in run)
    # rule 5: the commentary starts at its heading: what stands above its own heading in that column is another
    # text (עין משפט, at the column's top)
    for i in list(sel):
        b = byi[i]
        if b["own"] or b["under"] == "own":
            continue
        if any(h["own"] and h["box"][1] >= b["box"][3] - 0.5 * lh and same_column_loose(h["box"], b["box"])
               for h in blocks):
            sel.discard(i)
            if cov[i] >= 0.35:
                flag(b["box"], 5, "above this text's own heading: another text, not read", False)
    # ---- the pieces: the taken blocks of one column, top to bottom, one box each
    taken = [byi[i] for i in sel]
    if DEBUG:
        print("taken:", [(b["box"], len(b["lines"]), round(cov[b["i"]], 2), b.get("wrap")) for b in taken])
    groups = []
    for b in sorted(taken, key=lambda b: (b["box"][1], -b["box"][2])):
        for g in groups:
            gb = _union([x["box"] for x in g])
            wg, wb = gb[2] - gb[0], b["box"][2] - b["box"][0]
            side = _yov(gb, b["box"]) >= 0.5 * min(gb[3] - gb[1], b["box"][3] - b["box"][1]) and \
                (max(b["box"][0] - gb[2], gb[0] - b["box"][2]) < 0.45 * lh or
                 max(b["box"][0] - gb[2], gb[0] - b["box"][2]) < 0.8 * lh and min(wg, wb) <= 0.4 * (wg + wb))
            down = same_column(gb, b["box"]) and -1.2 * lh <= b["box"][1] - gb[3] <= 3 * lh and \
                min(wg, wb) >= 0.6 * max(wg, wb)          # (a wider block under a column: its wrap, a piece of its own)
            inside = _inter(gb, b["box"]) >= 0.6 * max(1, (b["box"][2] - b["box"][0]) * (b["box"][3] - b["box"][1]))
            tail = len(b["lines"]) <= 2 and -1.2 * lh <= b["box"][1] - gb[3] <= 1.2 * lh and \
                b["box"][0] >= gb[0] - 0.3 * lh and b["box"][2] <= gb[2] + 0.3 * lh
            # (pieces of the strip across the foot, on the same rows: one strip, read as one)
            strip = b.get("wrap") and all(x.get("wrap") for x in g) and \
                _yov(gb, b["box"]) >= 0.5 * min(gb[3] - gb[1], b["box"][3] - b["box"][1])
            if side or down or inside or tail or strip:
                g.append(b)
                break
        else:
            groups.append([b])
    # (rule 1, to be sure: a group whose box would take in the main text is read block by block)
    split = []
    for g in groups:
        if len(g) > 1 and P.in_middle(_union([x["box"] for x in g])) > 0.15:
            # (a block lying inside another stays with it)
            outer = [x for x in g if not any(y is not x and _inter(y["box"], x["box"]) >= 0.6 * max(
                1, (x["box"][2] - x["box"][0]) * (x["box"][3] - x["box"][1])) for y in g)]
            parts = [[x] for x in outer] or [[x] for x in g]
            for x in g:
                if all(x is not q[0] for q in parts):
                    host = max(parts, key=lambda q: _inter(q[0]["box"], x["box"]))
                    host.append(x)
            split += parts
        else:
            split.append(g)
    groups = split
    # rule 1: a line in the main text's letters (larger than the commentary's), over the middle's width: the main
    # text (its last line set close to the column's, read as one), not read
    body = [l["xh"] for b in taken if b["kind"] == "text" for l in b["lines"] if not l["rule"] and l["xh"] > 0]
    body = float(np.median(body)) if body else 0.0
    mbox = P.middle["box"] if P.middle else None
    # (a line inside a taken block's own column - within its width - is the column's, whatever its letters measure)
    col_lines = {l["i"] for b in taken for l in b["lines"]
                 if l["box"][0] >= b["box"][0] - 0.5 * lh and l["box"][2] <= b["box"][2] + 0.5 * lh
                 and b["box"][2] - b["box"][0] < 0.5 * P.W}

    def main_line(l):
        w = l["box"][2] - l["box"][0]
        return bool(body and mbox) and l["xh"] >= 1.25 * body and _xov(l["box"], mbox) >= 0.3 * w \
            and P.in_middle(l["box"]) >= 0.2 \
            and l["i"] not in col_lines \
            and l["box"][3] - l["box"][1] <= 1.5 * lh       # (one line: two touching ones are taller, not larger)

    for l in [l for b in taken for l in b["lines"] if main_line(l)]:
        flag(l["box"], 1, "a line in the main text's letters, over the middle: not read", False)
    for l in [l for b in taken for l in b["lines"] if l["i"] in notes]:
        flag(l["box"], 2, "a footnote (the printer's note at the foot, \"א)\"): read as footnotes, not the commentary", False)
    pieces = []
    for g in groups:
        ls = [l for b in g for l in b["lines"] if not main_line(l) and l["i"] not in notes]
        if not ls:
            continue
        # rule 5: a column starts at its heading: the commentary's own heading right above it is taken in
        gb = _union([l["box"] for l in ls])
        for i, kind in heads.items():
            hb = P.lines[i]["box"]
            if kind == "own" and i not in {l["i"] for l in ls} and same_column_loose(hb, gb) \
                    and hb[1] < gb[1] and gb[1] - hb[3] <= 2 * lh:
                ls.append(P.lines[i])
        box = _union([l["box"] for l in ls])
        pad = int(0.25 * lh)
        mine = {l["i"] for l in ls}
        x0, y0, x1, y1 = box
        X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(P.W, x1 + pad), min(P.H, y1 + pad)
        # (the margin stops short of any other line: the box takes in no piece of a line not its own)
        for o in P.lines:
            if o["i"] in mine:
                continue
            ob = o["box"]
            if _xov(ob, box) > 0:
                if ob[3] <= y0 + 2:
                    Y0 = max(Y0, ob[3] + 1)
                elif ob[1] >= y1 - 2:
                    Y1 = min(Y1, ob[1] - 1)
            if _yov(ob, box) > 0:
                if ob[2] <= x0 + 2:
                    X0 = max(X0, ob[2] + 1)
                elif ob[0] >= x1 - 2:
                    X1 = min(X1, ob[0] - 1)
        box = [min(X0, x0), min(Y0, y0), max(X1, x1), max(Y1, y1)]
        pieces.append({"box": box, "lines": ls, "own": any(b["under"] == "own" or b["own"] for b in g),
                       "wrap": any(b.get("wrap") for b in g)})
    # a scrap: a line or two, much narrower than the text's lines, apart from the rest (what is left of a note
    # under a rule, a catchword): not read
    widths = sorted(l["box"][2] - l["box"][0] for p in pieces for l in p["lines"] if not l["rule"])
    wmed = widths[len(widths) // 2] if widths else 0
    keep = []
    for p in pieces:
        ls = [l for l in p["lines"] if not l["rule"]]
        if len(pieces) > 1 and len(ls) <= 2 and all(l["box"][2] - l["box"][0] < 0.5 * wmed for l in ls):
            flag(p["box"], 2, "a scrap of a line or two apart from the column: not read", False)
            continue
        keep.append(p)
    pieces = keep
    # a side column whose word gaps line up over some lines (a river) is cut there into bits of blocks: it goes on down
    # as long as the next row stands right under it, inside its own width and starting at its edge
    others = {l["i"] for b in blocks if b["stop"] or b["under"] == "stop" or b["mid"] or b["kind"] != "text" for l in b["lines"]}
    others |= set(notes) | {l["i"] for l in P.lines if l["rule"] or l.get("head") or l["i"] in heads}
    for p in pieces:
        bx = p["box"]
        if bx[2] - bx[0] > 0.35 * P.W or len(p["lines"]) < 8:
            continue
        inks = _union([l["box"] for l in p["lines"] if not l["rule"]] or [bx])
        end = inks[3]
        near = [l for l in P.lines if l not in p["lines"] and l["box"][1] > end - 0.8 * lh and _xov(l["box"], inks) > 0]
        near.sort(key=lambda l: l["box"][1])
        while near:
            row = [l for l in near if l["box"][1] < near[0]["box"][1] + 0.6 * lh]
            rb = _union([l["box"] for l in row])
            if rb[1] - end > 0.8 * lh or any(l["i"] in others for l in row) or rb[0] < inks[0] - 0.4 * lh or \
                    rb[2] > inks[2] + 0.4 * lh or rb[2] < inks[2] - 0.6 * lh:
                break
            p["lines"] = p["lines"] + row
            end = max(end, rb[3])
            bx[3] = max(bx[3], end)
            near = [l for l in near if l not in row]
    # pieces that still overlap (the last line of a column and the first of the block under it, set close): parted
    # in the white between their lines
    for a in pieces:
        for b in pieces:
            A, B = a["box"], b["box"]
            if a is b or _xov(A, B) <= 0 or _yov(A, B) <= 0 or A[1] >= B[1]:
                continue
            la = max((l["box"][3] for l in a["lines"] if _xov(l["box"], B) > 0), default=None)
            fb = min((l["box"][1] for l in b["lines"] if _xov(l["box"], A) > 0), default=None)
            if la is None or fb is None:
                continue
            cut = int(round((la + fb) / 2))
            A[3] = max(A[1] + 1, min(A[3], cut))
            B[1] = min(B[3] - 1, max(B[1], cut + 1))
    pieces = [p for p in pieces if p["box"][3] - p["box"][1] >= 0.5 * lh]     # (nothing left of it after parting)
    # (b) a row across the foot in three short pieces or more side by side (two lines or so, not one justified block):
    # not the commentary going on across the foot (the main text's last row; a printer's note there has its mark)
    # (a line set across a column's gutter - the main text's last line run into the column's - is the column's
    # only in the column's own width: cut to it; nothing left beside the column's box, it goes)
    cols = [p for p in pieces if p["box"][2] - p["box"][0] < 0.3 * P.W]
    for p in list(pieces):
        bx = p["box"]
        if len(p["lines"]) > 2 or bx[2] - bx[0] < 0.5 * P.W:
            continue
        for c in cols:
            cb = c["box"]
            if _xov(bx, cb) > 0.8 * (cb[2] - cb[0]) and -1.5 * lh <= bx[1] - cb[3] <= 1.5 * lh:
                flag(bx, 1, "a line run across the column's gutter: only the column's part is read", False)
                cb[3] = max(cb[3], bx[3])
                pieces.remove(p)
                break
    # (b) a row across the foot in three short pieces or more side by side (two lines or so, not one justified block):
    # not the commentary going on across the foot (the main text's last row; a printer's note there has its mark)
    for p in list(pieces):
        if p not in pieces:
            continue
        row = [q for q in pieces if _yov(q["box"], p["box"]) >= 0.5 * min(
            q["box"][3] - q["box"][1], p["box"][3] - p["box"][1]) and q["box"][1] > low_third]
        rb = _union([q["box"] for q in row]) if row else [0, 0, 0, 10 ** 6]
        if len(row) >= 3 and rb[3] - rb[1] <= 3.5 * lh:
            for q in row:
                if q in pieces:
                    flag(q["box"], 2, "a row across the foot in short pieces, with no note's mark: the text above "
                         "it (the main text), not the commentary - not read", False)
                    pieces.remove(q)
    # rule 3: the order the text runs: chains of pieces, each piece followed by the one right under it
    nxt = {}
    for i, a in enumerate(pieces):
        below = [j for j, b in enumerate(pieces) if j != i and -1.2 * lh <= b["box"][1] - a["box"][3] <= 3 * lh
                 and _xov(a["box"], b["box"]) >= 0.5 * min(a["box"][2] - a["box"][0], b["box"][2] - b["box"][0])]
        if below:
            nxt[i] = min(below, key=lambda j: pieces[j]["box"][1])
    has_prev = set(nxt.values())
    chains, used = [], set()
    for i in range(len(pieces)):
        if i in has_prev:
            continue
        ch, k = [], i
        while k is not None and k not in used:      # (a piece under two others is read once, after the first)
            ch.append(k)
            used.add(k)
            k = nxt.get(k)
        chains.append(ch)
    left = set(range(len(pieces))) - {k for ch in chains for k in ch}
    chains += [[k] for k in sorted(left)]
    # a chain that goes on from the page before (at the top of its column, no heading of its own) is read first,
    # then right before left
    def goes_on(p):
        if p["own"]:
            return False
        bx = p["box"]
        return not any(b["kind"] == "text" and b["i"] not in sel and b["box"][3] <= bx[1] + 0.5 * lh
                       and _xov(b["box"], bx) >= 0.5 * min(b["box"][2] - b["box"][0], bx[2] - bx[0])
                       and len(b["lines"]) >= 2 for b in blocks)
    chains.sort(key=lambda ch: (not goes_on(pieces[ch[0]]), -pieces[ch[0]]["box"][2], pieces[ch[0]]["box"][1]))
    # rule 5: the commentary's run on a page starts at its heading (the Vilna sets it again at the head of every
    # page's part: the part that goes on from the page before comes right under it).  On a page where the heading
    # was found, a run of boxes that neither holds it nor goes on from such a run (below its end, or beside it on
    # the foot's row) is another text - the עין משפט's entries going on down their column - and is not read
    # (flagged)
    def follows(p, q):
        a, b = q["box"], p["box"]
        below = -0.5 * lh <= b[1] - a[3] <= 2.5 * lh and _xov(a, b) > 0
        beside = _yov(a, b) >= 0.5 * min(a[3] - a[1], b[3] - b[1]) and max(b[0] - a[2], a[0] - b[2]) <= 2 * lh
        return below or beside

    if any(p["own"] for p in pieces):
        ok = [ch for ch in chains if any(pieces[k]["own"] for k in ch)]
        grew = True
        while grew:
            grew = False
            for ch in chains:
                if ch not in ok and any(follows(pieces[ch[0]], pieces[k]) for d in ok for k in d):
                    ok.append(ch)
                    grew = True
        for ch in [ch for ch in chains if ch not in ok]:
            flag(_union([pieces[k]["box"] for k in ch]), 5, "no heading of the commentary's own, and not going on "
                 "from it: another text, not read", False)
        chains = [ch for ch in chains if ch in ok]
    out = []
    for ch in chains:
        for k in ch:
            p = pieces[k]
            out.append({"box": [int(v) for v in p["box"]],
                        "note": "by the layout rules" + (" (the text goes on across the foot)" if p["wrap"] else "")})
    # a page whose layout came out in many pieces (a poor picture, small letters: its lines broken at word gaps):
    # the program's boxes are kept as they were, and the page is flagged for a person to look at
    unclear = len(out) > max(6, 2 * len(plain) + 1)
    # (or it keeps under half the lines the program's boxes took, not counting those the rules left out for a
    # reason: the main text, another text's heading)
    found = [l for l in P.lines if not l["rule"] and any(_inside(l, r["box"]) for r in plain)
             and not any(l in b["lines"] and (b["mid"] or b["under"] == "stop" or b["stop"]) for b in blocks)]
    kept = [l for l in found if any(_inside(l, r["box"]) for r in out)]
    if len(found) >= 10 and len(kept) < 0.5 * len(found):
        unclear = True
    if not unclear:
        out = foot_columns(gray, out, P)
    if unclear:
        out = [dict(r) for r in plain]
        del flags[:]                                     # (what was said of the pieces no longer holds)
        flag(_union([r["box"] for r in plain]), 2, "the page's layout came out in too many pieces: the program's "
             "boxes are kept as they were - look at them", True)
    out += shapes
    flags += areas_running_into_notes(out, [P.lines[i]["box"] for i in notes])
    about = {"blocks": len(blocks), "middle": P.middle and [int(v) for v in P.middle["box"]],
             "headings": {str(k): v for k, v in heads.items()}, "unclear": unclear,
             "footnotes": note_blocks_of(P, note_blocks, out)}
    return out, flags, about


def foot_columns(gray, areas, P):
    """A strip across the foot set in two columns (white down its middle through all its lines) is read a column at a time,
    never across; and, standing under both side columns, after both of them: right column, left column, then the foot's
    right half and its left."""
    from . import columns as C
    out, last = [], []
    ink = None
    for r in areas:
        b = r["box"]
        if r.get("poly") or b[2] - b[0] < 0.5 * P.W or b[3] - b[1] < 2.5 * P.lh:
            out.append(r)
            continue
        ink = C.ink_of(gray) if ink is None else ink
        parts = C.split_columns(ink, b, P.W)
        if len(parts) < 2:
            out.append(r)
            continue
        # (each half to its own ink's edges)
        parts = [{"box": [int(v) for v in p], "note": "by the layout rules (a column of the foot)"} for p in parts]
        over = [q for q in areas if q is not r and q["box"][3] <= b[1] + P.lh and q["box"][2] - q["box"][0] < 0.35 * P.W
                and b[1] - q["box"][3] <= 3 * P.lh and _xov(q["box"], b) >= 0.6 * (q["box"][2] - q["box"][0])]
        (last if len(over) >= 2 else out).extend(parts)
    return out + last


def areas_running_into_notes(areas, note_lines, least=1):
    """Areas to be read as a commentary that take in lines of the printer's notes below it (a commentary area drawn
    down to the foot of the column, over the notes): [flag] - the area's box, rule 6.  ``areas``: [{"box"}],
    ``note_lines``: the notes' lines' boxes.  A line is in an area when its middle is."""
    out = []
    for r in areas:
        b = r["box"]
        n = sum(b[0] <= (l[0] + l[2]) / 2 <= b[2] and b[1] <= (l[1] + l[3]) / 2 <= b[3] for l in note_lines)
        if n >= least:
            out.append({"box": [int(v) for v in b], "rule": 6, "why": f"the area takes in {n} line(s) of the printer's "
                        "notes under the commentary: it should end at the commentary's last line", "used": True})
    return out


def note_blocks_of(P, blocks, areas):
    """Each block of footnotes: its lines' boxes (top to bottom, right to left on a row) and the text it stands
    under - "commentary" (an area read as the commentary ends right above it), "main text" (the mishnah: a line of
    larger letters right above it) or "another text" (another commentary: the ראב"ד, the רמב"ם ...)."""
    lh = P.lh
    out = []
    for bl in blocks:
        boxes = sorted((P.lines[i]["box"] for i in bl), key=lambda b: (round(b[1] / max(1.0, lh)), -b[2]))
        bb = _union(boxes)
        # (what stands over the notes' first row: a later row may reach wider, under the next column)
        first = _union([b for b in boxes if b[1] <= bb[1] + 0.5 * lh])
        above = [o for o in P.lines if o["i"] not in bl and not o["rule"] and o["box"][3] <= bb[1] + 0.3 * lh
                 and _xov(o["box"], first) > 0 and bb[1] - o["box"][3] < 4 * lh and o["box"][3] - o["box"][1] >= 0.5 * lh]
        under = "another text"
        if above:
            a = max(above, key=lambda o: o["box"][3])
            if any(_inside(a, r["box"]) for r in areas):
                under = "commentary"
            elif a["box"][3] - a["box"][1] >= 1.3 * lh or (a["xh"] and a["xh"] >= 1.3 * float(np.median(
                    [m["xh"] for m in P.lines if m["xh"] > 0]))):
                under = "main text"
        out.append({"lines": [[int(v) for v in b] for b in boxes], "under": under})
    return out


def note_boxes(P, notes):
    """The footnotes' lines, top to bottom (right to left on a row): their boxes."""
    ls = [P.lines[i]["box"] for i in notes]
    return [[int(v) for v in b] for b in sorted(ls, key=lambda b: (round(b[1] / max(1.0, P.lh)), -b[2]))]


# ---------------------------------------------------------------- every page
def settings(pr, p):
    s = p.get("layout_rules") or pr.get("layout_rules")       # (a printing's own, or the whole project's)
    if not s:
        return None
    s = dict(s) if isinstance(s, dict) else {}
    anchor = next((q for q in pr["printings"] if q.get("role") == "anchor"), p)
    a, aa = p.get("areas", {}), anchor.get("areas", {})
    keys = s.get("heading") or a.get("heading_key") or aa.get("heading_key") or []
    s["heading"] = [keys] if isinstance(keys, str) else list(keys)
    s["stops"] = list(s.get("stops") or a.get("stop_headings") or aa.get("stop_headings") or [])
    return s


def apply(pr, pages, final, layers, log=print, write=True):
    """The layout rules on every page of the printings that have them: final's regions made again (the program's)
    or checked (drawn by hand).  -> the page ids whose boxes the rules made (used as they are: no columns cut, no
    snap; boxes drawn by hand go on as before)."""
    done, made, flags_all, notes_all = set(), set(), {}, {}
    for g in pages:
        p = pr.printing(g["printing"])
        s = settings(pr, p)
        if s is None:
            continue
        f = final.get(g["id"])
        if f is None or f.get("none_here"):
            continue
        done.add(g["id"])
        if not f["regions"] and not s["heading"]:
            continue
        gray = np.array(Image.open(g["png"]).convert("L"))
        # the headings' words: the page's Tesseract reading (made once, if the project has Tesseract and the page has
        # no reading yet and no text layer of its own)
        if s["heading"] and not (layers or {}).get(g["id"]) and (pr.get("engines") or {}).get("tess") and \
                not os.path.exists(os.path.join(pr.work, "tsv", g["id"] + ".tsv")):
            from .areas import ocr_page
            ocr_page(pr, g, s.get("tsv_model") or p.get("areas", {}).get("tsv_model") or "heb")
        words = page_words(pr, g["id"], layers)
        regs, flags, about = check_page(gray, f["regions"], words, s["heading"], s["stops"],
                                        cut_columns=p.get("areas", {}).get("columns") is not False)
        if about.get("footnotes"):
            notes_all[g["id"]] = about["footnotes"]
        if not f["regions"] and not regs:
            continue
        f["regions"] = regs
        if not about.get("kept_as_drawn"):
            made.add(g["id"])
        if flags:
            f["flags"] = flags
            flags_all[g["id"]] = flags
        f["layout"] = about
    if not write:
        return made
    json.dump({"about": "Boxes that break the layout rules (rules.py): 'used' false - left out (the program's), "
                        "true - kept (drawn by hand): look at them.", "pages": flags_all},
              open(os.path.join(pr.work, "layout_flags.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    # the printer's footnotes (rule b): areas of their own, read as their own text (footnotes.py)
    json.dump({"about": "The printer's footnotes at the pages' feet (rules.py, rule b): each page's footnote lines, "
                        "top to bottom - a text of their own, never the commentary's.", "pages": notes_all},
              open(os.path.join(pr.work, "footnote_areas.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    if done:
        n = sum(len(v) for v in flags_all.values())
        log(f"layout rules: {len(done)} pages ({len(made)} made by the rules, the rest drawn by hand and checked); "
            f"{n} box(es) flagged on {len(flags_all)} page(s) (work/layout_flags.json)")
    return made
