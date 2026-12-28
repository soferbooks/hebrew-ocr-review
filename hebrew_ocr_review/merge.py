"""Step 3: one text from every printing and every reader, with a confidence for every word.

1. Each line of each printing: its engines' readings (and the PDF's own text layer, when it has one) aligned word by
   word to their ROVER vote.  A source is "<printing key> <engine>" or "<printing key> text layer".
2. The anchor printing's lines, in reading order, give the order of the text.  The other printings' lines, a few at a
   time, are found in it (word pairs, then a word-by-word alignment): each anchor word gets that printing's word read
   there ("" = the printing is there but has no word here; None = no picture of this place in that printing).
3. The base printing's words are the text (when it is not the anchor, its words in its order: a word only the base has
   is a place of its own; a word only the anchor has, in a stretch the base covers, is kept - most are the base's
   readers' misses - except the anchor's own additions in [ ], which are left out).  Where the base has no picture,
   the words come from the fill printings: the voting-only printings ("role": "vote") then only vote between the
   readings a fill or base source gave.
4. The vote: each source weighed by what was learned of it (how honest its own confidence is, what letters it mixes
   up, how often it leaves a word out: learned from the places most sources agree on).  Where the vote is not sure,
   how well each reading fits its sentence (a masked language model, context.py) decides.  A word in doubt is listed
   for the review page.
5. The base printing's own reading: where all its readers agree on a real word that differs from the others' reading,
   is not merely look-alike letters of it, and is a form of the same word, it is kept (another version, not a fault).

Output: work/words.json (every word: its choice, confidence, how it was decided, every source's reading, where it is
on the pages), text.txt, doubts.tsv, doubts_to_check.txt.  Notes in smaller letters (notes.py): each word's letter
size, the notes of the project's notes file marked, text.txt with them between <small> and </small>, notes_found.tsv.
"""
from __future__ import annotations

import difflib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict

from . import notes as N
from . import decide as D
from . import vote as V
from . import patterns as P
from . import page_marks as PM
from .ocr import readings

FINALS = str.maketrans("ךםןףץ", "כמנפצ")
HERE = os.path.dirname(os.path.abspath(__file__))


def loose(w: str) -> str:
    k = V.key(w).translate(FINALS)
    return k.replace("ו", "").replace("י", "") or k


def is_mark(w):
    """A number or cross-reference letter ("ג", "(ד)", "פ\"ב"): not decided by the sentence."""
    return bool(re.fullmatch(r"[\[(]?[א-ת]{1,2}['\"׳]?[\])]?\.?|פ\"[א-ת]", w or ""))


SPACED = {"joined": 0}


def join_spaced(ws):
    """A word set letter-spaced (its letters spread apart to fill a justified line, "ש ע ר"), read as one-letter
    words: two or more one-letter words in a row (no number's mark "'", no stop between them) are one word.  The
    letters' gaps are wider than a word's letters' gaps but each is a letter alone, which no word of the text is two
    or more times in a row.  [(token, extra)] -> the same, joined."""
    out, k = [], 0
    one = lambda t: len(V.key(t)) == 1 and not re.search(r"['\"׳״()\[\]]", t)
    while k < len(ws):
        j = k
        while j < len(ws) and one(ws[j][0]) and (j == k or not re.search(r"[.:,]$", ws[j - 1][0])):
            j += 1
        if j - k >= 2:
            word = "".join(V.key(t) for t, _ in ws[k:j])
            tail = re.search(r"[.:,]+$", ws[j - 1][0])
            ex = ws[k][1]
            boxes = [e[1] for _, e in ws[k:j] if isinstance(e, tuple) and len(e) > 1 and e[1]]
            if isinstance(ex, tuple) and boxes and all(len(b) == 4 for b in boxes):
                confs = [e[0] for _, e in ws[k:j] if e[0] is not None]
                ex = (min(confs) if confs else None, [min(b[0] for b in boxes), min(b[1] for b in boxes),
                                                       max(b[2] for b in boxes), max(b[3] for b in boxes)])
            out.append((word + (tail.group(0) if tail else ""), ex))
            SPACED["joined"] += 1
            k = j
        else:
            out.append(ws[k])
            k += 1
    return out


def engine_words(rd, eng, lid):
    """One engine's reading of a line as [(token, (confidence or None, box in the line or None))], a letter-spaced
    word made one again (join_spaced)."""
    texts, confs = rd[eng]
    cw = confs.get(lid)
    if cw:
        return unglue(join_spaced(V.tokens_with([(w[0], (w[1], w[2] if len(w) > 2 else None)) for w in cw])))
    return unglue(join_spaced([(t, (None, None)) for t in V.tokens(texts.get(lid, ""))]))


GLUED = re.compile(r"^([\[(]?[א-ת]{1,3}['\"׳]?[)(\]]|[\[(][א-ת'\"׳]{2,12}[)\]])([א-ת]{2,}[א-ת'\"׳.:,]*)$")


# (a note's end and the next one's start, printed or read with no space: 'כצ"ל:(ו)בא"ד', '(ג)ד"ה')
AFTER_STOP = re.compile(r"^(.*[א-ת].*?:)(.*[א-ת].*)$")
MARK_FIRST = re.compile(r"^([(\[][א-ת]{1,2}[()\[\]])([א-ת]['\"׳״].*)$")


def unglue(ws):
    """A verse's or page's number and its bracket read joined to the next word ("יח)וקץ", the reader missed the space
    after the bracket): two words, as the other readers have them; the same after a colon in the middle of a word, and
    between a note's letter in brackets and a word with a mark in it.  [(token, extra)] -> the same."""
    out = []
    todo = [(t, x) for t, x in reversed(ws)]
    while todo:
        t, x = todo.pop()
        m = AFTER_STOP.match(t or "")
        if m:
            todo += [(m.group(2), x), (m.group(1), x)]
            continue
        m = GLUED.match(t or "") or MARK_FIRST.match(t or "")
        out += [(m.group(1), x), (m.group(2), x)] if m else [(t, x)]
    return out


def cut_alike(ews, words=None):
    """The readers of one line cut its words alike: where one reads two or three words ("אמרו הוא") and another the same
    letters as one ("אמרוהוא", printed close together), the one is cut the same way - or else the vote sets one of the
    two words against the other's both, and the second word is lost.  Only where as many readers have it cut as have it
    in one, or every piece is a word and the whole is not (one poor reader that cuts a word in two does not cut it for
    all).  ews: [[(token, extra)]] of the readers -> the same."""
    ks = [[V.key(t) for t, _ in e] for e in ews]
    cuts: dict = {}
    for r, k in enumerate(ks):
        for i in range(len(k)):
            for n in (2, 3):
                ps = tuple(k[i:i + n])
                if len(ps) == n and all(len(p) > 1 for p in ps):          # (a letter alone is a stray, not a word)
                    cuts.setdefault("".join(ps), {}).setdefault(ps, set()).add(r)
    out = []
    for r, e in enumerate(ews):
        new = []
        for (t, x), k in zip(e, ks[r]):
            got = {ps: who - {r} for ps, who in cuts.get(k, {}).items() if who - {r}} if len(k) >= 4 else {}
            if got:
                ps = max(got, key=lambda p: (len(got[p]), -len(p)))
                one = sum(k in o for o in ks)
                real = words is not None and not words.real(k) and all(words.real(p) for p in ps)
                if len(got[ps]) >= one or real:
                    at, pieces = 0, []                     # (cut by the letters; marks stay with the letter before them)
                    for p in ps[:-1]:
                        n, j = 0, at
                        while j < len(t) and n < len(p):
                            n += bool(V.key(t[j]))
                            j += 1
                        while j < len(t) and not V.key(t[j]) and t[j] not in "([":
                            j += 1
                        pieces.append(t[at:j])
                        at = j
                    pieces.append(t[at:])
                    if tuple(V.key(p) for p in pieces) == ps:
                        new += [(p, x) for p in pieces]
                        continue
            new.append((t, x))
        out.append(new)
    return out


def region_order(regs, auto):
    """The order of a page's areas: the program's own order (e.g. a column under a plain heading before the
    continued ones); boxes drawn by hand where the program's area they overlap most stood, new ones after; side by
    side, the right one first."""
    def ov(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    idx = []
    for i, r in enumerate(regs):
        best = max(range(len(auto)), key=lambda j: ov(r["box"], auto[j]["box"]), default=None)
        first = best if best is not None and ov(r["box"], auto[best]["box"]) > 0 else len(auto) + 1
        idx.append(((first, r["box"][1], -r["box"][2]), i))
    return [i for _, i in sorted(idx)]


def running_heads(pr):
    """The commentary's heading words ("תוספותשאנץ": "heading" in any printing's "layout_rules"), letters only."""
    out = set()
    for p in [pr] + list(pr["printings"]):
        for h in list((p.get("layout_rules") or {}).get("heading") or []) + list(p.get("running_heads") or []):
            h = re.sub(r"[^א-ת]", "", h)
            if len(h) >= 4:
                out.add(h)
    return out


def is_running_head(vote, heads):
    """A line that is only the commentary's heading, or its heading "continued" (תוספות שאנץ (המשך)): the page's
    running head, not the text.  As read: a letter or two misread still counts."""
    if not heads or not vote or len(vote) > 4:
        return False
    s = re.sub(r"[^א-ת]", "", "".join(vote))
    s = re.sub(r"המשך$|המש$", "", s)
    return any(difflib.SequenceMatcher(None, s, h).ratio() >= 0.8 for h in heads)


def catchwords(lines, regions):
    """The ids of the catchwords: the word at the foot of a page, alone at the left end under the text, that is the next
    page's first word.  By its place only (it may be misread): the page's lowest line, short, ending before the middle of
    the text above it; a line of the text starts at the right, and a title stands in the middle.  A printing's
    "catchwords": true turns this on."""
    by, out = defaultdict(list), set()
    for l in lines:
        by[l["page"]].append(l)
    for pg, ls in by.items():
        low = max(ls, key=lambda l: l["box"][1])
        box = regions[pg]["regions"][low["region"]]["box"]
        x0, _, x1, _ = low["box"]
        if len(ls) >= 3 and x1 < box[0] + 0.5 * (box[2] - box[0]) and x1 - x0 < 0.4 * (box[2] - box[0]):
            out.add(low["id"])
    return out


def printing_lines(pr, p, lines, regions, auto, pages, layers, words):
    """A printing's lines in reading order, each with its vote and every source aligned to it:
    [{**line, 'vote': [words], 'src': {source: [(token, (conf, box)) per vote word]}}]."""
    rd = readings(pr, p["key"])
    byreg = defaultdict(list)
    for l in lines:
        if l["printing"] == p["key"] and not l["big"]:
            byreg[(l["page"], l["region"])].append(l)
    out = []
    heads = running_heads(pr)
    skip = catchwords([l for ls in byreg.values() for l in ls], regions) if p.get("catchwords") else set()
    for pg in (g for g in pages if g["printing"] == p["key"]):
        pid = pg["id"]
        regs = regions[pid]["regions"]
        for ri in region_order(regs, auto.get(pid, [])):
            for l in sorted(byreg[(pid, ri)], key=lambda l: l["box"][1]):
                if l["id"] in skip:
                    continue
                ew = dict(zip(rd, cut_alike([engine_words(rd, e, l["id"]) for e in rd], words)))
                lw = pr.get("line_vote_weights") or {}
                vote = V.rover([[t for t, _ in ew[e]] for e in rd], words, weights=[float(lw.get(e, 1.0)) for e in rd] if lw else None)
                if is_running_head(vote, heads):
                    continue
                src = {f"{p['key']} {e}": V.align_to(vote, ew[e]) for e in rd}
                if p.get("text_layer") and pid in layers:
                    b = l["box"]
                    tl = sorted((w for ln in layers[pid] for w in ln["words"]
                                 if b[0] <= (w["box"][0] + w["box"][2]) / 2 <= b[2]
                                 and b[1] <= (w["box"][1] + w["box"][3]) / 2 <= b[3]), key=lambda w: -w["box"][2])
                    tlx = [t for t, _ in join_spaced(V.tokens_with([(w["t"], None) for w in tl]))]
                    got = [("", (None, None))] * len(vote) if tlx else [(None, (None, None))] * len(vote)
                    for i, j in V.align(vote, tlx):
                        if i is not None and j is not None:
                            got[i] = (tlx[j], (None, None))
                    src[f"{p['key']} text layer"] = [g if g[0] is not None else ("", (None, None)) for g in got] if tlx else []
                    if not tlx:
                        del src[f"{p['key']} text layer"]
                out.append({**l, "vote": vote, "src": src})
    return out


def chunks_of(plines, size=40):
    """A printing's words as chunks of a few lines of one area, to be found in the anchor's text:
    [(word, line, {source: reading})]."""
    out, cur, last = [], [], None
    for l in plines:
        if (l["page"], l["region"]) != last and cur:
            out.append(cur)
            cur = []
        last = (l["page"], l["region"])
        cur += [(w, l, {s: a[i] for s, a in l["src"].items()}) for i, w in enumerate(l["vote"])]
        if len(cur) >= size:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def place(base, chunks):
    """Each anchor word -> the other printing's word read there ("" none there in a stretch it covers, None not
    covered), each anchor word covered once at most.  -> (words, (line, sources) at each, unplaced count,
    {anchor index: the other printing's words before it that the anchor does not have})."""
    bk = [loose(w) for w in base]
    pos = defaultdict(list)
    for j in range(len(bk) - 1):
        pos[(bk[j], bk[j + 1])].append(j)
    ph, at = [None] * len(base), [None] * len(base)
    extra = defaultdict(list)
    covered = [False] * len(base)
    unplaced = 0
    queue = list(chunks)
    while queue:
        ch = queue.pop(0)
        ck = [loose(x[0]) for x in ch]
        hits = [p for bg in zip(ck, ck[1:]) for p in pos.get(bg, ())[:3] if not covered[p]]
        # (a short chunk - a note's last words, a few words on a line of their own - has few bigrams: one hit on a
        # word pair found once in the anchor is enough)
        short = len(ck) <= 10
        if len(hits) < 2 and not (short and len(hits) == 1 and sum(len(pos.get(bg, ())) == 1 for bg in zip(ck, ck[1:])) >= 1):
            unplaced += len(ch)
            continue
        # (the place the hits crowd at: a short chunk's spurious hits - bigrams like "ל ל" found anywhere - must not
        # pull the middle away from the real ones)
        span = len(ck) + 20
        dens = max(hits, key=lambda h: (sum(abs(h - g) <= span for g in hits), -abs(h - statistics.median(hits))))
        c = int(statistics.median([h for h in hits if abs(h - dens) <= span]))
        lo, hi = max(0, c - int(1.5 * len(ck)) - 30), min(len(bk), c + int(1.5 * len(ck)) + 30)
        sm = difflib.SequenceMatcher(None, ck, bk[lo:hi], autojunk=False)
        solid = [m for m in sm.get_matching_blocks() if m.size >= 2]
        if sum(m.size for m in solid) < (2 if short else 3):
            unplaced += len(ch)
            continue
        i0, i1 = solid[0].a, solid[-1].a + solid[-1].size
        j0, j1 = lo + solid[0].b, lo + solid[-1].b + solid[-1].size
        for head, part in ((True, ch[:i0]), (False, ch[i1:])):
            if len(part) >= 4:
                queue.append(part)
            elif part:
                # (one to three words at the chunk's edge, beside the placed stretch: the anchor's uncovered words
                # right there, if as many and each like it, are the same words read differently - "חסר" for
                # "מסר" - placed one by one; any other is left unplaced)
                js = list(range(j0 - len(part), j0)) if head else list(range(j1, j1 + len(part)))
                if js and js[0] >= 0 and js[-1] < len(bk) and not any(covered[j] for j in js) and all(
                        difflib.SequenceMatcher(None, loose(x[0]), bk[j]).ratio() >= 0.5 for x, j in zip(part, js)):
                    for x, j in zip(part, js):
                        covered[j], ph[j], at[j] = True, x[0], x[1:]
                else:
                    unplaced += len(part)
        sub = difflib.SequenceMatcher(None, ck[i0:i1], bk[j0:j1], autojunk=False)
        for tag, a1, a2, b1, b2 in sub.get_opcodes():
            if tag in ("equal", "replace"):
                n = min(a2 - a1, b2 - b1)
                if tag == "replace" and (a2 - a1 >= 6 or b2 - b1 >= 6):
                    if a2 - a1 >= 4:
                        queue.append(ch[i0 + a1:i0 + a2])
                    continue
                for d in range(n):
                    j = j0 + b1 + d
                    if not covered[j]:
                        covered[j] = True
                        ph[j] = ch[i0 + a1 + d][0]
                        at[j] = ch[i0 + a1 + d][1:]
                if a2 - a1 > n:
                    extra[j0 + b1 + n] += ch[i0 + a1 + n:i0 + a2]
                for d in range(n, b2 - b1):
                    j = j0 + b1 + d
                    if not covered[j]:
                        covered[j], ph[j] = True, ""
            elif tag == "delete":
                extra[j0 + b1] += ch[i0 + a1:i0 + a2]
            elif tag == "insert":
                for j in range(j0 + b1, j0 + b2):
                    if not covered[j]:
                        covered[j], ph[j] = True, ""
    return ph, at, unplaced, extra


def is_number_mark(w):
    """A mishnah's number standing alone ("ג", "יד"), as vote.number_mark reads one."""
    return (w or "") in V._NUM


def split_part(part, whole, last):
    """A piece of a word that only the base printing has, as a word of its own, beside the anchor's whole word: the
    end of the word before (last) or the start of the word after.  Its readers read a word with a wide gap in it (a
    line spaced out to its full width) or broken at the line's end as two; it is not a word of the text.  A word said
    twice ("טמא טמא") is not a piece."""
    p, w = loose(part or ""), loose(whole or "")
    if not p or not w or len(p) >= len(w):
        return False
    return w.endswith(p) if last else w.startswith(p)


def bits(key, line, src_at):
    """The sources of one printing at one word -> ({source: (text, conf)}, {where it is})."""
    s, bx = {}, {}
    for name, (t, ex) in src_at.items():
        s[name] = (t, ex[0] if ex else None)
        if ex and ex[1] and key not in bx:
            bx[key] = [line["page"], line["box"][0] + ex[1][0], line["box"][1] + ex[1][1],
                       line["box"][0] + ex[1][2], line["box"][1] + ex[1][3]]
    if key in bx:
        bx[key + " word"] = True
    bx.setdefault(key, [line["page"]] + list(line["box"]))
    bx[key + " line"] = line["id"]
    return s, bx


def main_text(pr):
    """(word keys, word-pair keys) of the main text the commentary is printed with ("main_text" in "decide", or in
    the base printing's areas), or None."""
    f = pr["decide"].get("main_text") or pr.base.get("areas", {}).get("main_text")
    if not f or not os.path.exists(pr.path(f)):
        return None
    ws = [k for k in (loose(w) for w in open(pr.path(f), encoding="utf8").read().split()) if k]
    return set(ws), set(zip(ws, ws[1:]))


# ---------------------------------------------------------------- the sentence
def context_scores(pr, asks, log=print):
    """{place id: {reading: fit}} by a masked language model (context.py, in the Python that has torch); cached in
    work/context_cache.json by the question."""
    cfg = pr.get("context")
    if not cfg or not asks:
        return {}
    cache_f = os.path.join(pr.work, "context_cache.json")
    cache = json.load(open(cache_f, encoding="utf8")) if os.path.exists(cache_f) else {}

    def qkey(a):
        return " ".join(a["left"][-12:]) + " [" + "|".join(a["cands"]) + "] " + " ".join(a["right"][:12])
    todo = [a for a in asks if qkey(a) not in cache]
    if todo:
        inp, out = os.path.join(pr.work, "context_in.json"), os.path.join(pr.work, "context_out.json")
        json.dump(todo, open(inp, "w", encoding="utf8"), ensure_ascii=False)
        # (an old graphics driver sometimes refuses to start, and works a moment later: tried again, then without the card)
        for wait, env in ((0, {}), (15, {}), (30, {"CUDA_VISIBLE_DEVICES": "-1"})):
            time.sleep(wait)
            r = subprocess.run([pr.path(cfg.get("python")) or sys.executable, os.path.join(HERE, "context.py"),
                                pr.path(cfg["model"]), inp, out], capture_output=True, text=True, encoding="utf8",
                               errors="replace", env={**os.environ, **env})
            if not r.returncode or (r.stderr.strip() and "CUDA" not in r.stderr):    # (no word at all: it crashed)
                break
            log("  the graphics card did not answer; trying again" + ("" if wait else " in a moment"))
        if r.returncode:
            raise SystemExit("the sentence scorer failed: " + r.stderr[-1500:])
        log(r.stdout.strip().splitlines()[-1])
        res = json.load(open(out, encoding="utf8"))
        for a in todo:
            cache[qkey(a)] = res[a["id"]]
        json.dump(cache, open(cache_f, "w", encoding="utf8"), ensure_ascii=False)
    return {a["id"]: cache[qkey(a)] for a in asks}


def printing_against(slot, best, word, looks, alone=False):
    """A printing against the chosen word (best: its key) in a way the vote can miss: the word is a letter or two
    while two readers of another printing agree on a longer word there (a piece of a word read as one); or the word
    comes from one printing only (alone: the base has no picture or did not read it) and a reader of another reads
    it with a look-alike letter (זבים / זכים)."""
    by = {}
    for src, (t, _) in slot.items():
        if t:
            by.setdefault(src.split(" ", 1)[0], []).append(V.key(t))
    for ks in by.values():
        if best in ks:
            continue
        top, n = Counter(ks).most_common(1)[0]
        if len(best) <= 2 and n >= 2 and len(top) >= 3:
            return True
        if alone and any(k != best and V.is_lookalike(k, best, looks) for k in ks):
            return True
    return False


PROPOSED_TAKE = 0             # (1: a proposed word may be put in; 0: the place is only asked about - measured, it is safer)
PROPOSED_SURE = 0.97         # (a proposed word no reader saw is taken without a doubt only this sure)
PROPOSED_FLAG = 0.8          # (and is asked about from here)
SENTENCE_ALONE_SURE = 0.9    # (how sure the sentence must be of a word one reader alone saw)


def agreed(s: dict, pv: dict, sure: float) -> bool:
    """Sure without asking the sentence: the weighed vote this sure and three in four of the sources read that word
    (a learned vote alone is too sure where the readers share a fault)."""
    top = max(pv, key=lambda k: pv[k][0])
    return pv[top][0] >= sure and sum(V.key(t) == top for t, _ in s.values()) >= 0.75 * len(s)


def word_place(pr, r):
    """[page, x0, y0, x1, y1]: where a chosen word is on its (anchor) page; the line's box when the word's own is not
    known."""
    w = (r.get("where") or {}).get(pr.anchor["key"])
    return list(w) if w and len(w) == 5 else None


def line_place(lid):
    """[page, x0, y0, x1, y1] from a line id (<page>_<x0>_<y0>_<x1>_<y1>)."""
    parts = (lid or "").rsplit("_", 4)
    try:
        return [parts[0]] + [int(v) for v in parts[1:]] if len(parts) == 5 else None
    except ValueError:
        return None


def _overlap(a, b):
    """How much of the smaller of two boxes the other covers (0-1)."""
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    if ox <= 0 or oy <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ox * oy / small if small > 0 else 0.0


def _near(x, y):
    return difflib.SequenceMatcher(None, V.key(x or ""), V.key(y or "")).ratio()


def find_moved(a, on_page):
    """The word an answer was given on, after its line was cut again (a new id): on the same page, the word whose box
    covers most of the old word's box (or, for an answer kept before boxes were kept, lies in the old line), with the
    same reading as then or near it.  None when no word is there."""
    old_w, old_l = a.get("where"), line_place(a.get("line"))
    best = None
    for r, place in on_page:
        if old_w:
            ov = _overlap(place[1:], old_w[1:])
            if ov < 0.5:
                continue
        elif old_l:
            cy, cx = (place[2] + place[4]) / 2, (place[1] + place[3]) / 2
            if not (old_l[2] <= cy <= old_l[4] and old_l[1] - 5 <= cx <= old_l[3] + 5):
                continue
            ov = 0.5
        else:
            return None
        sim = max(_near(r["vote_choice"], a["vote_choice"]), _near(r.get("word"), a.get("answer")))
        if r["vote_choice"] != a["vote_choice"] and sim < 0.6:
            continue
        score = (r["vote_choice"] == a["vote_choice"], ov + sim)
        if best is None or score > best[0]:
            best = (score, r)
    return best[1] if best else None


def disagreement_doubts(words_out, words=None, log=print):
    """Places a person should see, though the vote was sure: the printings disagree, and the word chosen goes against
    a printing's own confident reading (nearly all its readers, three or more, agree on another word) - when that
    reading is a real word, or the chosen word is a piece of it (letters lost), and the letters that differ are not
    a mix-up that printing makes often in this book (its readers' known fault: ב for כ in one, ח for ה in another).
    Also: words only one printing has, two or more in a row, between words both printings have on the same lines
    (the other printing read the place, and has them not); and a number letter ("כ'") the base printing did not read
    between words it read on one line; two printings' confident readings agreeing against the word chosen; and a
    number ("כ'") read in one printing only (the others have no picture there) whose readers differ.
    -> how many were put in doubt."""
    from collections import Counter

    def mine(r):
        by = {}
        for src, rd in r["readings"].items():
            if "text layer" in src:
                continue
            by.setdefault(src.split(" ", 1)[0], []).append(V.key(rd[0] or ""))
        return by

    def diff(a, b):
        if len(a) != len(b):
            return None
        d = [(x, y) for x, y in zip(a, b) if x != y]
        return d if len(d) == 1 else None

    # each printing's frequent mix-ups in this book: (its letter, the chosen letter) overruled three times or more
    fault = Counter()
    cands = []
    for k, r in enumerate(words_out):
        if r["doubt"] or r["how"] == "settled by hand":
            continue
        best = V.key(r["word"])
        for p, ks in mine(r).items():
            if len(ks) < 3:
                continue
            top, n = Counter(ks).most_common(1)[0]
            if top and top != best and n >= len(ks) - 1:
                d = diff(top, best)
                if d:
                    fault[(p,) + d[0]] += 1
                cands.append((k, p, top, d))
    n = 0
    for k, p, top, d in cands:
        r = words_out[k]
        best = V.key(r["word"])
        piece = len(best) < len(top) and best in top and len(top) - len(best) <= 2
        real = words is not None and words.real(top)
        # (two printings' confident readings agree against the word chosen: a person decides)
        others = [q for q, ks in mine(r).items() if q != p and ks and Counter(ks).most_common(1)[0][0] == top
                  and Counter(ks).most_common(1)[0][1] >= max(2, len(ks) - 1)]
        if (piece or (d and others) or (d and real and fault[(p,) + d[0]] < 3)) and not r["doubt"]:
            r.update(doubt=True, how="in doubt")
            n += 1
    for r in words_out:                          # (a short word, a number, read in one printing only - the
        if r["doubt"] or r["how"] == "settled by hand" or r["from"].startswith(("both", "only")):
            continue                                 # others have no picture there - its readers not all agreeing)
        ks = [k for q in mine(r).values() for k in q if k]
        if re.fullmatch(r"[א-ת]{1,2}['׳\"]", r["word"]) and any(len(k) == len(V.key(r["word"])) and k != V.key(r["word"]) for k in ks):
            r.update(doubt=True, how="in doubt")
            n += 1
    for k in range(1, len(words_out) - 1):
        r = words_out[k]
        if r["doubt"] or r["how"] == "settled by hand" or r["from"].startswith("both"):
            continue
        j = k
        while j < len(words_out) - 1 and words_out[j]["from"] == r["from"]:
            j += 1
        a, b = words_out[k - 1], words_out[j]
        if not (a["from"].startswith("both") and b["from"].startswith("both")):
            continue
        la = {x: v for x, v in a["where"].items() if x.endswith(" line")}
        lb = {x: v for x, v in b["where"].items() if x.endswith(" line")}
        if len([x for x in la if lb.get(x) == la[x]]) < 2:
            continue
        number = j - k == 1 and re.fullmatch(r"[א-ת]['׳]", r["word"])
        if (j - k >= 2 and r["from"].startswith("only in")) or number:
            for x in range(k, j):
                if not words_out[x]["doubt"]:
                    words_out[x].update(doubt=True, how="in doubt")
                    n += 1
    if n:
        log(f"  put in doubt where the printings disagree and the vote went against one's confident reading, or one "
            f"printing has words the other read past: {n}")
    return n


def drop_spaced_letters(words_out, log=print):
    """A word set letter-spaced in one printing ("א מ ר ה") is read there as single letters: a run of one-letter
    words only that printing has, which are the end of the word before them (or the start of the word after),
    is that word again, and is taken out."""
    drop = set()
    n = len(words_out)
    k = 0
    while k < n:
        j = k
        while j < n and len(V.key(words_out[j]["word"])) == 1 and words_out[j]["from"].startswith("only in"):
            j += 1
        if j - k >= 2:
            run = "".join(V.key(words_out[x]["word"]) for x in range(k, j))
            before = V.key(words_out[k - 1]["word"]) if k > 0 else ""
            after = V.key(words_out[j]["word"]) if j < n else ""
            if (before and before.endswith(run)) or (after and after.startswith(run)):
                drop.update(range(k, j))
        k = max(j, k + 1)
    if not drop:
        return words_out
    out = [r for x, r in enumerate(words_out) if x not in drop]
    log(f"  letter-spaced words read again as single letters, taken out: {len(drop)} letters")
    for m, r in enumerate(out):
        r["k"] = m
    return out


def drop_footnote_marks(pr, words_out, log=print):
    """The marks of the printer's footnotes ("א)" in the text: footnotes.py, work/footnote_marks.json) are no words of
    the text: a word of a letter or two standing on a mark's place, in any printing, is taken out."""
    f = os.path.join(pr.work, "footnote_marks.json")
    if not os.path.exists(f):
        return words_out
    marks = json.load(open(f, encoding="utf8")).get("pages", {})
    if not marks:
        return words_out

    def on_mark(r):
        for w in (r.get("where") or {}).values():
            if not (isinstance(w, list) and len(w) == 5):
                continue
            for m in marks.get(w[0], []):
                ix = max(0, min(w[3], m[2]) - max(w[1], m[0])) * max(0, min(w[4], m[3]) - max(w[2], m[1]))
                if ix >= 0.5 * max(1, (w[3] - w[1]) * (w[4] - w[2])):
                    return True
        return False

    out = [r for r in words_out if not (len(V.key(r["word"])) <= 2 and on_mark(r))]
    if len(out) < len(words_out):
        log(f"  footnote marks taken out of the text: {len(words_out) - len(out)}")
        for n, r in enumerate(out):
            r["k"] = n
    return out


def apply_settled(pr, words_out, log=print):
    """The user's answers (review_decisions.json, from review.py apply), each found again by its line and the
    readers' choice there (the word's number may move when the areas change).  A line cut again (a new id: its box
    changed) keeps its answers: each goes to the word at the same place with the same reading or near it
    (find_moved), and is then kept by its new line.  Each answer also keeps the word's place on the page."""
    f = os.path.join(pr.folder, "review_decisions.json")
    if not os.path.exists(f):
        return 0
    doc = json.load(open(f, encoding="utf8"))
    answers = doc.get("answers", [])
    byline, bypage = defaultdict(list), defaultdict(list)
    for r in words_out:
        byline[r["line"]].append(r)
        place = word_place(pr, r)
        if place:
            bypage[place[0]].append((r, place))
    used, moved, changed, trims = 0, 0, False, []
    # (the newest answer last: an older one on the same word, from an earlier review, gives way to it)
    for a in sorted(answers, key=lambda a: a.get("when") or ""):
        # (a comment only - no answer, or one written in Latin letters in the answer's place - is never a word)
        if a.get("answer") is None or re.search(r"[A-Za-z]", a.get("answer") or ""):
            continue
        cands = [r for r in byline.get(a["line"], []) if r["vote_choice"] == a["vote_choice"]]
        if not cands:
            # (the readers now choose the answer itself there - the line read better: the answer stays on that word,
            # not moved to a neighbour)
            ak = V.key(a["answer"])
            same = [r for r in byline.get(a["line"], []) if ak and V.key(r["vote_choice"]) == ak]
            wa = a.get("where")

            def near(r):
                wp = word_place(pr, r)
                if not (wa and wp and wp[0] == wa[0]):
                    return False
                return abs((wp[1] + wp[3]) - (wa[1] + wa[3])) / 2 <= 2 * max(wa[3] - wa[1], wp[3] - wp[1], 20)
            cands = [r for r in same if near(r)] or (same if len(same) == 1 else [])
        if not cands and a.get("where"):
            # (the same line, the word at the very same place on the page, though the readers now choose another
            # reading there - another printing's reading joined the vote: the answer is still the person's)
            cands = [r for r in byline.get(a["line"], []) if word_place(pr, r) == a["where"]]
        if cands:
            r = min(cands, key=lambda r: abs(r["k"] - a["k"]))
        else:
            page = (a.get("where") or line_place(a.get("line")) or [None])[0]
            r = find_moved(a, bypage.get(page, []))
            if r is not None:
                # (moved onto a word beside which the answer stands already - the line now read whole: nothing to do)
                x = words_out.index(r)
                nb = [words_out[y]["word"] for y in (x - 1, x + 1) if 0 <= y < len(words_out)]
                if V.key(a["answer"]) and any(V.key(w) == V.key(a["answer"]) for w in nb) and \
                        V.key(r["word"]) != V.key(a["answer"]):
                    log(f"  an answer whose word is now read whole beside it (line {a['line']}, '{a['vote_choice']}'): "
                        f"not used")
                    continue
            if r is None:
                log(f"  an answer no longer has its place (line {a['line']}, '{a['vote_choice']}'): not used")
                continue
            log(f"  an answer moved with its word: line {a['line']} -> {r['line']} ('{a['vote_choice']}')")
            a.update(line=r["line"], k=r["k"], vote_choice=r["vote_choice"],
                     id=f"{r['line']}|{r['k']}|{r['vote_choice']}")
            moved += 1
            changed = True
        if not a["answer"].strip():
            # (an answer taking a word out where it was written twice - the person kept the other, an answer beside
            # it - where the word is no longer written twice, the other copy gone: the word kept stands here)
            def one_off(u, v):
                u, v = V.key(u or ""), V.key(v or "")
                return bool(u) and (u == v or (len(u) == len(v) >= 3 and sum(p != q for p, q in zip(u, v)) == 1))
            x = words_out.index(r)
            here = [r["vote_choice"]] + [v[0] for v in (r.get("readings") or {}).values() if v and v[0]]
            twin = next((b["answer"].strip() for b in answers if (b.get("answer") or "").strip()
                         and 0 < abs(b.get("k", -9) - a.get("k", -99)) <= 2 and any(one_off(b["answer"], h) for h in here)),
                        None)
            if twin:
                nb = [w for y in (x - 2, x - 1, x + 1, x + 2) if 0 <= y < len(words_out)
                      for w in (words_out[y]["word"], words_out[y]["vote_choice"])]
                if not any(V.key(w) == V.key(twin) for w in nb):
                    log(f"  an answer taking out a word written twice, now written once (line {a['line']}, "
                        f"'{a['vote_choice']}'): the word kept, as answered beside it ('{twin}')")
                    a = {**a, "answer": twin}
        place = word_place(pr, r)
        if place and a.get("where") != place:
            a["where"] = place
            changed = True
        r.update(word=a["answer"].strip(), conf=1.0, how="settled by hand", doubt=False)
        used += 1
        trims.append(r)
    # an answer of several words ("כל בשר", typed where the readers ran two words together) whose last word (or first)
    # is the word after it (before it) as well: that word is not written twice
    pos = {id(r): x for x, r in enumerate(words_out)}
    for r in trims:
        parts = r["word"].split()
        x = pos[id(r)]
        while len(parts) > 1 and x + 1 < len(words_out) and V.key(words_out[x + 1]["word"]) == V.key(parts[-1]) \
                and words_out[x + 1]["how"] != "settled by hand":
            parts.pop()
        while len(parts) > 1 and x > 0 and V.key(words_out[x - 1]["word"]) == V.key(parts[0]) \
                and words_out[x - 1]["how"] != "settled by hand":
            parts.pop(0)
        r["word"] = " ".join(parts)
    if changed:
        json.dump({**doc, "answers": answers}, open(f, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    answers = [a for a in answers if a.get("answer") is not None and not re.search(r"[A-Za-z]", a.get("answer") or "")]
    log(f"answers used: {used} of {len(answers)}" + (f" ({moved} moved with their words to lines cut again)" if moved else ""))
    return used


def write_text(pr, words_out, marked):
    """text.txt: the words, a line for each sentence; the notes between <small> and </small> (notes.py)."""
    open(os.path.join(pr.folder, "text.txt"), "w", encoding="utf8", newline="\n").write(
        re.sub(r"([:.](?:</small>)?) ", "\\1\n", " ".join(N.text_words(words_out, marked))) + "\n")


def notes_again(pr, log=print):
    """Only the notes (after notes.json was changed): words.json's sizes and notes, text.txt, notes_found.tsv."""
    f = os.path.join(pr.work, "words.json")
    W = json.load(open(f, encoding="utf8"))
    if any(w.get("size", "none") == "none" for w in W["words"][:50]):
        N.measure(pr, W["words"], log)
    W["notes"] = N.mark(pr, W["words"], log)
    json.dump(W, open(f, "w", encoding="utf8"), ensure_ascii=False)
    write_text(pr, W["words"], W["notes"])
    runs = N.write_found(pr, W["words"], W["notes"])
    log(f"{len(runs)} runs of smaller letters in notes_found.tsv")
    return W["notes"]


# ---------------------------------------------------------------- a known text as one more vote
def reference_configs(pr):
    """The project's known texts: "reference" ({"file", "weight"}) and/or "references" (a list of them), in that order.
    Each is placed and votes on its own (two editions that agree on a reading add up)."""
    out = []
    if isinstance(pr.get("reference"), dict):
        out.append(pr["reference"])
    out += [c for c in pr.get("references") or [] if isinstance(c, dict)]
    return out


def reference_at(pr, slots, log=print, with_index=False, cfg=None):
    """A known text of the same work (another edition's transcription, "reference" in the project: {"file": a .txt,
    "weight": how many times a reading it agrees with is multiplied, default 2.5}) placed word by word on the text
    -> [its word's letters at each place, or None].  It only votes: it never gives a word no reader read.
    Placed by runs of three words found once in each (kept where they go forward in both), and word by word between
    them; a stretch of more than 300 words with no such run on either side is left without it.
    ``with_index=True`` -> (that list, [the word's place in the known text or None], the known text's words)."""
    cfg = cfg or pr.get("reference") or (pr.get("references") or [None])[0]
    if not cfg or not os.path.exists(pr.path(cfg["file"])):
        return None
    ref = [V.key(t) for t in V.tokens(open(pr.path(cfg["file"]), encoding="utf8").read())]
    ref = [r for r in ref if r]
    ours = []
    for s in slots:
        c = Counter(V.key(t) for t, _ in s.values() if t and V.key(t))
        ours.append(c.most_common(1)[0][0] if c else "")

    def grams(ks):
        d = defaultdict(list)
        for i in range(len(ks) - 2):
            if ks[i] and ks[i + 1] and ks[i + 2]:
                d[(ks[i], ks[i + 1], ks[i + 2])].append(i)
        return d
    ga, gb = grams(ours), grams(ref)
    pairs = sorted((ga[g][0], gb[g][0]) for g in ga if len(ga[g]) == 1 and len(gb.get(g, ())) == 1)
    # the longest chain going forward in both (patience sorting)
    import bisect
    tails, tails_i, prev = [], [], [-1] * len(pairs)
    for n, (_, j) in enumerate(pairs):
        p = bisect.bisect_left(tails, j)
        if p == len(tails):
            tails.append(j), tails_i.append(n)
        else:
            tails[p], tails_i[p] = j, n
        prev[n] = tails_i[p - 1] if p else -1
    chain, n = [], tails_i[-1] if tails_i else -1
    while n >= 0:
        chain.append(pairs[n])
        n = prev[n]
    chain.reverse()
    at = [None] * len(slots)
    idx = [None] * len(slots)
    for (i0, j0), (i1, j1) in zip(chain, chain[1:] + [(None, None)]):
        for d in range(3):
            at[i0 + d] = ref[j0 + d]
            idx[i0 + d] = j0 + d
        if i1 is None:
            break
        a, b = (i0 + 3, i1), (j0 + 3, j1)
        if a[1] - a[0] > 300 or b[1] - b[0] > 300 or a[1] < a[0] or b[1] < b[0]:
            continue
        for x, y in V.align(ours[a[0]:a[1]], ref[b[0]:b[1]]):
            if x is not None and y is not None:
                at[a[0] + x] = ref[b[0] + y]
                idx[a[0] + x] = b[0] + y
    log(f"the reference text ({os.path.basename(cfg['file'])}): placed at {sum(x is not None for x in at)} of "
        f"{len(at)} words")
    return (at, idx, ref) if with_index else at


# ---------------------------------------------------------------- words only a fill printing has
def fill_decisions(pr):
    """"fill_decisions": a JSON file {"keep": [...], "drop": [...]} of {"line": the anchor's line id, "word": the
    word, "n": which of that word on the line (0 = the first), "why": a note}: a person's look at the base printing's
    picture.  -> {(line, word, n): True (the base prints it) or False (it does not)}."""
    f = pr.get("fill_decisions")
    if not f or not os.path.exists(pr.path(f)):
        return {}
    d = json.load(open(pr.path(f), encoding="utf8"))
    out = {}
    for flag, name in ((True, "keep"), (False, "drop")):
        for x in d.get(name, []):
            out[(x["line"], x["word"], int(x.get("n", 0)))] = flag
    return out


def fill_cut_off(pr):
    """"fill_decisions" entries marked "cut_off": the base printing prints the word, but its scan is cut off there, so the
    word is read from the other printing only.  -> {(line, word, n)}."""
    f = pr.get("fill_decisions")
    if not f or not os.path.exists(pr.path(f)):
        return set()
    d = json.load(open(pr.path(f), encoding="utf8"))
    return {(x["line"], x["word"], int(x.get("n", 0))) for x in d.get("keep", []) if x.get("cut_off")}


def base_prints(word, lines, rd, least_engines=2):
    """Does the base printing print ``word``?  Looked for in what its engines read of the lines where the word
    stands (``lines``: the base's lines between the words placed before and after it): a token of nearly its
    letters, two tokens joined ("ד כתיב" for "דכתיב") or its letters inside a run-together token, in
    ``least_engines`` engines.  A word of one or two letters is never found so (a reference letter: a person looks).
    -> True / False / None (too short to tell)."""
    wk = V.key(word).translate(FINALS)
    if len(wk) <= 2:
        return None
    hits = 0
    for eng, (texts, _) in rd.items():
        found = False
        for l in lines:
            toks = [V.key(t).translate(FINALS) for t in V.tokens(texts.get(l["id"], ""))]
            toks = [t for t in toks if t]
            joined = "".join(toks)
            if any(difflib.SequenceMatcher(None, wk, t).ratio() >= 0.8 for t in toks) or \
                    any(difflib.SequenceMatcher(None, wk, a + b).ratio() >= 0.8 for a, b in zip(toks, toks[1:])) or \
                    (len(wk) >= 4 and wk in joined):
                found = True
                break
        hits += found
    return hits >= least_engines


def base_reading(word, lines, rd, least_engines=2, least_ratio=0.75):
    """The base printing's own reading of ``word`` (letters, ' and "): the form that at least ``least_engines`` of its
    engines read at the place (each engine's token most like the word, on ``lines``).
    -> (the form, the line it was read on) or (None, None) when they read it differently from each other."""
    wk = V.key(word).translate(FINALS)
    norm = lambda t: t.replace("\u05f4", '"').replace("\u05f3", "'").replace("\u2019", "'").replace("\u201d", '"')  # noqa: E731
    by_key, line_of_form = defaultdict(Counter), {}
    for eng, (texts, _) in rd.items():
        best, br, bl = None, 0.0, None
        for l in lines:
            for t in V.tokens(texts.get(l["id"], "")):
                r = difflib.SequenceMatcher(None, wk, V.key(t).translate(FINALS)).ratio()
                if r > br:
                    best, br, bl = norm(t), r, l
        if best and br >= least_ratio:
            by_key[V.key(best).translate(FINALS)][best] += 1
            line_of_form.setdefault(best, bl)
    if by_key:
        k, forms = max(by_key.items(), key=lambda kv: sum(kv[1].values()))
        if sum(forms.values()) >= least_engines:
            f = forms.most_common(1)[0][0]
            return f, line_of_form[f]
    return None, None


def hand_added(pr, words_out, blabel, log=print):
    """"fill_decisions" -> "add": words a person read in the base printing's picture that the readers' vote lost
    (the readers all read a word differently, so no word stood there): [{"line": the line id of the word before,
    "after": that word, "n": which of it on the line, "words": [..], "why": ..}] - each put in after that word, as
    "only in <base printing>", settled by hand.  -> words_out (the words' numbers made again)."""
    f = pr.get("fill_decisions")
    if not f or not os.path.exists(pr.path(f)):
        return words_out
    adds = json.load(open(pr.path(f), encoding="utf8")).get("add", [])
    done = 0
    for a in adds:
        n, hit = int(a.get("n", 0)), None
        for x, r in enumerate(words_out):
            if r["line"] == a["line"] and V.key(r["word"]) == V.key(a["after"]):
                if n == 0:
                    hit = x
                    break
                n -= 1
        if hit is None:
            log(f"  a word put in by hand has no place now (line {a['line']}, after '{a['after']}')")
            continue
        base = words_out[hit]
        where = {k: v for k, v in base["where"].items() if k.startswith(pr.base["key"])}
        for i, w in enumerate(a["words"]):
            words_out.insert(hit + 1 + i, {
                "k": 0, "word": w, "conf": 1.0, "how": "settled by hand", "vote_choice": w, "readings": {},
                "options": {w: 1.0}, "where": where, "from": f"only in {blabel} (read from its picture by hand)",
                "doubt": False, "line": base["line"]})
        done += 1
    for i, r in enumerate(words_out):
        r["k"] = i
    if done:
        log(f"  words read by hand from the base printing's picture and put in: {done}")
    return words_out


# ---------------------------------------------------------------- main
def run(pr, pages, log=print):
    V.KEEP_MARKS = bool(pr.get("keep_marks"))
    work = pr.work
    lines = json.load(open(os.path.join(work, "lines.json"), encoding="utf8"))
    regions = json.load(open(os.path.join(pr.folder, "regions.json"), encoding="utf8"))["pages"]
    auto = json.load(open(os.path.join(work, "regions_auto.json"), encoding="utf8"))
    lf = os.path.join(work, "text_layer.json")
    layers = json.load(open(lf, encoding="utf8")) if os.path.exists(lf) else {}
    words = V.WordList(json.load(open(pr.path(pr["word_list"]), encoding="utf8")), threshold=pr.get("word_list_least", 30)) \
        if pr.get("word_list") else None
    dec = pr["decide"]
    SURE, FLAG, FLAG_SENTENCE = dec["sure"], dec["flag"], dec["flag_sentence"]
    anchor, base = pr.anchor, pr.base
    plines = {p["key"]: printing_lines(pr, p, lines, regions, auto, pages, layers, words) for p in pr["printings"]}
    al = plines[anchor["key"]]
    title_line = ""
    if pr.get("drop_title_line") and al and len(al[0]["vote"]) <= 3 and not any(w.endswith((":", ".")) for w in al[0]["vote"]):
        title_line = " ".join(al[0]["vote"])
        al = al[1:]
    A = [(w, l, {s: a[i] for s, a in l["src"].items()}) for l in al for i, w in enumerate(l["vote"])]
    anchor_words = [x[0] for x in A]
    placed = {}
    for p in pr["printings"]:
        if p is not anchor:
            ph, at, unplaced, extra = place(anchor_words, chunks_of(plines[p["key"]]))
            placed[p["key"]] = (ph, at, extra)
            cov = sum(x is not None for x in ph) / max(1, len(ph))
            log(f"{p['key']}: covers {cov:.0%} of the {anchor['key']} text; {unplaced} of its words not placed")
    fills = {p["key"] for p in pr.fills()}
    voters = {p["key"] for p in pr["printings"] if p.get("role") == "vote" or p.get("only_votes")}

    def at_k(k):
        """Every printing's sources at anchor word k (and the boxes)."""
        w, l, s0 = A[k]
        s, bx = bits(anchor["key"], l, s0)
        have = {anchor["key"]: True}
        for key, (ph, at, _) in placed.items():
            if ph[k]:
                s2, bx2 = bits(key, *at[k])
                s.update(s2)
                bx.update(bx2)
            have[key] = ph[k]
        return s, bx, have

    slots, boxes, kinds, line_of, left_out = [], [], [], [], []
    base_key = base["key"]
    # "fill_needs_base": a word only a fill printing has (the anchor's, where the base printing has no word) stays
    # only where the base printing prints it too - its readers read it near there, or a person looked at the picture
    # (fill_decisions); any other is the fill printing's own addition and is left out (``fill_dropped``).
    gate = bool(pr.get("fill_needs_base")) and base is not anchor
    decided = fill_decisions(pr) if gate else {}
    cut_off = fill_cut_off(pr) if gate else set()
    fill_dropped, fill_checked, seen_on_line = [], {}, Counter()
    fill_spelled, fill_unclear = {}, set()
    base_rd = readings(pr, base_key) if gate else {}
    base_pos = {l["id"]: i for i, l in enumerate(plines[base_key])} if gate else {}
    blabel = base.get("label", base_key)
    mt = main_text(pr)
    for k in range(len(A) + 1):
        if base is not anchor:
            run = placed[base_key][2].get(k, [])
            ks = [loose(x[0]) for x in run if loose(x[0])]
            # words only the base has that are the main text (printed beside the commentary, in larger letters,
            # and read with it where its lines touch): left out
            main_like = bool(mt) and len(ks) >= 2 and sum(x in mt[0] for x in ks) >= 0.5 * len(ks) and \
                any(b in mt[1] for b in zip(ks, ks[1:]))
            kept_here = 0
            # (words of a line cut from lines that touched are left out as scraps of the next line's letters -
            # unless they are three words or more: a line of its own that the anchor lacks, kept)
            whole = sum(1 for x in run if x[1].get("cut") and len(loose(x[0]) or "") >= 2) >= 3

            def base_agrees(w0, src):
                """(a word most of the base's readers read alike: no scrap of another line's letters)"""
                k0 = loose(w0) or ""
                rs = [v[0] if isinstance(v, (list, tuple)) else v for v in src.values()]
                like = sum(1 for r in rs if r and difflib.SequenceMatcher(None, loose(r) or "", k0).ratio() >= 0.75)
                return len(k0) >= 2 and like >= max(3, len(rs) // 2 + 1)
            for i, (w0, l, src) in enumerate(run):
                def one_off(a, b):
                    """(the same word, or one letter misread: a word of 3 letters or more)"""
                    a, b = V.key(a or ""), V.key(b or "")
                    return bool(a) and (a == b or (len(a) == len(b) >= 3 and sum(x != y for x, y in zip(a, b)) == 1))
                dup = any(0 <= kk < len(A) and one_off(A[kk][0], w0) for kk in (k - 1, k))
                # (a word only the base has, the same as the anchor's word beside it or a letter off: read twice)
                if main_like or dup or (l.get("cut") and not whole and not base_agrees(w0, src)) or \
                        (i == 0 and k > 0 and split_part(w0, A[k - 1][0], last=True)) or \
                        (i == len(run) - 1 and k < len(A) and split_part(w0, A[k][0], last=False)):
                    left_out.append((len(slots), w0))
                    continue
                s, bx = bits(base_key, l, src)
                slots.append(s), boxes.append(bx), kinds.append(f"only in {blabel}"), line_of.append(l["id"])
                kept_here += 1
            # a comment's number mark ("יד" after a comment's last word) that only a voting printing has, where the
            # base has no word: kept (a mark's small letters are often missed, and the comment goes to its mishnah)
            if not kept_here and 0 < k < len(A) and (A[k - 1][0] or "").endswith(":"):
                for vk in voters:
                    vrun = placed[vk][2].get(k, []) if vk in placed else []
                    if len(vrun) == 1 and is_number_mark(vrun[0][0]):
                        w0, l, src = vrun[0]
                        s, bx = bits(vk, l, src)
                        vlab = pr.printing(vk).get("label", vk)
                        slots.append(s), boxes.append(bx), kinds.append(f"only in {vlab}"), line_of.append(l["id"])
                        break
        if k == len(A):
            break
        s, bx, have = at_k(k)
        if base is anchor:
            kind = "the base printing"
        else:
            hb = have.get(base_key)
            near = [x[0] for kk in (k, k + 1) for x in placed[base_key][2].get(kk, [])] if base is not anchor else []
            if hb == "" and dec.get("drop_bracketed_where_base_lacks", True) and \
                    re.fullmatch(r"\[[^\]]*\]?[:.]?|[^\[]*\][:.]?", A[k][0] or "") and not is_mark(A[k][0]) and \
                    not any(difflib.SequenceMatcher(None, loose(A[k][0]), loose(x)).ratio() >= 0.7 for x in near):
                left_out.append((len(slots), A[k][0]))
                continue
            if hb:
                kind = "both printings"
            else:
                filler = next((f for f in fills if f == anchor["key"] or have.get(f)), None)
                flab = pr.printing(filler).get("label", filler) if filler else "the other printings"
                kind = (f"from {flab} ({blabel} has no picture here)" if hb is None
                        else f"from {flab} (not read in {blabel} here)")
                if gate:
                    lid, wd = A[k][1]["id"], A[k][0]
                    nth = seen_on_line[(lid, wd)]
                    seen_on_line[(lid, wd)] += 1
                    bat = placed[base_key][1]
                    p_l = next((bat[j][0] for j in range(k - 1, max(-1, k - 60), -1) if bat[j]), None)
                    n_l = next((bat[j][0] for j in range(k + 1, min(len(A), k + 60)) if bat[j]), None)
                    ends = sorted(base_pos[l["id"]] for l in (p_l, n_l) if l and l["id"] in base_pos)
                    around = plines[base_key][max(0, ends[0] - (1 if len(ends) == 2 else 2)):
                                              (ends[-1] + (2 if len(ends) == 2 else 3))][:7] if ends else []
                    got = decided.get((lid, wd, nth))
                    how_ = ("kept by ruling: the base printing's scan is cut off here" if (lid, wd, nth) in cut_off
                            else "a person looked at the picture") if got is not None else None
                    if got is None:
                        got = base_prints(wd, around, base_rd)
                        how_ = "its readers read it there" if got else None
                    if not got:
                        left_out.append((len(slots), wd))
                        fill_dropped.append({"word": wd, "line": lid, "n": nth, "where": list(A[k][1]["box"]),
                                             "page": A[k][1]["page"], "base_pages": sorted({l["page"] for l in around}),
                                             "unsure": got is None})
                        continue
                    fill_checked[len(slots)] = how_
                    wide = plines[base_key][max(0, ends[0] - 7):(ends[-1] + 8)] if ends else []
                    spelled, sl = (None, None) if (lid, wd, nth) in cut_off else base_reading(wd, wide, base_rd)
                    if (lid, wd, nth) in cut_off:
                        pass                       # (its scan is cut off there: read from the other printing only)
                    elif spelled:
                        fill_spelled[len(slots)] = (spelled, sl)
                    else:
                        fill_unclear.add(len(slots))
        slots.append(s), boxes.append(bx), kinds.append(kind), line_of.append(A[k][1]["id"])
    KIND = Counter(kinds)
    if fill_dropped:
        log(f"words only {anchor.get('label', anchor['key'])} has, left out (the base printing does not print them, or "
            f"nobody has seen that it does): {len(fill_dropped)}")
    log("where each word comes from: " + ", ".join(f"{k} {v}" for k, v in KIND.most_common())
        + (f"; left out (the anchor's additions in [ ], the main text beside): {len(left_out)}" if left_out else ""))
    weights, winners = V.source_weights(slots)
    looks = V.learn_lookalikes(slots, winners)
    looks_base = V.learn_lookalikes([{a: b for a, b in s.items() if a.startswith(base_key + " ")} for s in slots],
                                    winners, least=15)
    log("look-alike letters the readers mix up: " + " ".join("/".join(sorted(p)) for p in sorted(looks, key=sorted)))
    model = V.learn_engines(slots, winners)
    if pr.get("fix_table") and os.path.exists(pr.path(pr["fix_table"])):
        D.add_fixes(model, json.load(open(pr.path(pr["fix_table"]), encoding="utf8"))["readers"])
    for src, st in V.strengths(model).items():
        log(f"  {src}: right {st['right']:.0%}; when sure: {st['right_when_sure']}; leaves out {st['leaves_out']:.1%}; "
            + "; ".join(st["mixes_up"][:4]))
    pvs, disputed = [], set()
    refs = [(reference_at(pr, slots, log, cfg=c), float(c.get("weight", 2.5))) for c in reference_configs(pr)]
    refs = [(a, w) for a, w in refs if a]
    ref_at = bool(refs)
    ref_changed = 0
    for k, s in enumerate(slots):
        pv = V.vote_learned(s, model, temper=dec["temper"])
        # where the base printing read nothing, the words come from the fill printings: a voting-only printing then
        # chooses only between what they read (where the base read something, every printing votes on it)
        base_read = any(src.split(" ", 1)[0] == base_key and t for src, (t, _) in s.items())
        # (a fill printing's readers that read nothing there count too: a speck one reader took for letters, where
        # the others read nothing, is not a word)
        own = set() if base_read else {V.key(t) for src, (t, _) in s.items()
                                       if src.split(" ", 1)[0] in fills and t is not None}
        vv = Counter(V.key(t) for src, (t, _) in s.items() if src.split(" ", 1)[0] in voters and t)
        vtop, vn = (vv.most_common(1)[0] if vv else ("", 0))
        if own and vtop and vtop not in own and vn >= 3 and vn >= 0.75 * sum(vv.values()):
            disputed.add(len(pvs))   # the voting printings agree on another word: all vote, and a person checks
            own = set()
        if voters and own and any(kk not in own for kk in pv):
            kept = {kk: v for kk, v in pv.items() if kk in own}
            if kept:
                tot = sum(v[0] for v in kept.values()) or 1.0
                pv = {kk: (v[0] / tot, v[1]) for kk, v in kept.items()}
        top0 = max(pv, key=lambda kk: pv[kk][0]) if pv else None
        for at_, ref_w in refs:
            if at_[k] and at_[k] in pv and len(pv) > 1:
                pv = {kk: (p * (ref_w if kk == at_[k] else 1.0), f) for kk, (p, f) in pv.items()}
                tot = sum(p for p, _ in pv.values()) or 1.0
                pv = {kk: (p / tot, f) for kk, (p, f) in pv.items()}
        if refs and pv and max(pv, key=lambda kk: pv[kk][0]) != top0:
            ref_changed += 1
        pvs.append(pv)
    if ref_at:
        log(f"  the reference text changed the vote's first choice at {ref_changed} words")
    # a word hardly ever found, a look-alike letter away from a common one: the common one is a choice too, and the
    # sentence decides (V.propose)
    proposed = {}
    for k, pv in enumerate(pvs):
        if not pv or words is None:
            continue
        for kk in sorted(pv, key=lambda x: -pv[x][0])[:2]:
            for f in V.propose(pv[kk][1], words, looks | V.LOOK_ALIKE):
                if V.key(f) not in pv:
                    proposed.setdefault(k, {})[V.key(f)] = f
        if k in proposed:
            pvs[k] = {**pv, **{kk: (V.PROPOSE_CHANCE, f) for kk, f in list(proposed[k].items())[:3]}}
    if proposed:
        log(f"  common words offered beside a word hardly ever found: {len(proposed)} places")
    first = [pv[max(pv, key=lambda k: pv[k][0])][1] if pv else "" for pv in pvs]
    asks = []
    for k, pv in enumerate(pvs):
        if not pv or (agreed(slots[k], pv, SURE) and k not in proposed):
            continue
        cands = [f for kk, (p, f) in sorted(pv.items(), key=lambda x: -x[1][0])[:5 if k in proposed else 4] if p >= 0.02 and f]
        if not cands or all(len(V.key(f)) <= 1 for f in cands):
            continue
        asks.append({"id": str(k), "left": [w for w in first[max(0, k - 30):k] if w][-30:],
                     "right": [w for w in first[k + 1:k + 31] if w][:30], "cands": cands})
    ctx = context_scores(pr, asks, log)
    words_out, HOW = [], Counter()
    for k, pv in enumerate(pvs):
        if not pv:
            continue
        c = ctx.get(str(k))
        cand_keys = sorted(pv, key=lambda x: -pv[x][0])
        prop = proposed.get(k, {})
        hint = {}                               # (the chance of the proposed words, for the question alone)
        if prop and not PROPOSED_TAKE:
            full, seen = pv, Counter(V.key(t) for t, _ in slots[k].values())
            pv = {kk: x for kk, x in full.items() if kk not in prop}
            if c is not None:
                probs = V.combine(full, {V.key(f): v for f, v in c.items()}, words, True, seen)
                hint = {kk: probs[kk] for kk in prop if kk in probs}
                c = None if agreed(slots[k], pv, SURE) else {f: v for f, v in c.items() if V.key(f) not in prop} or None
            cand_keys, forms, prop = sorted(pv, key=lambda x: -pv[x][0]), prop, {}
        look = bool(prop) or len(cand_keys) >= 2 and V.is_lookalike(pv[cand_keys[0]][1], pv[cand_keys[1]][1], looks)
        if c is None:
            probs = {kk: p for kk, (p, _) in pv.items()}
            if max(probs.values()) < SURE:
                probs = V.combine(pv, None, words, look)
        else:
            sup = Counter(V.key(t) for t, _ in slots[k].values())
            probs = V.combine(pv, {V.key(f): v for f, v in c.items()}, words, look, sup)
        best = max(probs, key=probs.get)
        if not best:                            # (a small mark in brackets only one reader saw: kept, in doubt)
            alone = next((kk for kk in pv if kk and V.whole_mark(pv[kk][1])), None)
            if alone:
                best, probs = alone, {**probs, alone: min(probs.get(alone, 0.0), FLAG - 0.01)}
        w, conf = pv[best][1], probs[best]
        nsup = sum(V.key(t) == best for t, _ in slots[k].values())
        if best != cand_keys[0] and words and words.real(cand_keys[0]) and nsup < 2:
            conf = min(conf, FLAG - 0.01)       # one source's reading in place of a real word the others read
        if best != cand_keys[0] and not V.is_lookalike(pv[best][1], pv[cand_keys[0]][1], looks) and conf < SURE:
            conf = min(conf, FLAG - 0.01)       # the sentence putting a whole other word: only when very sure
        olds = [V.key(t) for src, (t, _) in slots[k].items() if src.startswith(base_key + " ") and src != base_key + " text layer"]
        girsa = False
        if base is not anchor and len(olds) >= 2 and len(set(olds)) == 1 and olds[0] and olds[0] != best \
                and (words is None or words.real(olds[0])):
            oth = Counter(V.key(t) for src, (t, _) in slots[k].items() if not src.startswith(base_key + " ") and t)
            otop = oth.most_common(1)[0][0] if oth else ""
            same = difflib.SequenceMatcher(None, olds[0], otop).ratio() >= 0.6
            if same and not is_mark(w) and not V.is_lookalike(olds[0], otop, looks_base) and olds[0] in pv:
                best, girsa = olds[0], True
                w, conf = pv[best][1], max(probs.get(best, 0.0), FLAG)
        doubt = conf < (FLAG_SENTENCE if c is not None and not girsa else FLAG) or k in disputed
        # (however sure the vote or the sentence is, a person checks a word another printing is against - see
        # printing_against - and a letter or two that only one printing has, as a word of its own)
        if not doubt and not girsa:
            doubt = printing_against(slots[k], best, w, looks, alone="no picture" in kinds[k] or "not read in" in kinds[k]) or \
                (kinds[k].startswith("only in") and len(V.key(w)) <= 2)
        if best in prop:
            doubt = probs[best] < PROPOSED_SURE
        elif prop and max(probs.get(x, 0.0) for x in prop) >= PROPOSED_FLAG:
            doubt = True
        if hint and max(hint.values()) >= PROPOSED_FLAG:
            doubt = True
            probs = {**probs, **hint}
            pv = {**pv, **{kk: (V.PROPOSE_CHANCE, forms[kk]) for kk in hint}}
        if doubt and best not in prop and sum(V.key(t) == best for t, _ in slots[k].values()) < 2:
            # (with only three or four readers, two of them often of one kind, the sentence's sure choice stays, in
            #  doubt still: "תולה" that one reader saw, against "חולה")
            sure_sentence = c is not None and len(slots[k]) <= 4 and probs[best] >= SENTENCE_ALONE_SURE and best and \
                abs(len(best) - len(cand_keys[0])) <= 1
            if not (V.whole_mark(w) and not cand_keys[0]) and not sure_sentence:
                w = pv[cand_keys[0]][1]         # still unsure, and only one reader saw the best guess
        how = (f"{blabel}'s own reading (the others differ)" if girsa else
               "in doubt" if doubt else
               "sure by the readers" if c is None and agreed(slots[k], pv, SURE) else
               "settled by the sentence, look-alike letters" if look else "settled by the sentence")
        HOW[how] += 1
        words_out.append({"k": len(words_out), "word": w, "conf": round(conf, 3), "how": how,
                          "vote_choice": pv[cand_keys[0]][1],
                          "readings": {src: [t, cf, round(V.honest(model[src], cf, V.difficulty(slots[k])), 3)
                                             if src in model else None] for src, (t, cf) in slots[k].items()},
                          "options": {pv[kk][1]: round(p, 3) for kk, p in sorted(probs.items(), key=lambda x: -x[1])[:4]},
                          "where": boxes[k], "from": kinds[k], "doubt": doubt, "line": line_of[k],
                          **({"fill_check": fill_checked[k]} if k in fill_checked else {}),
                          **({"fill_unclear": True} if k in fill_unclear else {})})
        if k in fill_spelled:
            sp, sl = fill_spelled[k]
            wo = words_out[-1]
            if sp != wo["word"] and V.key(sp) == V.key(wo["word"]):      # the same letters: the base's ' and "
                wo["fill_v_spelling"] = wo["word"]
                wo["word"] = sp
                wo["how"] = f"{blabel}'s own reading (the word only the other scan had)"
            elif V.key(sp) != V.key(wo["word"]):                          # other letters: a person decides
                wo["doubt"] = True
                wo["how"] = "in doubt"
                wo["options"] = {wo["word"]: 0.5, sp: 0.5}
            wo["where"] = dict(wo["where"], **{base_key: [sl["page"]] + list(sl["box"]), base_key + " line": sl["id"],
                                               base_key + " word": False})
        elif k in fill_unclear:
            wo = words_out[-1]
            wo["doubt"] = True
            wo["how"] = "in doubt"
            wo["options"] = {wo["word"]: 1.0}
    more = disagreement_doubts(words_out, words, log)
    if more:
        HOW["in doubt"] += more
    words_out = hand_added(pr, words_out, blabel, log)
    words_out = drop_footnote_marks(pr, words_out, log)
    if SPACED["joined"]:
        log(f"  letter-spaced words read as single letters, joined into one word: {SPACED['joined']} (all readers)")
    words_out = drop_spaced_letters(words_out, log)
    pat = P.load_forms(pr, log)
    if pat is not None:
        # (the book's own words the readers were sure of count as words of its kind of text too)
        own = Counter(P.form(r["word"]) for r in words_out if r["how"] == "sure by the readers")
        pat.forms = {**pat.forms, **{k: pat.forms.get(k, 0) + v for k, v in own.items() if k}}
        got = P.settle(words_out, pat, log)
        if got:
            HOW["in doubt"] -= got
            HOW[P.HOW] += got
    got = D.plain_words(words_out, words, log)
    if got:
        HOW["in doubt"] -= got
        HOW["settled as the only real word"] = got
    log(f"  choices with a mix of the readings: {sum(D.mixed_choices(r) for r in words_out)} words")
    D.one_letter_as_two(words_out, log)
    got = D.note_order(words_out, log)
    if got:
        HOW["in doubt"] -= got
        HOW["settled by the order of the note letters"] = got
    D.number_order(words_out, log)
    if PM.counts_by_page(words_out):              # (note letters that start again from א on every page)
        PM.settle(words_out, log)
        PM.opening_words(words_out, log)
        HOW = Counter(r["how"] for r in words_out)
    got = D.phrase_check(pr, words_out, log)
    if got:
        HOW["in doubt"] -= got
        HOW["settled by the library's phrase"] = got
    if pr.get("settle_when_agree"):
        got = D.readers_agree(words_out, pr["settle_when_agree"],
                              [e for e, x in (pr.get("line_vote_weights") or {}).items() if x < 0.5], log)
        if got:
            HOW["in doubt"] -= got
            HOW["settled: the good readers agree"] = got
    settled = apply_settled(pr, words_out, log)
    if settled:
        HOW["settled by hand"] = settled
    final = [x for r in words_out for x in r["word"].split()]
    N.measure(pr, words_out, log)
    marked = N.mark(pr, words_out, log)
    json.dump({"project": pr["key"], "left_out": left_out, "fill_dropped": fill_dropped, "weights": weights, "strengths": V.strengths(model, 12),
               "lookalikes": sorted("/".join(sorted(p)) for p in looks), "sure": SURE, "flag": FLAG,
               "title_line": title_line, "decided_by": dict(HOW), "notes": marked, "words": words_out},
              open(os.path.join(work, "words.json"), "w", encoding="utf8"), ensure_ascii=False)
    write_text(pr, words_out, marked)
    N.write_found(pr, words_out, marked)
    doubts = [r for r in words_out if r["doubt"]]
    with open(os.path.join(pr.folder, "doubts.tsv"), "w", encoding="utf8", newline="\n") as f:
        f.write("n\tword_no\tchosen\tconfidence\toptions\tfrom\tline\treadings\n")
        for n, r in enumerate(doubts, 1):
            f.write("\t".join(str(x).replace("\t", " ") for x in (
                n, r["k"], r["word"], r["conf"], " | ".join(f"{o} {p:.2f}" for o, p in r["options"].items()), r["from"],
                r["line"], " | ".join(f"{a}: {v[0]}" for a, v in r["readings"].items()))) + "\n")
    with open(os.path.join(pr.folder, "doubts_to_check.txt"), "w", encoding="utf8", newline="\n") as f:
        f.write("Places still in doubt. Each: the words around it, the place in [ ], and the readings with how sure "
                "the program is of each.\n\n")
        for n, r in enumerate(doubts, 1):
            k = r["k"]
            before = " ".join(x["word"] for x in words_out[max(0, k - 6):k] if x["word"])
            after = " ".join(x["word"] for x in words_out[k + 1:k + 7] if x["word"])
            f.write(f"{n}. {before} [{r['word'] or '-'}] {after}\n   "
                    + " | ".join(f"{o or '(no word)'} {p:.0%}" for o, p in r["options"].items()) + "\n")
    log(f"{len(final)} words; decided by: " + ", ".join(f"{k} {v}" for k, v in HOW.most_common())
        + f"; in doubt: {len(doubts)}")
    return words_out
