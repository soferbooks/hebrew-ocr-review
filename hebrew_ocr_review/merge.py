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
from collections import Counter, defaultdict

from . import notes as N
from . import vote as V
from .ocr import readings

FINALS = str.maketrans("ךםןףץ", "כמנפצ")
HERE = os.path.dirname(os.path.abspath(__file__))


def loose(w: str) -> str:
    k = V.key(w).translate(FINALS)
    return k.replace("ו", "").replace("י", "") or k


def is_mark(w):
    """A number or cross-reference letter ("ג", "(ד)", "פ\"ב"): not decided by the sentence."""
    return bool(re.fullmatch(r"[\[(]?[א-ת]{1,2}['\"׳]?[\])]?\.?|פ\"[א-ת]", w or ""))


def engine_words(rd, eng, lid):
    """One engine's reading of a line as [(token, (confidence or None, box in the line or None))]."""
    texts, confs = rd[eng]
    cw = confs.get(lid)
    if cw:
        return V.tokens_with([(w[0], (w[1], w[2] if len(w) > 2 else None)) for w in cw])
    return [(t, (None, None)) for t in V.tokens(texts.get(lid, ""))]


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


def printing_lines(pr, p, lines, regions, auto, pages, layers, words):
    """A printing's lines in reading order, each with its vote and every source aligned to it:
    [{**line, 'vote': [words], 'src': {source: [(token, (conf, box)) per vote word]}}]."""
    rd = readings(pr, p["key"])
    byreg = defaultdict(list)
    for l in lines:
        if l["printing"] == p["key"] and not l["big"]:
            byreg[(l["page"], l["region"])].append(l)
    out = []
    for pg in (g for g in pages if g["printing"] == p["key"]):
        pid = pg["id"]
        regs = regions[pid]["regions"]
        for ri in region_order(regs, auto.get(pid, [])):
            for l in sorted(byreg[(pid, ri)], key=lambda l: l["box"][1]):
                ew = {e: engine_words(rd, e, l["id"]) for e in rd}
                vote = V.rover([[t for t, _ in ew[e]] for e in rd], words)
                src = {f"{p['key']} {e}": V.align_to(vote, ew[e]) for e in rd}
                if p.get("text_layer") and pid in layers:
                    b = l["box"]
                    tl = sorted((w for ln in layers[pid] for w in ln["words"]
                                 if b[0] <= (w["box"][0] + w["box"][2]) / 2 <= b[2]
                                 and b[1] <= (w["box"][1] + w["box"][3]) / 2 <= b[3]), key=lambda w: -w["box"][2])
                    tlx = [t for t, _ in V.tokens_with([(w["t"], None) for w in tl])]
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
        if len(hits) < 2:
            unplaced += len(ch)
            continue
        c = int(statistics.median(hits))
        lo, hi = max(0, c - int(1.5 * len(ck)) - 30), min(len(bk), c + int(1.5 * len(ck)) + 30)
        sm = difflib.SequenceMatcher(None, ck, bk[lo:hi], autojunk=False)
        solid = [m for m in sm.get_matching_blocks() if m.size >= 2]
        if sum(m.size for m in solid) < 3:
            unplaced += len(ch)
            continue
        i0, i1 = solid[0].a, solid[-1].a + solid[-1].size
        j0, j1 = lo + solid[0].b, lo + solid[-1].b + solid[-1].size
        for part in (ch[:i0], ch[i1:]):
            if len(part) >= 4:
                queue.append(part)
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
        r = subprocess.run([pr.path(cfg.get("python")) or sys.executable, os.path.join(HERE, "context.py"),
                            pr.path(cfg["model"]), inp, out], capture_output=True, text=True, encoding="utf8", errors="replace")
        if r.returncode:
            raise SystemExit("the sentence scorer failed: " + r.stderr[-1500:])
        log(r.stdout.strip().splitlines()[-1])
        res = json.load(open(out, encoding="utf8"))
        for a in todo:
            cache[qkey(a)] = res[a["id"]]
        json.dump(cache, open(cache_f, "w", encoding="utf8"), ensure_ascii=False)
    return {a["id"]: cache[qkey(a)] for a in asks}


def agreed(s: dict, pv: dict, sure: float) -> bool:
    """Sure without asking the sentence: the weighed vote this sure and three in four of the sources read that word
    (a learned vote alone is too sure where the readers share a fault)."""
    top = max(pv, key=lambda k: pv[k][0])
    return pv[top][0] >= sure and sum(V.key(t) == top for t, _ in s.values()) >= 0.75 * len(s)


def apply_settled(pr, words_out, log=print):
    """The user's answers (review_decisions.json, from review.py apply), each found again by its line and the
    readers' choice there (the word's number may move when the areas change)."""
    f = os.path.join(pr.folder, "review_decisions.json")
    if not os.path.exists(f):
        return 0
    answers = json.load(open(f, encoding="utf8")).get("answers", [])
    byline = defaultdict(list)
    for r in words_out:
        byline[r["line"]].append(r)
    used = 0
    for a in answers:
        cands = [r for r in byline.get(a["line"], []) if r["vote_choice"] == a["vote_choice"]]
        if not cands:
            log(f"  an answer no longer has its place (line {a['line']}, '{a['vote_choice']}'): not used")
            continue
        r = min(cands, key=lambda r: abs(r["k"] - a["k"]))
        r.update(word=a["answer"].strip(), conf=1.0, how="settled by hand", doubt=False)
        used += 1
    log(f"answers used: {used} of {len(answers)}")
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


# ---------------------------------------------------------------- main
def run(pr, pages, log=print):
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
            for (w0, l, src) in run:
                if main_like or l.get("cut"):
                    left_out.append((len(slots), w0))
                    continue
                s, bx = bits(base_key, l, src)
                slots.append(s), boxes.append(bx), kinds.append(f"only in {blabel}"), line_of.append(l["id"])
        if k == len(A):
            break
        s, bx, have = at_k(k)
        if base is anchor:
            kind = "the base printing"
        else:
            hb = have.get(base_key)
            if hb == "" and dec.get("drop_bracketed_where_base_lacks", True) and \
                    re.fullmatch(r"\[[^\]]*\]?[:.]?|[^\[]*\][:.]?", A[k][0] or "") and not is_mark(A[k][0]):
                left_out.append((len(slots), A[k][0]))
                continue
            if hb:
                kind = "both printings"
            else:
                filler = next((f for f in fills if f == anchor["key"] or have.get(f)), None)
                flab = pr.printing(filler).get("label", filler) if filler else "the other printings"
                kind = (f"from {flab} ({blabel} has no picture here)" if hb is None
                        else f"from {flab} (not read in {blabel} here)")
        slots.append(s), boxes.append(bx), kinds.append(kind), line_of.append(A[k][1]["id"])
    KIND = Counter(kinds)
    log("where each word comes from: " + ", ".join(f"{k} {v}" for k, v in KIND.most_common())
        + (f"; left out (the anchor's additions in [ ], the main text beside): {len(left_out)}" if left_out else ""))
    weights, winners = V.source_weights(slots)
    looks = V.learn_lookalikes(slots, winners)
    looks_base = V.learn_lookalikes([{a: b for a, b in s.items() if a.startswith(base_key + " ")} for s in slots],
                                    winners, least=15)
    log("look-alike letters the readers mix up: " + " ".join("/".join(sorted(p)) for p in sorted(looks, key=sorted)))
    model = V.learn_engines(slots, winners)
    for src, st in V.strengths(model).items():
        log(f"  {src}: right {st['right']:.0%}; when sure: {st['right_when_sure']}; leaves out {st['leaves_out']:.1%}; "
            + "; ".join(st["mixes_up"][:4]))
    pvs, disputed = [], set()
    for k, s in enumerate(slots):
        pv = V.vote_learned(s, model, temper=dec["temper"])
        # where the base printing read nothing, the words come from the fill printings: a voting-only printing then
        # chooses only between what they read (where the base read something, every printing votes on it)
        base_read = any(src.split(" ", 1)[0] == base_key and t for src, (t, _) in s.items())
        own = set() if base_read else {V.key(t) for src, (t, _) in s.items() if src.split(" ", 1)[0] in fills and t}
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
        pvs.append(pv)
    first = [pv[max(pv, key=lambda k: pv[k][0])][1] if pv else "" for pv in pvs]
    asks = []
    for k, pv in enumerate(pvs):
        if not pv or agreed(slots[k], pv, SURE):
            continue
        cands = [f for kk, (p, f) in sorted(pv.items(), key=lambda x: -x[1][0])[:4] if p >= 0.02 and f]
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
        look = len(cand_keys) >= 2 and V.is_lookalike(pv[cand_keys[0]][1], pv[cand_keys[1]][1], looks)
        if c is None:
            probs = {kk: p for kk, (p, _) in pv.items()}
            if max(probs.values()) < SURE:
                probs = V.combine(pv, None, words, look)
        else:
            sup = Counter(V.key(t) for t, _ in slots[k].values())
            probs = V.combine(pv, {V.key(f): v for f, v in c.items()}, words, look, sup)
        best = max(probs, key=probs.get)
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
        if doubt and sum(V.key(t) == best for t, _ in slots[k].values()) < 2:
            w = pv[cand_keys[0]][1]             # still unsure, and only one reader saw the best guess
        how = (f"{blabel}'s own reading (the others differ)" if girsa else
               "sure by the readers" if c is None and agreed(slots[k], pv, SURE) else
               "in doubt" if doubt else
               "settled by the sentence, look-alike letters" if look else "settled by the sentence")
        HOW[how] += 1
        words_out.append({"k": len(words_out), "word": w, "conf": round(conf, 3), "how": how,
                          "vote_choice": pv[cand_keys[0]][1],
                          "readings": {src: [t, cf, round(V.honest(model[src], cf, V.difficulty(slots[k])), 3)
                                             if src in model else None] for src, (t, cf) in slots[k].items()},
                          "options": {pv[kk][1]: round(p, 3) for kk, p in sorted(probs.items(), key=lambda x: -x[1])[:4]},
                          "where": boxes[k], "from": kinds[k], "doubt": doubt, "line": line_of[k]})
    settled = apply_settled(pr, words_out, log)
    if settled:
        HOW["settled by hand"] = settled
    final = [x for r in words_out for x in r["word"].split()]
    N.measure(pr, words_out, log)
    marked = N.mark(pr, words_out, log)
    json.dump({"project": pr["key"], "left_out": left_out, "weights": weights, "strengths": V.strengths(model, 12),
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
