"""Where a word to check is in each printing's picture, for the review page's close-ups.

The vote lines the printings up word by word, but the box it keeps for a word is the box of whichever reader's word
was lined up with it, and that is sometimes the word beside it, or two words read as one.  Here the word is looked
for again in the printing's own OCR words that have boxes (Tesseract's), in the lines around where the vote put it:
the word itself and a few words of context on each side, compared loosely.  A place found with confidence gives that
word's own box; otherwise only the line is given, and the page says the place is approximate: never a box on a
different word.
"""
import difflib

from . import vote as V
from .merge import loose

CONTEXT = 3          # words of context on each side
SPAN = 2             # lines before and after the vote's line that are searched
WORD_LEAST = 0.6     # how alike the word itself must be
CTX_LEAST = 0.5      # how alike the context on at least one side must be
SCORE_LEAST = 0.6
MARGIN = 0.08        # how much better than the next best place (elsewhere) it must be


def sim(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def line_words(cw):
    """An engine's words of a line [[word, conf, box], ...] -> [(word, box)] with each box kept between its
    neighbours' (Tesseract sometimes gives a word, often the last, a box reaching over the words before it)."""
    ws = [(w[0], list(w[2])) for w in cw if len(w) > 2 and w[2]]
    out = []
    for i, (t, b) in enumerate(ws):
        b = list(b)
        if i > 0 and b[0] < ws[i - 1][1][0] < b[2]:          # (the word before is to the right)
            b[2] = ws[i - 1][1][0] - 1
        if i + 1 < len(ws) and b[0] < ws[i + 1][1][2] < b[2]:
            b[0] = ws[i + 1][1][2] + 1
        if b[2] > b[0]:
            out.append((t, b))
    return out


def boxed_tokens(rd, eng, line):
    """One engine's words of a line with their boxes on the page: [(loose key, box, shared, line)], in reading
    order; shared: the engine read it stuck to another word, so the box is of both."""
    out = []
    for raw, b in line_words(rd[eng][1].get(line["id"]) or []):
        ts = V.tokens_with([(raw, None)])
        pb = [line["box"][0] + b[0], line["box"][1] + b[1], line["box"][0] + b[2], line["box"][1] + b[3]]
        for t, _ in ts:
            k = loose(t)
            if k:
                out.append((k, pb, len(ts) > 1, line))
    return out


def side(toks, i, ctx, step):
    """How alike the tokens on one side of i are to the context words (step -1: before, +1: after)."""
    if not ctx:
        return None
    got = []
    j = i + step
    while len(got) < len(ctx) and 0 <= j < len(toks):
        got.append(toks[j][0])
        j += step
    if step < 0:
        got.reverse()
    return sim("".join(got), "".join(ctx)) if got else 0.0


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])) or 1
    return w * h / s


def find(targets, before, after, lines_near, rd, fits=None):
    """targets: the word's readings (any form); before/after: the context words in reading order; lines_near: the
    printing's lines to search, in reading order; rd: the printing's readings (ocr.readings); fits(line, box): False
    for a place that cannot be the word's (outside the words the text has on each side of it in this printing).
    -> {"box": word box or None, "line": the line it is on (or the likeliest line), "score": ...}."""
    tk = [k for k in dict.fromkeys(loose(t) for t in targets if t) if k]   # (the first: the word chosen)
    before = [loose(x) for x in before if loose(x)][-CONTEXT:]
    after = [loose(x) for x in after if loose(x)][:CONTEXT]
    cands = []
    for eng in rd:
        toks = [t for l in lines_near for t in boxed_tokens(rd, eng, l)]
        for i, (k, box, shared, line) in enumerate(toks):
            if fits and not fits(line, box):
                continue
            ws = max((sim(k, t) for t in tk), default=0.0)
            lb, ra = side(toks, i, before, -1), side(toks, i, after, 1)
            cs = [c for c in (lb, ra) if c is not None]
            ctx = sum(cs) / len(cs) if cs else 0.0
            cands.append({"eng": eng, "k": k, "box": box, "shared": shared, "line": line, "word": ws,
                          "ctx": max(cs) if cs else 0.0, "score": 0.45 * ws + 0.55 * ctx})
    if not cands:
        return {"box": None, "line": None, "score": 0.0}
    cands.sort(key=lambda c: -c["score"])
    best = cands[0]
    # the best place elsewhere (a box that is not the same word as another reader's)
    other = next((c["score"] for c in cands if overlap(c["box"], best["box"]) < 0.3), 0.0)
    sure = (best["word"] >= WORD_LEAST and best["ctx"] >= CTX_LEAST and best["score"] >= SCORE_LEAST
            and best["score"] - other >= MARGIN)
    if not sure:
        # the line is still likely where the context matched well on both sides
        line = best["line"] if best["score"] >= 0.5 and best["ctx"] >= 0.6 else None
        return {"box": None, "line": line, "score": best["score"]}
    # the same place as read by each reader: the tightest box of a word read alone
    same = [c for c in cands if overlap(c["box"], best["box"]) >= 0.5 and c["score"] >= best["score"] - 0.15]
    alone = [c for c in same if not c["shared"]]
    if not alone:
        # only read stuck to the word beside it: its box would take in two words
        return {"box": None, "line": best["line"], "score": best["score"]}
    pick = min(alone, key=lambda c: (-round(c["score"], 2), (c["box"][2] - c["box"][0]) * (c["box"][3] - c["box"][1])))
    return {"box": part_of(pick["box"], pick["k"], tk[0] if tk else ""), "line": pick["line"], "score": best["score"]}


def part_of(box, k, m):
    """A reader's word with no space before the next ("דוקאדבר" for "דוקא דבר"): the box cut to the word's own
    letters, as many as the word has of the whole (the words run right to left)."""
    if not m or len(k) < len(m) + 2:
        return box
    w = box[2] - box[0]
    f = min(1.0, (len(m) + 0.5) / len(k))
    if sim(k[:len(m)], m) >= 0.75:              # the word first: the right-hand part
        return [round(box[2] - w * f), box[1], box[2], box[3]]
    if sim(k[-len(m):], m) >= 0.75:             # the word last: the left-hand part
        return [box[0], box[1], round(box[0] + w * f), box[3]]
    return box


def lines_around(lines_in_order, pos, ids, span=SPAN):
    """The lines within span of any of ids (the printing's lines in reading order; pos: id -> index)."""
    idx = sorted({i for lid in ids if lid in pos for i in range(pos[lid] - span, pos[lid] + span + 1)
                  if 0 <= i < len(lines_in_order)})
    return [lines_in_order[i] for i in idx]


def reading_order(lines, words, key):
    """A printing's lines in reading order: its areas in the order the text first reaches them, each top to
    bottom.  -> (lines, {id: index})."""
    first = {}
    by = {l["id"]: l for l in lines if l.get("printing") == key}
    for n, w in enumerate(words):
        l = by.get((w.get("where") or {}).get(key + " line"))
        if l:
            first.setdefault((l["page"], l["region"]), n)
    out = sorted((l for l in by.values() if (l["page"], l["region"]) in first),
                 key=lambda l: (first[(l["page"], l["region"])], l["box"][1]))
    return out, {l["id"]: i for i, l in enumerate(out)}


def _between(words, k, key, pos, reach):
    """A test for the places a word this printing lacks may be: after the nearest word before it that the printing has,
    and before the nearest one after it (in this printing's reading order, each line right to left).  Without it
    the look-alike word on the next page was taken ("לעוה"ב" for "בעוה"ב")."""
    def anchor(step):
        for d in range(1, reach + 1):
            j = k + step * d
            if 0 <= j < len(words):
                wh = words[j].get("where") or {}
                if wh.get(key + " line") in pos and wh.get(key):
                    b = wh[key]
                    return pos[wh[key + " line"]], (b[1] + b[3]) / 2, 0.3 * (b[3] - b[1])
        return None
    prev, nxt = anchor(-1), anchor(1)

    def fits(line, box):
        li, cx = pos.get(line["id"]), (box[0] + box[2]) / 2
        if li is None:
            return True
        if prev and (li < prev[0] or (li == prev[0] and cx >= prev[1] - prev[2])):
            return False
        if nxt and (li > nxt[0] or (li == nxt[0] and cx <= nxt[1] + nxt[2])):
            return False
        return True
    return fits if (prev or nxt) else None


def locate(words, k, key, rd, order, reach=6):
    """Word k of the text in printing key: {"page", "box", "line", "approx", "lacks"} or None (nothing of this
    printing near it).  box: the word's own box, or, when approx, the line's."""
    w = words[k]
    where = w.get("where") or {}
    lacks = key not in where
    ids = [where[key + " line"]] if where.get(key + " line") else []
    if not ids:
        # the lines of the nearest words on each side that this printing has
        for step in (-1, 1):
            for d in range(1, reach + 1):
                j = k + step * d
                if 0 <= j < len(words) and (words[j].get("where") or {}).get(key + " line"):
                    ids.append(words[j]["where"][key + " line"])
                    break
    lines_in, pos = order
    near = lines_around(lines_in, pos, ids)
    if not near:
        return None
    fits = None
    if lacks:
        fits = _between(words, k, key, pos, reach)
    targets = list(w.get("options") or {}) + [w.get("word") or ""] + \
        [r[0] for s, r in (w.get("readings") or {}).items() if s.split(" ")[0] == key and r and r[0]]
    before = [x.get("word") or "" for x in words[max(0, k - CONTEXT - 2):k]]
    after = [x.get("word") or "" for x in words[k + 1:k + CONTEXT + 3]]
    r = find(targets, before, after, near, rd, fits)
    if r["box"]:
        return {"page": r["line"]["page"], "box": r["box"], "line": r["line"], "approx": False, "lacks": False}
    line = r["line"] or next((lines_in[pos[i]] for i in ids if i in pos), None)
    if not line:
        return None
    return {"page": line["page"], "box": list(line["box"]), "line": line, "approx": True, "lacks": lacks}


APPROX_FIT = 0.35    # a line shown only as "about here" must share this much with the words around the word
EXACT_FIT = 0.25


def context_fit(words, k, rd, line, span=2):
    """How much of the text's words around word k (k-span .. k+span) is in the readings of ``line`` (the best engine):
    0..1.  Used to drop a close-up that shows another passage (the other printing's page breaks elsewhere, or the
    word is missing there and the nearest line is not where it belongs)."""
    ctx = "".join(loose(x.get("word") or "") for x in words[max(0, k - span):k + span + 1])
    if not ctx:
        return 1.0
    best = 0.0
    for eng, (texts, _) in rd.items():
        t = loose(texts.get(line["id"], ""))
        if not t:
            continue
        sm = difflib.SequenceMatcher(None, ctx, t, autojunk=False)
        best = max(best, sum(b.size for b in sm.get_matching_blocks()) / len(ctx))
    return best
