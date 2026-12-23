"""What a known text of the same work (the project's ``"reference"``, or another printing's transcription) says about
the areas.  Nothing here is about one book.

The words the readers chose (work/words.json, in reading order) are placed on the known text (merge.reference_at).
Then, from where each word stands on its page and in which box:

1. **A box confirmed.**  A box with enough placed words, nearly all of which are the known text's own words, is right:
   the words it reads are the work's words in the work's order.  A page whose boxes are all confirmed needs no person.
2. **A stretch of known text with no box.**  Where two neighbouring words of the page's reading are far apart in the known
   text and the readers read hardly any word between them, the area that holds those words is missing (or cut short).
   The page is flagged, with the first words of the missing stretch and a box suggested from the lines around it.
3. **A page with no area and nothing to read.**  A page without boxes whose neighbours (before and after) are
   consecutive in the known text - no words of it lie between them - is empty of this text: it is not offered.

``check(pr)`` -> {"boxes": {page id: [{"box": [l,t,r,b], "words": n, "placed": n, "agree": n, "share": 0-1,
"confirmed": bool}]}, "missing": {page id: [{"words": n, "starts": "...", "box": [l,t,r,b] or None, "where": "after"
or "before"}]}, "empty": [page ids], "placed": n, "of": n}; written to work/known_text_check.json.
"""
import json
import os

from . import merge
from . import vote as V

MIN_WORDS = 12         # a box needs this many placed words to be confirmed
CONFIRM_SHARE = 0.80   # ... of which this share are the known text's own words
GAP = 12               # known text with no word read for it, at least this many words, is a missing stretch
EMPTY_GAP = 3          # between two pages' last and first words: up to this many words of the text = an empty page


def _page_of(w):
    for v in (w.get("where") or {}).values():
        if isinstance(v, list) and len(v) >= 5 and isinstance(v[0], str):
            return v[0], v[1:5]
    return None, None


def _line_box(w):
    """The box of the line a word stands on (a line id ends in its box: <page>_<l>_<t>_<r>_<b>)."""
    parts = str(w.get("line") or "").split("_")
    try:
        return [int(x) for x in parts[-4:]]
    except ValueError:
        return None


def _suggest(l0, l1, gap, per_line):
    """A box for ``gap`` words of the known text that no box holds, from the lines around it: the line of the word read
    before (l0) and the line of the word read after (l1).  In one column: the space between them; else the lines
    below l0 that the words fill."""
    if not l0:
        return None
    w0, h0 = l0[2] - l0[0], l0[3] - l0[1]
    if l1 and min(l0[2], l1[2]) - max(l0[0], l1[0]) > 0.5 * w0 and l1[1] > l0[3] + 0.5 * h0:
        return [min(l0[0], l1[0]), l0[3], max(l0[2], l1[2]), l1[1]]
    n = min(10, max(1, -(-gap // max(1, per_line))))
    return [l0[0], l0[3], l0[2], l0[3] + int(n * 1.15 * h0)]


def _inside(b, r):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3]


def _page_order(pid):
    import re
    m = re.match(r"^(.*?)(\d+)$", pid)
    return (m.group(1), int(m.group(2))) if m else (pid, 0)


def check(pr, log=print, regions=None):
    cfgs = merge.reference_configs(pr)
    cfg = cfgs[0] if cfgs else None
    wf = os.path.join(pr.work, "words.json")
    if not cfg or not os.path.exists(wf):
        return None
    words = [w for w in json.load(open(wf, encoding="utf8"))["words"] if w.get("word")]
    slots = [{"w": (w["word"], 1.0)} for w in words]
    got = merge.reference_at(pr, slots, lambda *a, **k: None, with_index=True, cfg=cfg)
    if got is None:
        return None
    at, idx, ref = got
    where = [_page_of(w) for w in words]
    if regions is None:
        rf = os.path.join(pr.folder, "regions.json")
        regions = json.load(open(rf, encoding="utf8"))["pages"] if os.path.exists(rf) else {}
    # 1. the boxes
    boxes = {}
    for pid, rg in regions.items():
        if rg.get("none_here"):
            continue
        boxes[pid] = [{"box": [int(v) for v in r["box"]], "words": 0, "placed": 0, "agree": 0} for r in rg.get("regions", [])]
    for w, (pid, bb), a in zip(words, where, at):
        if pid not in boxes or bb is None:
            continue
        for b in boxes[pid]:
            if _inside(bb, b["box"]):
                b["words"] += 1
                if a is not None:
                    b["placed"] += 1
                    b["agree"] += V.key(w["word"]).translate(merge.FINALS) == V.key(a).translate(merge.FINALS)
                break
    for pid, bs in boxes.items():
        for b in bs:
            b["share"] = round(b["agree"] / b["placed"], 3) if b["placed"] else 0.0
            b["confirmed"] = b["placed"] >= MIN_WORDS and b["share"] >= CONFIRM_SHARE
    # 2. stretches of the known text nobody read
    missing = {}
    counts = {}
    for w in words:
        counts[w.get("line")] = counts.get(w.get("line"), 0) + 1
    placed = [(i, j) for i, j in enumerate(idx) if j is not None]
    for (i0, j0), (i1, j1) in zip(placed, placed[1:]):
        gap = j1 - j0 - 1
        read_between = i1 - i0 - 1
        if gap < GAP or read_between > gap / 3 or j1 < j0:
            continue
        p0, b0 = where[i0]
        p1, b1 = where[i1]
        w0, w1 = words[i0], words[i1]
        per_line = counts.get(w0.get("line"), 8)
        box = _suggest(_line_box(w0), _line_box(w1) if p0 == p1 else None, gap, per_line) if p0 else None
        starts = " ".join(ref[j0 + 1:j0 + 7])
        if p0:
            missing.setdefault(p0, []).append({"words": gap, "starts": starts, "box": box, "where": "after"})
        if p1 and p1 != p0:
            missing.setdefault(p1, []).append({"words": gap, "starts": starts, "box": None, "where": "before"})
    # 3. pages with no area that the known text does not need
    first, last = {}, {}
    for (i, j) in placed:
        pid = where[i][0]
        if pid:
            first[pid] = min(first.get(pid, j), j)
            last[pid] = max(last.get(pid, j), j)
    order = sorted(regions, key=_page_order)
    empty = []
    for n, pid in enumerate(order):
        if boxes.get(pid) or pid in first:
            continue
        pre, num = _page_order(pid)
        before = next((q for q in reversed(order[:n]) if _page_order(q)[0] == pre and q in last), None)
        after = next((q for q in order[n + 1:] if _page_order(q)[0] == pre and q in first), None)
        if before and after and first[after] - last[before] - 1 <= EMPTY_GAP:
            empty.append(pid)
    out = {"boxes": boxes, "missing": missing, "empty": empty, "placed": len(placed), "of": len(words)}
    json.dump(out, open(os.path.join(pr.work, "known_text_check.json"), "w", encoding="utf8"), ensure_ascii=False)
    log(f"known text: {len(placed)} of {len(words)} words placed; "
        f"{sum(b['confirmed'] for v in boxes.values() for b in v)} of {sum(len(v) for v in boxes.values())} boxes confirmed; "
        f"{sum(len(v) for v in missing.values())} stretches of the known text with no box on {len(missing)} pages; "
        f"{len(empty)} empty pages")
    return out


def page_verdict(res, pid, min_share_of_words=0.6):
    """-> (confirmed: every box with enough words is confirmed and they hold most of the page's words,
           missing: the page's missing stretches)."""
    if not res:
        return False, []
    bs = res["boxes"].get(pid) or []
    miss = res["missing"].get(pid, [])
    total = sum(b["words"] for b in bs)
    big = [b for b in bs if b["placed"] >= MIN_WORDS]
    ok = bool(big) and all(b["confirmed"] for b in big) and total and \
        sum(b["words"] for b in big) >= min_share_of_words * total
    return bool(ok), miss
