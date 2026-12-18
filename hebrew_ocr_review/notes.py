"""Notes inside the text: passages printed in smaller letters that are not the author's own words (a gloss marked
הג"ה, an editor's or a son's addition in brackets, a source reference).  They stay in the text, at their place, but
are marked as notes: text.txt puts them between <small> and </small> (the form Sefaria and Sofer use for an inline
note, e.g. the Rema's הגה in the Shulchan Aruch), and the review page shows them as notes.

1. Letter sizes.  Every word's letters are measured on the base printing's page (the median height of its letters,
   against its page's): words.json gets "size" (1.0 = the page's usual letters).  A run of smaller letters is
   suggested as a note in notes_found.tsv, for a person to check; it is never marked by itself.
2. The notes file (project: "notes": {"file": "notes.json"}): each note is one or more parts, each from a word to a
   word, given by a point in each (page id and page pixels of the base printing), so a note keeps its place when
   the text is made again:
       {"notes": [{"kind": "gloss", "parts": [{"from": ["P_6", 610, 1140], "to": ["P_6", 880, 2590]}, ...]}]}
   A note printed in pieces (a gloss set beside the text, going on in the next column) has several parts; text.txt
   prints it whole at the place of its first part.  Each word of a note gets "note" (its number, from 1) and
   "note_kind" in words.json.
"""
from __future__ import annotations

import json
import os
import statistics
from collections import defaultdict

import numpy as np
from PIL import Image

OPEN, CLOSE = "<small>", "</small>"


def _boxes(pr, words):
    """word number -> (page id, box) in the base printing."""
    key = pr.base["key"]
    out = {}
    for k, w in enumerate(words):
        b = (w.get("where") or {}).get(key)
        if b and len(b) == 5:
            out[k] = (b[0], b[1:])
    return out


def _components(a):
    """Heights of the letter-like pieces of ink in a page (as (x, y, w, h) rows), without OpenCV if need be."""
    try:
        import cv2
        n, _, st, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=8)
        return st[1:, :4], st[1:, 4]
    except ImportError:                                     # pragma: no cover
        from scipy import ndimage
        lab, n = ndimage.label(a, structure=np.ones((3, 3)))
        sl = ndimage.find_objects(lab)
        st = np.array([[s[1].start, s[0].start, s[1].stop - s[1].start, s[0].stop - s[0].start] for s in sl])
        area = ndimage.sum(a, lab, range(1, n + 1))
        return st, np.asarray(area)


def measure(pr, words, log=print):
    """Each word's letter height against its page's usual letters -> w["size"] (None where it has no box)."""
    boxes = _boxes(pr, words)
    by_page = defaultdict(list)
    for k, (pid, b) in boxes.items():
        by_page[pid].append((k, b))
    heights = {}
    for pid, items in by_page.items():
        f = os.path.join(pr.work, "pages", pid + ".png")
        if not os.path.exists(f):
            continue
        ink = np.asarray(Image.open(f).convert("L")) < 140
        st, area = _components(ink)
        x, y, w, h = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
        ok = (h >= 10) & (w >= 6) & (area >= 30) & (h < 120)
        cx, cy = x + w / 2, y + h / 2
        page = []
        for k, (x0, y0, x1, y1) in items:
            sel = ok & (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
            if sel.any():
                heights[k] = (pid, float(np.median(h[sel])), int(sel.sum()))
                page += [heights[k][1]] * heights[k][2]
        heights.setdefault(("page", pid), statistics.median(page) if page else None)
    for k, w in enumerate(words):
        got = heights.get(k)
        usual = heights.get(("page", got[0])) if got else None
        w["size"] = round(got[1] / usual, 2) if got and usual else None
    log(f"letter sizes measured on {len(by_page)} pages")
    return words


def suggest(words, smaller=0.88, min_words=4):
    """Runs of smaller letters, line by line (a line's median against its page's): [(first word, last word,
    median size)].  Only suggestions: a person checks them."""
    lines, prev = [], object()
    for k, w in enumerate(words):
        if w.get("line") != prev:
            lines.append([])
            prev = w.get("line")
        lines[-1].append(k)
    def size(ks):
        v = [words[k]["size"] for k in ks if words[k].get("size")]
        return statistics.median(v) if v else None
    small = [(size(ks) or 1.0) < smaller for ks in lines]
    out, i = [], 0
    while i < len(lines):
        if not small[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(lines) and (small[j + 1] or (j + 2 < len(lines) and small[j + 2])):
            j += 1
        ks = [k for ln in lines[i:j + 1] for k in ln]
        if len(ks) >= min_words:
            out.append((ks[0], ks[-1], size(ks)))
        i = j + 1
    return out


def _word_at(boxes_on_page, x, y):
    """The word whose box holds the point (of several - boxes may overlap - the one whose middle is nearest), else
    the nearest one on that page."""
    best = None
    for k, (x0, y0, x1, y1) in boxes_on_page:
        d = max(x0 - x, 0, x - x1) ** 2 + max(y0 - y, 0, y - y1) ** 2
        mid = ((x0 + x1) / 2 - x) ** 2 + ((y0 + y1) / 2 - y) ** 2
        if best is None or (d, mid) < best[0]:
            best = ((d, mid), k)
    return best[1] if best else None


def load(pr):
    cfg = pr.get("notes") or {}
    f = pr.path(cfg.get("file")) if cfg.get("file") else None
    if not f or not os.path.exists(f):
        return []
    return json.load(open(f, encoding="utf8")).get("notes", [])


def mark(pr, words, log=print):
    """The notes file's notes on the words: w["note"] (1, 2, ...), w["note_kind"].  Returns the notes as
    [{"n", "kind", "parts": [[first word, last word], ...]}]."""
    for w in words:
        w.pop("note", None)
        w.pop("note_kind", None)
    notes = load(pr)
    if not notes:
        return []
    by_page = defaultdict(list)
    for k, (pid, b) in _boxes(pr, words).items():
        by_page[pid].append((k, b))
    out = []
    for n, nt in enumerate(notes, 1):
        parts = []
        for p in nt.get("parts", []):
            a = _word_at(by_page.get(p["from"][0], []), *p["from"][1:3])
            b = _word_at(by_page.get(p["to"][0], []), *p["to"][1:3])
            if a is None or b is None or b < a:
                log(f"  note {n}: a part not found in the text ({p['from']} - {p['to']}): left out")
                continue
            parts.append([a, b])
            for k in range(a, b + 1):
                words[k]["note"] = n
                words[k]["note_kind"] = nt.get("kind", "note")
        if parts:
            out.append({"n": n, "kind": nt.get("kind", "note"), "parts": parts})
    log(f"notes: {len(out)} marked, {sum(b - a + 1 for o in out for a, b in o['parts'])} words in them")
    return out


def text_words(words, notes):
    """The text's words in order, each note whole (all its parts) between <small> and </small> at its first part."""
    first = {o["parts"][0][0]: o for o in notes}
    skip = {k for o in notes for a, b in o["parts"] for k in range(a, b + 1)}
    out = []
    for k, w in enumerate(words):
        if k in first:
            inner = [x for a, b in first[k]["parts"] for kk in range(a, b + 1) for x in words[kk]["word"].split()]
            if inner:
                out += [OPEN + inner[0]] + inner[1:-1] + ([inner[-1] + CLOSE] if len(inner) > 1 else [])
                if len(inner) == 1:
                    out[-1] += CLOSE
        if k in skip:
            continue
        out += w["word"].split()
    return out


def write_found(pr, words, notes, smaller=None):
    """notes_found.tsv: runs of smaller letters, and whether a note of the notes file covers them."""
    smaller = smaller or (pr.get("notes") or {}).get("smaller", 0.88)
    inside = {k for o in notes for a, b in o["parts"] for k in range(a, b + 1)}
    runs = suggest(words, smaller)
    with open(os.path.join(pr.folder, "notes_found.tsv"), "w", encoding="utf8", newline="\n") as f:
        f.write("first_word\tlast_word\tsize\tpage\tin_a_note\tstart\tend\n")
        for a, b, s in runs:
            pid = (words[a].get("where") or {}).get(pr.base["key"], [None])[0]
            cov = sum(k in inside for k in range(a, b + 1)) / (b - a + 1)
            f.write(f"{a}\t{b}\t{s:.2f}\t{pid}\t{cov:.0%}\t"
                    + " ".join(words[k]["word"] for k in range(a, min(b + 1, a + 8))) + "\t"
                    + " ".join(words[k]["word"] for k in range(max(a, b - 7), b + 1)) + "\n")
    return runs
