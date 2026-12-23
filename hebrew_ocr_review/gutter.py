"""A book printed in columns: a box that runs across the gutter between two columns breaks the rule.

Project file (top level, or in a printing): "column_rules": {"columns": 2, "full_width_ok_pages": ["R_84", ...]}
  columns               2: the book's text is in two columns (nothing else is done for 1)
  full_width_ok_pages   pages where text really runs across the whole width (e.g. the closing paragraph)

A box wider than `wide` (60%) of the page, on any other page, is cut at the gutter: each half is made of whole lines
(read wide, trim after: an edge on a text line moves out to blank paper, then hugs the ink); a half with no text in it,
or whose text is already inside other boxes, is dropped.  When there is no clean gap to cut at, the box is dropped and
reported as a problem (the caller flags the page for a person).  Nothing here is about one book.
"""
import numpy as np

WIDE = 0.6


def settings(pr, printing_key=None):
    """The column rules for a page's printing (the printing's own, or the project's), or None."""
    s = None
    if printing_key:
        s = next((p.get("column_rules") for p in pr.get("printings", []) if p.get("key") == printing_key
                  and p.get("column_rules")), None)
    s = s or pr.get("column_rules")
    if not s or int(s.get("columns", 1)) < 2:
        return None
    return {"columns": int(s["columns"]), "full_width_ok_pages": list(s.get("full_width_ok_pages") or [])}


def _ink(gray):
    from .snap import _ink as ink
    m = ink(gray)
    m[:2], m[-2:], m[:, :2], m[:, -2:] = False, False, False, False
    return m


def is_wide(box, W):
    return (box[2] - box[0]) > WIDE * W


def _find_gap(ink, box, W, pitch=None):
    """The clean gap (x_start, x_end) in the middle of a box nearest the gutter's place, or None."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    col = ink[y0:y1, x0:x1].sum(axis=0)
    clean = col <= max(1, 0.03 * h)
    lo, hi = int(0.38 * w), int(0.62 * w)     # (the gutter is near the middle of a box that spans both columns)
    need = max(6, int(0.003 * W))
    runs, i = [], lo
    while i < hi:
        if clean[i]:
            j = i
            while j < hi and clean[j]:
                j += 1
            if j - i >= need:
                runs.append((x0 + i, x0 + j))
            i = j
        else:
            i += 1
    if not runs:
        return None
    best = max(runs, key=lambda r: r[1] - r[0])         # (the gutter is the widest clean gap: word gaps are narrower)
    short = h < 4 * (pitch or 70)                       # (few lines: a gap may be chance, so it must be wide)
    return best if best[1] - best[0] >= (0.02 if short else 0.003) * W else None


def _edge(rows, pos, reach, out_dir):
    """An edge at `pos` (rows: True = ink): where it already is on blank paper, else the nearest blank row (outward
    first), else unchanged (a line cannot be avoided)."""
    n = len(rows)
    for d in range(reach + 1):
        for q in (pos + out_dir * d, pos - out_dir * d):
            if 0 < q < n and not rows[q if out_dir > 0 else q - 1]:
                return q
    return pos


def _fit_rows(ink, x0, x1, y0, y1, reach):
    """Edges on blank rows (never cutting through a line), then pulled in to the ink."""
    H = ink.shape[0]
    rows = ink[:, x0:x1].sum(axis=1) > max(1, 0.004 * (x1 - x0))
    a = _edge(rows, y0, reach, -1)
    b = _edge(rows, y1, reach, +1)
    while a < b and not rows[a]:
        a += 1
    while b > a and not rows[b - 1]:
        b -= 1
    if b <= a:
        return None
    return max(0, a - 2), min(H, b + 2)


def _pitch(ink, b):
    """The distance between text lines in a box (px), or None when the box is too short to tell."""
    x0, y0, x1, y1 = b
    prof = ink[y0:y1, x0:x1].sum(axis=1).astype(float)
    if len(prof) < 60:
        return None
    prof -= prof.mean()
    ac = np.correlate(prof, prof, "full")[len(prof) - 1:]
    lo, hi = 15, min(len(prof) // 2, 120)
    return lo + int(np.argmax(ac[lo:hi])) if hi > lo else None


def _covered(ink, box, others):
    x0, y0, x1, y1 = box
    sub = ink[y0:y1, x0:x1]
    tot = int(sub.sum())
    if tot == 0:
        return 1.0
    m = np.zeros(sub.shape, bool)
    for o in others:
        ax0, ay0, ax1, ay1 = max(x0, o[0]), max(y0, o[1]), min(x1, o[2]), min(y1, o[3])
        if ax1 > ax0 and ay1 > ay0:
            m[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = True
    return float((sub & m).sum()) / tot


def split_wide(gray, boxes, page_ok=False):
    """boxes (x0,y0,x1,y1 in the picture's pixels) -> (boxes, changes, problems).  changes: [(old, [new...])]
    (new empty: dropped); problems: [(box, why)] for boxes that could not be cut cleanly (dropped), or
    slivers dropped (a person should look)."""
    boxes = [[int(v) for v in b] for b in boxes]
    if page_ok or not boxes:
        return boxes, [], []
    H, W = gray.shape
    ink = _ink(gray)
    ps = [q for q in (_pitch(ink, [max(0, v) for v in o]) for o in boxes if not is_wide(o, W)) if q]
    pitch = float(np.median(ps)) if ps else None
    out, changes, problems = [], [], []
    for b in boxes:
        if not is_wide(b, W):
            out.append(b)
            continue
        others = [o for o in boxes if o is not b]
        x0, y0, x1, y1 = [max(0, v) for v in b]
        if _covered(ink, (x0, y0, min(W, x1), min(H, y1)), others) > 0.7:
            changes.append((b, []))
            continue
        if pitch and (y1 - y0) < 1.3 * pitch:     # a sliver of one line across both columns: no column's text
            changes.append((b, []))
            problems.append((b, "one line across both columns, dropped"))
            continue
        gap = _find_gap(ink, (x0, y0, min(W, x1), min(H, y1)), W, pitch)
        if gap is None:
            changes.append((b, []))                       # (dropped: the page is still flagged for a person)
            problems.append((b, "no clean gap between the columns, dropped"))
            continue
        reach = max(6, int(0.012 * H))
        new = []
        for hx0, hx1 in ((x0, min(gap[0] + 3, gap[1])), (max(gap[1] - 3, gap[0]), min(W, x1))):
            fit = _fit_rows(ink, hx0, hx1, y0, min(H, y1), reach)
            if fit is None:
                continue
            h = [hx0, fit[0], hx1, fit[1]]
            if _covered(ink, h, others + new) > 0.7:
                continue
            new.append(h)
        changes.append((b, new))
        out.extend(new)
    return out, changes, problems
