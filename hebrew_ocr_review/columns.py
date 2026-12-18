"""The final areas of a page: one box per column of the text being read.

  - an area that holds two columns side by side (a white gap from its top to its bottom, a printed rule in it or
    not) is cut into its columns, so each column is read on its own, the right one first;
  - pieces of one column (one above the other, the same width, close) are joined into one box;
  - where two boxes overlap, the higher one ends where the lower one starts, so no line is read twice.
Nothing here is about one book.
"""
import numpy as np


def ink_of(gray):
    """Ink of a grey page: dark pixels (Otsu, or 128 for a page already black and white)."""
    import cv2
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray < (t if 40 < t < 220 else 128)


def split_columns(ink, box, page_w):
    """[box, ...] the columns of one area, right to left (one box when it is one column)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    x0, y0 = max(0, x0), max(0, y0)
    a = ink[y0:y1, x0:x1]
    h, w = a.shape if a.size else (0, 0)
    if w < 0.25 * page_w or h < 40:
        return [box]
    rows = a.sum(1) > max(2, 0.01 * w)
    nrows = max(1, int(rows.sum()))
    if int((rows[1:] & ~rows[:-1]).sum()) + int(rows[0]) < 5:
        return [box]                                   # (fewer than 5 lines: spaces between words may line up)
    share = a[rows].sum(0) / nrows                     # in how many of the text rows each x has ink
    white = share <= 0.03
    rule = share >= 0.75                               # a printed rule between columns: thin and dark all the way
    # a thin rule counts as white when white lies on both sides of it
    k = 0
    while k < w:
        if rule[k]:
            e = k
            while e < w and rule[e]:
                e += 1
            if e - k <= max(4, 0.003 * page_w) and k > 0 and e < w and white[max(0, k - 3):k].all() and white[e:e + 3].all():
                white[k:e] = True
            k = e
        else:
            k += 1
    need = max(10, int(0.007 * page_w))
    cuts, k = [], 0
    while k < w:
        if white[k]:
            e = k
            while e < w and white[e]:
                e += 1
            mid = (k + e) / 2
            if e - k >= need and 0.3 * w <= mid <= 0.7 * w:
                cuts.append((k, e))
            k = e
        else:
            k += 1
    if not cuts:
        return [box]
    edges, prev = [], 0
    for k, e in cuts:
        edges.append((prev, k))
        prev = e
    edges.append((prev, w))
    cols = []
    for a_, b_ in edges:
        if b_ - a_ < 0.1 * w:                          # (a sliver: not a column)
            continue
        sub = a[:, a_:b_]
        if sub.sum() < 0.002 * sub.size:
            continue
        cols.append([x0 + a_, y0, x0 + b_, y1])
    if len(cols) < 2:
        return [box]
    return sorted(cols, key=lambda b: -b[2])


def same_column(a, b, page_h):
    ov = min(a[2], b[2]) - max(a[0], b[0])
    narrow = min(a[2] - a[0], b[2] - b[0])
    wide = max(a[2] - a[0], b[2] - b[0])
    gap = max(a[1], b[1]) - min(a[3], b[3])
    return narrow > 0 and ov >= 0.6 * narrow and narrow >= 0.6 * wide and gap <= 0.03 * page_h


def final_areas(gray, boxes):
    """The page's areas -> its final column boxes (split, joined, no overlaps)."""
    H, W = gray.shape
    ink = ink_of(gray)
    cols = [c for b in boxes for c in split_columns(ink, b, W)]
    cols = [[int(round(v)) for v in c] for c in cols]
    joined = True
    while joined:
        joined = False
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                if same_column(cols[i], cols[j], H):
                    a, b = cols[i], cols[j]
                    cols[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del cols[j]
                    joined = True
                    break
            if joined:
                break
    # a box (nearly) inside another is that one's
    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    def inter(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    k = 0
    while k < len(cols):
        if any(j != k and inter(cols[k], cols[j]) >= 0.8 * area(cols[k]) and area(cols[j]) >= area(cols[k])
               for j in range(len(cols))):
            del cols[k]
        else:
            k += 1
    # overlaps: one box gives way - the one whose whole width the other spans (a side column running into a
    # full-width strip below, a column under a wide top box), else the smaller; it keeps its biggest part outside
    # the other (both its parts above and below, when both are big)
    def overlap(a, b):
        return min(a[2], b[2]) - max(a[0], b[0]) > 0 and min(a[3], b[3]) - max(a[1], b[1]) > 0
    for _ in range(50):
        pair = next(((i, j) for i in range(len(cols)) for j in range(i + 1, len(cols)) if overlap(cols[i], cols[j])), None)
        if pair is None:
            break
        a, b = cols[pair[0]], cols[pair[1]]
        ox = min(a[2], b[2]) - max(a[0], b[0])
        if ox >= 0.9 * (a[2] - a[0]) and not ox >= 0.9 * (b[2] - b[0]):
            g, o = a, b
        elif ox >= 0.9 * (b[2] - b[0]) and not ox >= 0.9 * (a[2] - a[0]):
            g, o = b, a
        else:
            g, o = (a, b) if area(a) <= area(b) else (b, a)
        cuts = [[g[0], g[1], g[2], o[1] - 1], [g[0], o[3] + 1, g[2], g[3]],
                [g[0], g[1], o[0] - 1, g[3]], [o[2] + 1, g[1], g[2], g[3]]]
        cuts = [c for c in cuts if c[2] > c[0] and c[3] > c[1]]
        above = [g[0], g[1], g[2], o[1] - 1] if o[1] - 1 > g[1] else None
        below = [g[0], o[3] + 1, g[2], g[3]] if g[3] > o[3] + 1 else None
        k = cols.index(g)
        if above and below and above[3] - above[1] >= 60 and below[3] - below[1] >= 60 and ox >= 0.9 * (g[2] - g[0]):
            cols[k] = above
            cols.append(below)
        elif cuts:
            cols[k] = max(cuts, key=area)
        else:
            del cols[k]
    return [c for c in cols if c[3] - c[1] >= 20 and c[2] - c[0] >= 20]


def order_key(b):
    """Top first; side by side, the right one first (Hebrew)."""
    return (b[1], -b[2])
