"""Straight outlines with steps round a text's lines.

A text of a crowded page is seldom one box: its column turns narrower beside a neighbour and wide again under it.  Its
lines that stand under one another are one shape; each side is a straight line down, moved (a step) only where the rows
after it really stand elsewhere.  A short last line or an indented first one makes no step, and neither does one word that
sticks out.
"""
import numpy as np

STEP, MOST = 2.6, 2.                           # (what a step costs, and the most one row can cost, in rows)


def side(edges, weight, lh, sign):
    """The rows' edges on one side (left: sign -1, right: 1) -> where the straight line stands beside each row."""
    v, w = np.asarray(edges, float), np.asarray(weight, float)
    x = np.array(sorted(set(np.round(v / (.35 * lh)).astype(int)))) * .35 * lh
    d = (v[:, None] - x[None]) * sign / lh                             # over 0: the row sticks out
    cost = np.where(d > 0, np.minimum(1.6 * d, MOST), np.minimum(-.8 * d, .55 * MOST)) * w[:, None]
    best, back = cost[0].copy(), []
    for r in range(1, len(v)):
        m = best.argmin()
        back.append(np.where(best <= best[m] + STEP, np.arange(len(x)), m))
        best = cost[r] + np.minimum(best, best[m] + STEP)
    at = [int(best.argmin())]
    for b in back[::-1]:
        at.append(int(b[at[-1]]))
    at, out, s = at[::-1], np.zeros(len(v)), 0
    while s < len(at):                                                 # each stretch then hugs its own rows
        e = s
        while e < len(at) and at[e] == at[s]:
            e += 1
        near = v[s:e][abs(v[s:e] - x[at[s]]) < .8 * lh]
        out[s:e] = (near.max() if sign > 0 else near.min()) if len(near) else x[at[s]]
        s = e
    return out


def rows(boxes, column=None):
    """Boxes of lines -> rows [l, t, r, b, [their numbers]]: the pieces of one row joined, never of two columns."""
    out = []
    for i in sorted(range(len(boxes)), key=lambda i: boxes[i][1] + boxes[i][3]):
        b = boxes[i]
        for r in out[:-7:-1]:
            if column is not None and column[i] != column[r[4][0]]:
                continue
            if min(b[3], r[3]) - max(b[1], r[1]) > .5 * min(b[3] - b[1], r[3] - r[1]) \
                    and max(b[0], r[0]) - min(b[2], r[2]) < 1.6 * (b[3] - b[1]):
                r[:4] = min(r[0], b[0]), min(r[1], b[1]), max(r[2], b[2]), max(r[3], b[3])
                r[4].append(i)
                break
        else:
            out.append([*b, [i]])
    return out


def shapes(boxes, column=None):
    """column: each line's column, any number.  -> [{"rows": [[l, t, r, b]] straight and touching, one for each stretch, "lines": [numbers]}]"""
    rs = rows(boxes, column)
    if not rs:
        return []
    lh, groups = float(np.median([r[3] - r[1] for r in rs])), []
    for r in rs:
        best = None
        for g in groups:
            q = g[-1]
            o = min(r[2], q[2]) - max(r[0], q[0])
            if r[1] - q[3] < 1.7 * lh and o > .25 * min(r[2] - r[0], q[2] - q[0]) and (best is None or o > best[0]):
                best = (o, g)
        if best:
            best[1].append(r)
        else:
            groups.append([r])
    out = []
    for g in groups:
        w = np.minimum(1, np.array([r[2] - r[0] for r in g]) / (3 * lh)) + .1
        left, right = side([r[0] for r in g], w, lh, -1), side([r[2] for r in g], w, lh, 1)
        y = [g[0][1]] + [(a[3] + b[1]) / 2 for a, b in zip(g, g[1:])] + [g[-1][3]]
        t = []
        for k in range(len(g)):
            if t and t[-1][0] == left[k] and t[-1][2] == right[k]:
                t[-1][3] = y[k + 1]
            else:
                t.append([left[k], y[k], right[k], y[k + 1]])
        out.append({"rows": t, "lines": [i for r in g for i in r[4]]})
    return out


def poly(rs):
    """The stretches' outline: [[x, y]] round them all."""
    return [p for l, t, r, b in rs for p in ([r, t], [r, b])] + [p for l, t, r, b in rs[::-1] for p in ([l, b], [l, t])]
