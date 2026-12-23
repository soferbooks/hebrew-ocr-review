"""Snap boxes to whole lines: a box drawn (by a person or a program) a little short of its text is grown to take in
whole lines of text at its top and bottom, and its sides are moved out where they cut through the ends of its lines.

The top and bottom go out line by line, as long as the next line beyond is more of the same text: letters of the
same size, an ordinary gap from the line before, not running out of the box's column across the gap beside it.
They stop at
  - a printed rule or an ornament (a row of ink across most of the width, or a band of solid ink),
  - a heading or the main text (larger letters), or a wide blank (the end of the block),
  - a box given as a stop (another text's block, its heading, another box of the page),
  - the page's edge,
  - at the bottom, a catchword (a short word at the left end under the last line: the next page's first word).
The new edge is in the white gap beyond the last line taken.  A box is only ever made larger.  Where two boxes of a
page then overlap, they are parted at the white gap between their lines (a line that runs wider than the narrow box
belongs to the wide one), so no line is read twice.

Nothing here is about one book.  The project file's printing turns it on with "areas": {..., "snap_lines": true}
(optionally "snap_stops": a file {page id: [[l, t, r, b], ...]} of boxes not to grow into).
"""
import numpy as np

from .ocr import segment


DEBUG = False
VERSION = 15                     # (a change to the rule: boxes kept by a caller are worked out again)


def _ink(gray):
    import cv2
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray < (t if 40 < t < 220 else 128)


def _inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _is_rule(ink, x0, x1, y0, y1):
    """A printed rule or an ornament between rows y0 and y1 (in the columns x0..x1): rows of ink across most of the
    width, or a band of nearly solid ink."""
    if y1 <= y0 or x1 <= x0:
        return False
    a = ink[y0:y1, x0:x1]
    fr = a.mean(1)
    run = best = 0
    for v in fr:
        run = run + 1 if v > 0.85 else 0
        best = max(best, run)
    return best >= 2


def _valley(prof, b0, b1, hb, down):
    """Where a band of ink too tall for one line is two lines that touch: the row with least ink about a line's
    height from its near end (the top when going down), if it is clearly lower than the letters' rows; else None."""
    if b1 - b0 < 1.3 * hb:
        return None
    p = np.convolve(prof[b0:b1].astype(float), np.ones(3) / 3, mode="same")
    lo, hi = (int(0.6 * hb), int(1.4 * hb)) if down else (len(p) - int(1.4 * hb), len(p) - int(0.6 * hb))
    lo, hi = max(int(0.25 * hb), lo), min(len(p) - int(0.25 * hb), hi)
    if hi <= lo:
        return None
    k = lo + int(np.argmin(p[lo:hi]))
    return b0 + k if p[k] <= 0.35 * np.median(p[p > 0]) else None


def _lines(gray, ink, box, reach):
    """The lines in the box's columns from `reach` above it to `reach` below: [(x0, y0, x1, y1, big)]."""
    H = gray.shape[0]
    l, t, r, b = box
    return [(a, y0, c, y1, big) for a, y0, c, y1, big, _ in segment(gray, [l, max(0, t - reach), r, min(H, b + reach)])]


def snap_box(gray, box, stops=(), ink=None, max_up=1, max_down=2, side=True):
    """One box grown to whole lines (see the module's text), at most max_up lines above and max_down below (a box a
    little short; more is a different matter, and the same letters beyond may well be another text).  -> (new box,
    {"up": lines taken above, "down": below, "why_up": why it stopped, "why_down": ...})."""
    ink = _ink(gray) if ink is None else ink
    H, W = gray.shape
    l, t, r, b = [int(round(v)) for v in box]
    l, t, r, b = max(0, l), max(0, t), min(W, r), min(H, b)
    gray0, box0 = gray, [l, t, r, b]
    if stops:                   # (what is in a stop is not looked at: whited out, except inside the box itself)
        gray, ink = gray.copy(), ink.copy()
        for st in stops:
            x0, y0, x1, y1 = [int(round(v)) for v in st]
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 <= x0 or y1 <= y0:
                continue
            keep = gray[max(t, y0):min(b, y1), max(l, x0):min(r, x1)].copy()
            kink = ink[max(t, y0):min(b, y1), max(l, x0):min(r, x1)].copy()
            gray[y0:y1, x0:x1] = 255
            ink[y0:y1, x0:x1] = False
            if keep.size:
                gray[max(t, y0):min(b, y1), max(l, x0):min(r, x1)] = keep
                ink[max(t, y0):min(b, y1), max(l, x0):min(r, x1)] = kink
    info = {"up": 0, "down": 0, "why_up": "", "why_down": ""}
    if r - l < 20 or b - t < 10:
        return [l, t, r, b], info
    inner = [s for s in segment(gray, [l, t, r, b]) if not s[4]]
    if not inner:
        return [l, t, r, b], info
    hs = sorted(s[3] - s[1] for s in inner)
    hm = hs[len(hs) // 2]                          # (a line's height here, its padding included)
    edge = max(4, int(0.012 * W))                  # (nothing is taken this close to the page's edge)
    # the sides: where the box's side cuts through the ends of its lines, out to the white gap after them
    if side:
        rows = np.zeros(H, bool)
        for s in inner:
            rows[s[1]:s[3]] = True
        reach_x = int(0.05 * W)
        gapw = max(8, int(0.5 * hm))

        def out(x, step):
            col = ink[rows, :]
            n, white = 0, 0
            while 0 + edge < x + step < W - edge and n < reach_x:
                x += step
                n += 1
                if col[:, x].sum() <= 1:
                    white += 1
                    if white >= gapw:
                        return x - step * (white - 1) + step * min(white - 1, 3)
                else:
                    white = 0
            return None
        if ink[rows, max(0, l):l + 2].sum() > 2:
            nl = out(l, -1)
            if nl is not None and not any(_inter([nl, t, l, b], s) for s in stops):
                l = nl
        if ink[rows, r - 2:min(W, r)].sum() > 2:
            nr = out(r, +1)
            if nr is not None and not any(_inter([r, t, nr, b], s) for s in stops):
                r = nr
    bw = r - l
    span = max(30, int(0.03 * W))                  # (the strip beside the box: a gap between columns, or not)
    prof = ink[:, l:r].sum(1)
    thr = max(2, int(0.004 * bw))

    def body(s):
        """The rows of a line that have its letters (its box has some padding): (first, last + 1)."""
        rows = np.where(prof[s[1]:s[3]] > thr)[0]
        return (s[1] + int(rows[0]), s[1] + int(rows[-1]) + 1) if len(rows) else (s[1], s[3])

    def beside(y0, y1):
        a = ink[y0:y1, max(0, l - span):max(0, l - 4)]
        c = ink[y0:y1, min(W, r + 4):min(W, r + span)]
        return (a.mean() if a.size else 0, c.mean() if c.size else 0)
    reach = int((max(max_up, max_down) + 1) * hm * 1.3)
    around = _lines(gray, ink, [l, t, r, b], reach)
    lines_in = sorted([s for s in around if t <= (s[1] + s[3]) / 2 <= b and not s[4]], key=lambda s: s[1]) or inner
    bodies = [body(s) for s in lines_in]
    bh = sorted(e - a for a, e in bodies)
    hb = bh[len(bh) // 2]                          # (the height of a line's letters here)
    gaps = sorted(max(0, q[0] - p[1]) for p, q in zip(bodies, bodies[1:]))
    gap_ok = max(0.5 * hb, 2.2 * gaps[len(gaps) // 2] + 0.15 * hb) if gaps else 0.4 * hb
    # (the strips beside the box: a side whose strip is white beside the box's own lines is a gap between columns or
    # the margin; a line with ink there runs out of the column)
    sides = [sorted(beside(*bd)[k] for bd in bodies) for k in (0, 1)]
    beside_ok = [max(0.02, 3 * v[len(v) // 2]) if v[len(v) // 2] < 0.03 else None for v in sides]

    def gap_in(a, c, y0, y1):
        """The widest white gap between letters inside a line (from ink to ink) in the middle of the box."""
        cols = ink[y0:y1, max(a, l):min(c, r)].any(0)
        xs = np.where(cols)[0]
        if len(xs) < 2:
            return 0
        d = np.diff(xs)
        mid = (xs[:-1] + max(a, l) > l + 0.15 * bw) & (xs[1:] + max(a, l) < r - 0.15 * bw)
        return int(d[mid].max()) - 1 if mid.any() else 0
    ig = sorted(gap_in(s[0], s[2], *bd) for s, bd in zip(lines_in, bodies) if (s[2] - s[0]) > 0.8 * bw)
    inner_gap = ig[len(ig) // 2] if ig else 0
    if inner_gap > max(25, 0.6 * hb):              # (the box's own lines are two texts side by side: not grown)
        max_up = max_down = 0

    # (a line's own width: its letters, not a rule down the side or the scan's dark edge, nor a speck)
    rule_cols = ink[max(0, t - reach):min(H, b + reach), l:r].mean(0) > 0.5

    def extent(s, end=None):
        """Where a line's letters run, right to left; end='low' or 'high': only its lowest or highest line's worth (a
        band that is two lines run together)."""
        b0, b1 = body(s)
        if end and b1 - b0 > 1.3 * hb:
            # (the letters of a line fill its lowest and highest rows; a third of a line's height is enough to see
            # whether the last line is full or a word or two)
            b0, b1 = (int(b1 - 0.35 * hb), b1) if end == "low" else (b0, int(b0 + 0.35 * hb))
        cols = ink[b0:b1, l:r].sum(0) >= 2
        cols &= ~rule_cols
        xs = np.where(cols)[0]
        if not len(xs):
            return (s[0], s[2])
        # (groups of letters less than a line's height apart; a group narrower than half a line's height is a speck)
        groups, g0, prev = [], xs[0], xs[0]
        for x in xs[1:]:
            if x - prev > hb:
                groups.append((g0, prev))
                g0 = x
            prev = x
        groups.append((g0, prev))
        keep = [g for g in groups if g[1] - g[0] >= 0.5 * hb] or groups
        return (l + int(keep[0][0]), l + int(keep[-1][1]) + 1)
    ws = sorted(extent(s)[1] - extent(s)[0] for s in lines_in)
    full = ws[len(ws) // 2]                        # (the width of a full line here)
    tr = sorted(extent(s)[1] for s in lines_in)[len(lines_in) // 2]       # (where the lines start, at the right,
    tl = sorted(extent(s)[0] for s in lines_in)[len(lines_in) // 2]       # and end, at the left)

    def accept(s, last, down):
        """Why s, the next line beyond `last`, is not taken ('' if it is)."""
        if DEBUG:
            print("  cand", s, body(s), extent(s), "last", body(last), extent(last), "full", full, "hb", hb, "gap_ok", gap_ok)
        a, y0, c, y1, big = s
        b0, b1 = body(s)
        l0, l1 = body(last)
        ea, ec = extent(s)
        la, lc = extent(last, "low" if down else "high")
        if b0 < edge or b1 > H - edge:
            return "the page's edge"
        if big or (b1 - b0) > 1.35 * hb:
            # (two lines that touch, cut as one: the nearer is looked at alone)
            k = _valley(prof, b0, b1, hb, down)
            if k is None:
                return "larger letters (a heading or the main text)"
            def piece(y0, y1):
                cols = np.where(ink[y0:y1, a:c].sum(0) > 0)[0]
                return (a + int(cols[0]), y0, a + int(cols[-1]) + 1, y1, False) if len(cols) else (a, y0, c, y1, False)
            return ("split", piece(b0, k), piece(k, b1)) if down else ("split", piece(k, b1), piece(b0, k))
        if (b1 - b0) < 0.4 * hb:
            return "a rule or a speck"
        if (b1 - b0) < 0.7 * hb and (c - a) > 0.5 * bw:
            return "smaller letters (another text)"
        gap = (b0 - l1) if down else (l0 - b1)
        if gap > gap_ok:
            return "a blank (the end of the block)"
        g0, g1 = (l1, b0) if down else (b1, l0)
        if _is_rule(ink, l, r, g0, g1) or _is_rule(ink, l, r, b0, b1):
            return "a printed rule"
        if ink[b0:b1, a:c].mean() > 0.45 and (c - a) > 3 * (b1 - b0):
            return "an ornament"
        mid = ((a + c) / 2, (b0 + b1) / 2)
        for st in stops:
            if st[0] <= mid[0] <= st[2] and st[1] <= mid[1] <= st[3] or _inter([a, b0, c, b1], st) > 0.3 * (c - a) * (b1 - b0):
                return "another box"
        if any(ok is not None and v > ok for v, ok in zip(beside(b0, b1), beside_ok)):
            return "a line running out of the column"
        if down and ec < l + 0.5 * bw:                # (a line of the text starts at the right, or is set in the middle)
            return "a catchword"
        if down and ec < tr - 0.15 * full and ea - tl < 0.1 * full:
            return "not a line of this text (it does not start at the right)"
        # a short line in the middle: going up, a heading; going down, after the block's last line (set in the
        # middle), nothing more of it
        if not down and (ec - ea) < 0.6 * bw and ea > l + 0.15 * bw and ec < r - 0.15 * bw:
            return "a heading (a short line in the middle)"
        # (the glosses of a block run on, each line full: a shorter line ends the block)
        if down and (lc - la) < 0.92 * full:
            return "the block ended (its last line short)"
        if not down and (ec - ea) < 0.92 * full:
            return "a short line (the end of something else)"
        if gap_in(a, c, b0, b1) > max(25, 0.6 * hb, 2 * inner_gap):
            return "two columns (a gap between columns in the line)"
        return ""

    def gap_row(y0, y1):
        """The whitest row between y0 and y1 (the middle one of the whitest)."""
        if y1 <= y0 + 1:
            return y0
        p = prof[y0:y1]
        k = np.where(p == p.min())[0]
        return y0 + int(k[len(k) // 2])
    m0, m1 = (lines_in[0][1] + lines_in[0][3]) / 2, (lines_in[-1][1] + lines_in[-1][3]) / 2
    above = sorted([s for s in around if (s[1] + s[3]) / 2 < m0 and not (t <= (s[1] + s[3]) / 2 <= b)],
                   key=lambda s: -(s[1] + s[3]))
    below = sorted([s for s in around if (s[1] + s[3]) / 2 > m1 and not (t <= (s[1] + s[3]) / 2 <= b)],
                   key=lambda s: s[1] + s[3])
    cur, stop_up = lines_in[0], None
    above = list(above)
    while above:
        s = above.pop(0)
        why = accept(s, cur, False) if info["up"] < max_up else "as far as it goes"
        if isinstance(why, tuple):
            above[:0] = [why[1], why[2]]
            continue
        if why:
            info["why_up"], stop_up = why, s
            break
        cur = s
        info["up"] += 1
    top_b = body(cur)[0]
    if stop_up is not None and body(stop_up)[1] < top_b:
        nt = gap_row(max(body(stop_up)[1], top_b - int(1.5 * hb)), top_b)
    else:
        nt = top_b - int(0.35 * hb)
    cur, stop_dn = lines_in[-1], None
    below = list(below)
    while below:
        s = below.pop(0)
        why = accept(s, cur, True) if info["down"] < max_down else "as far as it goes"
        if isinstance(why, tuple):
            below[:0] = [why[1], why[2]]
            continue
        if why:
            info["why_down"], stop_dn = why, s
            break
        cur = s
        info["down"] += 1
    bot_b = body(cur)[1]
    if stop_dn is not None and body(stop_dn)[0] > bot_b:
        nb = gap_row(bot_b, min(body(stop_dn)[0], bot_b + int(1.5 * hb))) + 1
    else:
        nb = bot_b + int(0.35 * hb)
    if info["up"] == 0 and t < top_b:              # (the edge is in the white beyond its first line already)
        nt = t
    if info["down"] == 0 and b > bot_b:
        nb = b
    nt, nb = max(nt, edge), min(nb, H - edge)
    for st in stops:            # (never into a stop: the edge goes back to it, or, where the stop is drawn loosely
        if min(r, st[2]) - max(l, st[0]) > 0:             # over the line taken, to the line's letters)
            if st[1] < top_b and st[3] > nt:
                nt = min(st[3] + 1, top_b)
            if st[3] > bot_b and st[1] < nb:
                nb = max(st[1] - 1, bot_b)
    # (never more than the lines allowed: where the lines about the box could not be told apart, cut as one tall
    # band, that side is left as drawn)
    if t - nt > (max_up + 1) * hm:
        nt, info["up"], info["why_up"] = t, 0, "the lines could not be told apart"
    if nb - b > (max_down + 1) * hm:
        nb, info["down"], info["why_down"] = b, 0, "the lines could not be told apart"
    out = [l, min(t, nt), r, max(b, nb)]
    # (the grown box must still cut into lines: where it is cut as one tall band (something beyond runs into its
    # lines), it stays as drawn)
    tall = lambda bx: any(not s[4] and s[3] - s[1] > 2.2 * hm for s in segment(gray0, bx))
    if out != list(box0) and tall(out) and not tall(box0):
        info.update(up=0, down=0, why_up="the grown box would not cut into lines", why_down="")
        return list(box0), info
    return out, info


def part_overlaps(gray, boxes, ink=None, near=20, pieces=False):
    """Boxes of one page that overlap (or nearly touch, one over the other) are parted at the white gap between
    their lines: the upper one ends where the lower one starts.  Where one is wider (lines across the page under a
    column), a line that runs out of the narrower box belongs to the wider one.  A box inside another is left out:
    it comes back empty ([x, y, x, y]; the caller drops it).  Where the lower, wide box has lines of its own beside
    the narrow one in the band they share (a column ending lower than the one beside it), that part becomes a box of
    its own, read before the rest.  -> the boxes, in the same order (pieces=True: for each box a list of its pieces,
    in reading order)."""
    ink = _ink(gray) if ink is None else ink
    bx = [list(b) for b in boxes]
    extra = {}
    for i in range(len(bx)):
        for j in range(len(bx)):
            u, d = bx[i], bx[j]
            if i == j or min(u[2], d[2]) - max(u[0], d[0]) <= 0 or u[2] <= u[0] or d[2] <= d[0]:
                continue
            # one inside the other: the inner one is left out (its lines are the outer one's), the outer one taking in
            # what little of it was outside
            small, big = (u, d) if (u[2] - u[0]) * (u[3] - u[1]) <= (d[2] - d[0]) * (d[3] - d[1]) else (d, u)
            if _inter(u, d) >= 0.85 * max(1, (small[2] - small[0]) * (small[3] - small[1])):
                big[1], big[3] = min(big[1], small[1]), max(big[3], small[3])
                small[:] = [small[0], small[1], small[0], small[1]]
                continue
            if not (u[1] < d[1] or (u[1] == d[1] and i < j)) or d[1] - u[3] > near or u[3] >= d[3]:
                continue
            wide, narrow = (u, d) if (u[2] - u[0]) >= (d[2] - d[0]) else (d, u)
            # side by side rather than one over the other (the band they share is most of the wide box, which does not
            # go on below the narrow one; the narrow one at its end): the wide one is cut back to beside the narrow one
            if min(u[3], d[3]) - max(u[1], d[1]) > 0.6 * (wide[3] - wide[1]) and wide[3] <= narrow[3] + 30:
                if narrow[2] >= wide[2] - 20 and narrow[0] - wide[0] > 0.2 * (wide[2] - wide[0]):
                    wide[2] = narrow[0] - 1
                    continue
                if narrow[0] <= wide[0] + 20 and wide[2] - narrow[2] > 0.2 * (wide[2] - wide[0]):
                    wide[0] = narrow[2] + 1
                    continue
            nw = narrow[2] - narrow[0]
            cut = None
            if (wide[2] - wide[0]) > 1.15 * nw:
                y0, y1 = max(u[1], min(d[1], u[3]) - 150), min(d[3], max(d[1], u[3]) + 150)
                segs = [sg for sg in segment(gray, [wide[0], y0, wide[2], y1]) if not sg[4]]
                lo, hi = min(d[1], u[3]), max(d[1], u[3])
                segs = [sg for sg in segs if lo - 40 <= (sg[1] + sg[3]) / 2 <= hi + 40]
                # (a line runs out of the narrow box when the strip beside it, white beside the narrow box's other
                # lines (the gap between columns), has its ink; text of the column beside at the same height does not)
                W = gray.shape[1]
                span = max(30, int(0.03 * W))
                own = [sg for sg in segment(gray, narrow) if not sg[4] and not (lo - 40 <= (sg[1] + sg[3]) / 2 <= hi + 40)]
                rows = np.zeros(gray.shape[0], bool)
                for sg in own:
                    rows[sg[1]:sg[3]] = True

                def gutter(x0, x1):
                    """The widest run of white columns (beside the narrow box's own lines) between x0 and x1."""
                    if x1 <= x0 or not rows.any():
                        return None
                    white = ink[rows, x0:x1].sum(0) == 0
                    best, run, end = 0, 0, None
                    for k, v in enumerate(white):
                        run = run + 1 if v else 0
                        if run > best:
                            best, end = run, k + 1
                    return (x0 + end - best + 2, x0 + end - 2) if best >= 10 else None
                strips = []
                if wide[0] < narrow[0] - 0.05 * nw:
                    strips.append(gutter(max(0, narrow[0] - span), min(W, narrow[0] + 10)))
                if wide[2] > narrow[2] + 0.05 * nw:
                    strips.append(gutter(max(0, narrow[2] - 10), min(W, narrow[2] + span)))
                strips = [x for x in strips if x]

                def side_ink(sg):
                    return max((ink[sg[1]:sg[3], x0:x1].mean() if x1 > x0 else 0) for x0, x1 in strips)
                ref = sorted(side_ink(sg) for sg in own) if strips else []
                if segs and strips and (not ref or ref[len(ref) // 2] < 0.02):
                    is_wide = [side_ink(sg) > 0.03 for sg in segs]
                else:
                    segs = []
                if segs:
                    if wide is d:          # the lower box is the wide one: it starts at its first wide line
                        k = next((n for n, w in enumerate(is_wide) if w), None)
                        if k is None:
                            cut = max(hi, segs[-1][3])
                        else:
                            cut = segs[k][1] if k == 0 else (segs[k - 1][3] + segs[k][1]) // 2
                            cut = min(cut, segs[k][1] + int(0.15 * (segs[k][3] - segs[k][1])))
                    else:                  # the upper box is the wide one: it ends after its last wide line
                        k = next((n for n in range(len(segs) - 1, -1, -1) if is_wide[n]), None)
                        if k is None:
                            cut = min(lo, segs[0][1])
                        else:
                            cut = segs[k][3] if k == len(segs) - 1 else (segs[k][3] + segs[k + 1][1]) // 2
            if cut is None:
                if u[3] <= d[1]:           # (the same width, not overlapping: nothing to part)
                    continue
                y0, y1 = d[1], min(u[3], d[3])
                x0, x1 = max(u[0], d[0]), min(u[2], d[2])
                prof = ink[y0:y1, x0:x1].sum(1)
                k = np.where(prof == prof.min())[0]
                cut = y0 + int(k[len(k) // 2])
            lo, hi = min(d[1], u[3]), max(d[1], u[3])  # (only ever within the band they share)
            cut = min(max(cut, lo), hi)
            if wide is d and cut - d[1] > 20:
                if narrow[2] >= wide[2] - 20 and narrow[0] - wide[0] > 0.2 * (wide[2] - wide[0]):
                    side = [wide[0], d[1], narrow[0] - 10, cut]
                elif narrow[0] <= wide[0] + 20 and wide[2] - narrow[2] > 0.2 * (wide[2] - wide[0]):
                    side = [narrow[2] + 10, d[1], wide[2], cut]
                else:
                    side = None
                if side and any(not sg[4] for sg in segment(gray, side)):
                    extra.setdefault(j, []).append(side)
            u[3], d[1] = cut, cut
    if pieces:
        return [extra.get(n, []) + [b] for n, b in enumerate(bx)]
    return bx


def snap_page(gray, boxes, stops=(), max_up=1, max_down=2):
    """Every box of a page snapped (the page's other boxes and the stops are not grown into), then overlaps parted.
    -> ([the pieces of each box: a list of boxes in reading order, most often one; none for a box left out],
    [info of each])."""
    ink = _ink(gray)
    out, infos = [], []
    for i, b in enumerate(boxes):
        others = [list(o) for k, o in enumerate(boxes) if k != i and _inter(o, b) == 0]
        # (a box right under another (lines across the page under a column) starts where that one ends: the line
        # above it is the other's, or beside it)
        under = any(min(b[2], o[2]) > max(b[0], o[0]) and -20 <= b[1] - o[3] <= 0.06 * gray.shape[1]
                    for k, o in enumerate(boxes) if k != i)
        nb, info = snap_box(gray, b, list(stops) + others, ink=ink, max_up=0 if under else max_up, max_down=max_down)
        out.append(nb)
        infos.append(info)
    return part_overlaps(gray, out, ink=ink, pieces=True), infos


def apply(pr, pages, final, log=print, skip=()):
    """The project's option: for each printing with "areas": {"snap_lines": true}, the program's boxes on every page
    (not those the user drew: theirs only parted where they overlap) snapped to whole lines.  "snap_stops": a file
    {page id: [[l, t, r, b], ...]} of boxes not to grow into (another text's blocks and headings).  Changes final in
    place."""
    import json
    import os

    from PIL import Image
    n = 0
    for p in pr["printings"]:
        opt = p.get("areas", {})
        if not opt.get("snap_lines"):
            continue
        stops = {}
        if opt.get("snap_stops"):
            stops = json.load(open(pr.path(opt["snap_stops"]), encoding="utf8"))
            stops = stops.get("pages", stops)
        for g in pages:
            f = final.get(g["id"])
            if g["printing"] != p["key"] or not f or not f["regions"] or g["id"] in skip:
                continue           # (skip: pages whose boxes the layout rules made: rules.py)
            plain = [r for r in f["regions"] if not r.get("poly")]
            if not plain:
                continue
            gray = np.array(Image.open(g["png"]).convert("L"))
            boxes = [r["box"] for r in plain]
            if f.get("edited"):
                new = part_overlaps(gray, boxes, pieces=True)
            else:
                new, _ = snap_page(gray, boxes, stops.get(g["id"], []))
            regs = []
            for r, ps in zip(plain, new):
                ps = [[int(v) for v in b] for b in ps if b[2] > b[0] and b[3] > b[1]]
                n += [r["box"]] != ps
                regs += [dict(r, box=b) for b in ps]
            f["regions"] = regs + [r for r in f["regions"] if r.get("poly")]
    if n:
        log(f"areas: {n} boxes snapped to whole lines")
