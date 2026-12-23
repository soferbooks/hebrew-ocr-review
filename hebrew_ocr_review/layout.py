"""The whole page's layout, from the picture alone (no OCR): its lines, its columns, and the middle block.

Used by the layout rules (rules.py).  Read wide: every line of the page is found once, so a box can then be made of
whole lines and never cut through one.

1. Ink: Otsu on the page's middle; rows or columns mostly black (the scan's dark edge, a rule down the side) are no
   letters.
2. Gutters: white strips at least about 0.6% of the page wide (and 0.4 of a line's height) that run down at least
   five lines, or a line's height wide that run down three (two columns of a strip of a few lines across the foot):
   the white between columns.  Word gaps (even in a narrow column set wide) do not line up that far, that wide.  Word gaps (even in a narrow column set wide) do not line up for that long.
3. Lines: ink smeared sideways (never across a gutter) into pieces; a piece several lines tall (lines that touch) is
   cut into lines (ocr.segment); pieces on one row with no gutter between them are one line.
4. Each line's slot: the gutters (or the page's edge) just right and left of it.  Lines one under another in the same
   slot, with no wide blank between them, are one column ("block").  A block is cut at a heading (larger letters,
   a short line) and at a printed rule or ornament.
5. The middle block: the page's two outermost long gutters (one each side of the middle, with ink on both their
   sides); where both run, what is between them is the middle (the main text in a page of the Vilna kind).
Nothing here is about one book.
"""
import cv2
import numpy as np

from .ocr import segment


def ink_of(gray):
    h, w = gray.shape
    mid = gray[h // 8: h - h // 8, w // 8: w - w // 8]
    t, _ = cv2.threshold(mid, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = gray < (min(t, 200) if 40 < t < 220 else 128)
    ink[:, ink.mean(0) > 0.5] = False
    ink[ink.mean(1) > 0.5, :] = False
    return ink


def _gutters(ink_s, gw, gh):
    white = (~ink_s).astype(np.uint8)
    wide = cv2.erode(white, np.ones((1, gw), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=1)
    tall = cv2.morphologyEx(wide, cv2.MORPH_OPEN, np.ones((gh, 1), np.uint8))
    return cv2.dilate(tall, np.ones((1, gw), np.uint8)) > 0


def _runs(v):
    """[(start, end)] of the True runs of a 1-D bool array."""
    out, s = [], None
    for i, x in enumerate(list(v) + [False]):
        if x and s is None:
            s = i
        elif not x and s is not None:
            out.append((s, i))
            s = None
    return out


def _is_rule(ink, b, lh=None):
    """A printed rule or an ornament: a row of ink across most of the piece, or a piece much wider than tall whose
    ink is all in a thin band (no letters)."""
    x0, y0, x1, y1 = b
    a = ink[y0:y1, x0:x1]
    if a.size == 0:
        return False
    fr = a.mean(1)
    if (fr > 0.8).sum() >= 2:
        return True
    rows = np.where(a.sum(1) > 0)[0]
    return bool(lh) and len(rows) > 0 and rows[-1] - rows[0] + 1 <= 0.3 * lh and (x1 - x0) >= 6 * (rows[-1] - rows[0] + 1)


class Page:
    def __init__(self, gray):
        self.gray = gray
        H, W = gray.shape
        self.H, self.W = H, W
        self.ink = ink = ink_of(gray)
        f = self.f = 2
        ink_s = cv2.resize(ink.astype(np.uint8), (W // f, H // f), interpolation=cv2.INTER_AREA) > 0
        self.ink_s = ink_s
        gw = max(3, int(0.006 * W) // f)
        # a gutter runs down at least five lines (word gaps in a narrow column set wide line up for two or three):
        # the line height is measured on a first cut made with gutters of 3% of the page's height
        self.gut = _gutters(ink_s, gw, max(10, int(0.03 * H) // f))
        first = self._pieces_height()
        gh = max(10, int(max(0.03 * H, 5 * first)) // f)
        gw = max(gw, int(0.4 * first) // f)            # (and wider than most word gaps of letters that size)
        # a short gutter (three lines: two columns of a strip across the foot) must be wider: a river of word gaps
        # runs that far, never that wide
        self.gut = gut = _gutters(ink_s, gw, gh) | _gutters(ink_s, max(gw, int(1.1 * first) // f),
                                                           max(10, int(3 * first) // f))
        # the text's own extent: the page's white margins are no gutters
        cols = np.where(ink_s.sum(0) > 0.02 * ink_s.shape[0])[0]
        rows = np.where(ink_s.sum(1) > 0.01 * ink_s.shape[1])[0]
        self.body = [int(cols[0]) * f, int(rows[0]) * f, int(cols[-1] + 1) * f, int(rows[-1] + 1) * f] \
            if len(cols) and len(rows) else [0, 0, W, H]
        self.lines = self._lines(gw * f)
        self.lh = float(np.median([l["box"][3] - l["box"][1] for l in self.lines])) if self.lines else 20.0
        self._slots()
        self.blocks = self._blocks()
        self.middle = self._middle()
        # the middle's two long gutters cut every line they run through (a line of the main text set close to a
        # side column, or letters touching across, must not join the two): the lines again, with them as gutters
        m = self.middle
        if m and (m["left"] or m["right"]):
            for g in (m["left"], m["right"]):
                if not g:
                    continue
                # row by row, in the white where it runs (it can wander); where letters touch across it, where it
                # was last seen
                xc = (int(g["x"][0]) + int(g["x"][1])) // 2 // f
                for y in range(int(g["y"][0]) // f, min(self._nar.shape[0], int(g["y"][1]) // f + 1)):
                    xs = np.where(self._nar[y, int(g["x"][0]) // f: int(g["x"][1]) // f + 1])[0]
                    if len(xs):
                        xc = int(g["x"][0]) // f + int(xs.mean())
                    gut[y, max(0, xc - 1): xc + 1] = True
            self.lines = self._lines(gw * f)
            self.lh = float(np.median([l["box"][3] - l["box"][1] for l in self.lines])) if self.lines else 20.0
            self._slots()
            self.blocks = self._blocks()

    def reblock(self, heads=()):
        """The blocks again, with the lines in heads (their "i") taken as headings too (found by their words)."""
        self.blocks = self._blocks(set(heads))

    # ---------------------------------------------------------------- lines
    def _pieces_height(self):
        """The usual height of a line of letters (page pixels), from the pieces of smeared ink."""
        f = self.f
        smear = max(3, int(0.012 * self.W) // f)
        sm = cv2.dilate(self.ink_s.astype(np.uint8), np.ones((1, smear), np.uint8))
        sm[self.gut] = 0
        n, lab, stats, _ = cv2.connectedComponentsWithStats(sm, connectivity=4)
        hs = sorted(int(stats[i][3]) for i in range(1, n) if stats[i][2] > 4 * stats[i][3] and stats[i][3] >= 3)
        return (hs[len(hs) // 2] if hs else 12) * f

    def _lines(self, smear_min):
        f, ink, gray = self.f, self.ink, self.gray
        H, W = self.H, self.W
        smear = max(3, int(0.012 * W) // f)
        sm = cv2.dilate(self.ink_s.astype(np.uint8), np.ones((1, smear), np.uint8))
        sm[self.gut] = 0
        sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(sm, connectivity=4)
        ps = []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            real = int(self.ink_s[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].sum())
            if real < 12 or (w < 4 and h < 4):
                continue
            ps.append((x, y, x + w, y + h, i))
        self._thin = [(x * f, y * f, (x + w) * f, (y + h) * f) for x, y, w, h, a in stats[1:]
                      if h * f <= 10 and w * f >= max(40, 0.05 * W) and w >= 6 * h]
        hs = sorted(p[3] - p[1] for p in ps if p[2] - p[0] > 4 * (p[3] - p[1]))
        lh = hs[len(hs) // 2] if hs else 12
        lines = []
        for x0, y0, x1, y1, i in ps:
            X0, Y0, X1, Y1 = x0 * f, y0 * f, x1 * f, y1 * f
            if y1 - y0 > 1.7 * lh:                        # lines that touch: cut as the OCR step cuts them
                m = cv2.resize((lab[y0:y1, x0:x1] == i).astype(np.uint8), (X1 - X0, Y1 - Y0),
                               interpolation=cv2.INTER_NEAREST) > 0
                g = gray[Y0:Y1, X0:X1].copy()
                g[~m] = 255
                for a, b, c, e, big, cut in segment(g, [0, 0, X1 - X0, Y1 - Y0]):
                    lines.append([X0 + a, Y0 + b, X0 + c, Y0 + e])
            else:
                pad = 4
                lines.append([max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)])
        lines.sort(key=lambda b: (b[1], b[0]))
        merged = True
        while merged:
            merged = False
            for i in range(len(lines)):
                a = lines[i]
                for j in range(i + 1, len(lines)):
                    b = lines[j]
                    if b[1] > a[3]:
                        break
                    ov = min(a[3], b[3]) - max(a[1], b[1])
                    if ov < 0.6 * min(a[3] - a[1], b[3] - b[1]):
                        continue
                    l, r = (a, b) if a[0] < b[0] else (b, a)
                    gx0, gx1 = l[2], r[0]
                    if gx1 - gx0 > 3 * smear * f:
                        continue
                    ym = ((max(a[1], b[1]) + min(a[3], b[3])) // 2) // f
                    if gx1 > gx0 and self.gut[min(ym, self.gut.shape[0] - 1), gx0 // f: max(gx0 // f + 1, gx1 // f)].any():
                        continue
                    lines[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    del lines[j]
                    merged = True
                    break
                if merged:
                    break
        out = []
        for b in lines:
            x0, y0, x1, y1 = [int(v) for v in b]
            if x1 - x0 < 12 or y1 - y0 < 8:
                continue
            sub = ink[y0:y1, x0:x1]
            prof = sub.sum(1)
            rows = np.where(prof > 0.4 * prof.max())[0] if prof.max() else []
            xh = int(rows[-1] - rows[0] + 1) if len(rows) else 0
            rows = np.where(sub.sum(1) > 0)[0]
            thin = len(rows) > 0 and rows[-1] - rows[0] + 1 <= 0.3 * lh * f and x1 - x0 >= 6 * (rows[-1] - rows[0] + 1)
            out.append({"box": [x0, y0, x1, y1], "xh": xh, "rule": _is_rule(ink, [x0, y0, x1, y1], lh * f),
                        "thin": bool(thin)})
        # a thin rule (a short line drawn between two texts of one column) is too thin for a line of letters: kept
        # as a rule, so the blocks are cut at it
        for b in self._thin:
            if not any(o["box"][0] <= (b[0] + b[2]) / 2 <= o["box"][2] and o["box"][1] <= (b[1] + b[3]) / 2 <= o["box"][3]
                       for o in out):
                out.append({"box": [b[0], max(0, b[1] - 3), b[2], min(H, b[3] + 3)], "xh": 0, "rule": True,
                            "thin": True})
        out.sort(key=lambda l: (l["box"][1], l["box"][0]))
        for k, l in enumerate(out):
            l["i"] = k
        return out

    # ---------------------------------------------------------------- slots and blocks
    def _gutter_runs(self, y):
        """The gutters across the row y: [(x0, x1)] in page pixels."""
        f = self.f
        r = min(max(0, y // f), self.gut.shape[0] - 1)
        return [(a * f, b * f) for a, b in _runs(self.gut[r])]

    def _slots(self):
        """Each line's slot: (left edge, right edge) of the white beside it - the gutter or the text's edge."""
        bx0, bx2 = self.body[0], self.body[2]
        for l in self.lines:
            x0, y0, x1, y1 = l["box"]
            ym = (y0 + y1) // 2
            runs = [r for r in self._gutter_runs(ym) if bx0 + 4 < (r[0] + r[1]) / 2 < bx2 - 4]
            left = max((r[1] for r in runs if r[1] <= x0 + 8), default=None)
            right = min((r[0] for r in runs if r[0] >= x1 - 8), default=None)
            l["slot"] = (left if left is not None else bx0, right if right is not None else bx2)

    def _blocks(self, forced=frozenset()):
        """Columns of lines: one under another in the same slot, no wide blank between; cut at headings and rules
        (forced: lines that are headings by their words)."""
        tol = 0.02 * self.W
        lh = self.lh
        open_, done = [], []
        for l in sorted(self.lines, key=lambda l: l["box"][1]):
            best = None
            for c in open_:
                last = c[-1]
                gap = l["box"][1] - last["box"][3]
                if gap > 2.2 * lh or gap < -0.6 * lh:
                    continue
                if abs(l["slot"][0] - c[0]["slot"][0]) <= tol and abs(l["slot"][1] - c[0]["slot"][1]) <= tol:
                    if best is None or gap < best[0]:
                        best = (gap, c)
            if best:
                best[1].append(l)
            else:
                open_.append([l])
            # columns that can take nothing more
            still = []
            for c in open_:
                (still if l["box"][1] - c[-1]["box"][3] <= 2.2 * lh else done).append(c)
            open_ = still
        done += open_
        blocks = []
        for c in done:
            c.sort(key=lambda l: l["box"][1])
            xs = sorted(l["xh"] for l in c if not l["rule"] and l["xh"] > 0)
            body = xs[len(xs) // 2] if xs else 0
            cx0, cx1 = min(l["box"][0] for l in c), max(l["box"][2] for l in c)
            cw = max(1, cx1 - cx0)
            cur = []
            for l in c:
                # a heading: larger letters, one line (not two that touch), white on both its sides (centred, not a
                # justified line of the text, not a paragraph's last line)
                x0, y0, x1, y1 = l["box"]
                head = l["i"] in forced or (bool(body) and len(c) >= 3 and l["xh"] >= 1.4 * body and y1 - y0 <= 2.2 * lh
                                            and x0 - cx0 >= 0.05 * cw and cx1 - x1 >= 0.05 * cw)
                l["head"] = head
                if l["rule"] or head:
                    if cur:
                        blocks.append(cur)
                    cur = []
                    blocks.append([l])
                    continue
                cur.append(l)
            if cur:
                blocks.append(cur)
        blocks = self._join_pieces(blocks)
        blocks = self._split_at_middle(blocks)
        out = []
        for k, ls in enumerate(sorted(blocks, key=lambda b: (b[0]["box"][1], -b[0]["box"][2]))):
            box = [min(l["box"][0] for l in ls), min(l["box"][1] for l in ls),
                   max(l["box"][2] for l in ls), max(l["box"][3] for l in ls)]
            kind = "rule" if len(ls) == 1 and ls[0]["rule"] else ("heading" if len(ls) == 1 and ls[0].get("head") else "text")
            for l in ls:
                l["block"] = k
            out.append({"i": k, "box": box, "lines": ls, "kind": kind, "slot": ls[0]["slot"],
                        "thin": kind == "rule" and bool(ls[0].get("thin"))})
        return out

    def _split_at_middle(self, blocks):
        """No block crosses one of the middle's long gutters on the rows where it runs (rule 1: the main text and a
        side column are never one): its lines left of it, right of it and across it (a line across the foot, below
        the gutter) are parted."""
        m = getattr(self, "middle", None)
        if not m:
            return blocks
        cuts = [g["x"] for g in (m["left"], m["right"]) if g]
        out = []
        for ls in blocks:
            parts = [ls]
            for gx0, gx1 in cuts:
                nxt = []
                for ps in parts:
                    left = [l for l in ps if l["box"][2] <= gx1]          # (ends before the gutter's far side)
                    right = [l for l in ps if l["box"][0] >= gx0 and l["box"][2] > gx1]
                    across = [l for l in ps if l["box"][0] < gx0 and l["box"][2] > gx1]
                    if sum(1 for q in (left, right, across) if q) < 2:
                        nxt.append(ps)
                        continue
                    nxt += [q for q in (left, right, across) if q]
                parts = nxt
            out += parts
        return out

    def _join_pieces(self, blocks):
        """Pieces of one column that a river of word gaps split (a narrow column set wide, a low-resolution scan):
        two text blocks side by side on the same rows with a narrow gap, one of them narrow, are one; a line or two
        split off under a block (a paragraph's last line cut at a wide word gap) inside its width join it."""
        lh = self.lh

        def box(ls):
            return [min(l["box"][0] for l in ls), min(l["box"][1] for l in ls),
                    max(l["box"][2] for l in ls), max(l["box"][3] for l in ls)]

        def rows_match(a, b):
            """The same rows of letters (one line cut in two): most lines of each have one beside them."""
            def share(x, y):
                n = sum(1 for l in x if any(min(l["box"][3], m["box"][3]) - max(l["box"][1], m["box"][1])
                                            >= 0.7 * min(l["box"][3] - l["box"][1], m["box"][3] - m["box"][1]) for m in y))
                return n / max(1, len(x))
            return min(share(a, b), share(b, a)) >= 0.75

        def plain(ls):
            return not any(l["rule"] or l.get("head") for l in ls)

        joined = True
        boxes, plains = [box(b) for b in blocks], [plain(b) for b in blocks]      # (kept, not measured again at each pair)
        while joined:
            joined = False
            for i in range(len(blocks)):
                a = blocks[i]
                if not plains[i]:
                    continue
                A = boxes[i]
                for j in range(len(blocks)):
                    b = blocks[j]
                    if j == i or not plains[j]:
                        continue
                    B = boxes[j]
                    if B[1] - A[3] > 1.0 * lh or A[1] >= B[3]:
                        continue                             # (neither beside it nor right under it)
                    yo = min(A[3], B[3]) - max(A[1], B[1])
                    gap = max(B[0] - A[2], A[0] - B[2])
                    wa, wb = A[2] - A[0], B[2] - B[0]
                    side = yo >= 0.7 * min(A[3] - A[1], B[3] - B[1]) and rows_match(a, b) and \
                        (gap < 0.45 * lh or gap < 0.6 * lh and min(wa, wb) <= 0.4 * (wa + wb))
                    tail = len(b) <= 2 and -0.5 * lh <= B[1] - A[3] <= 1.0 * lh and B[0] >= A[0] - 0.3 * lh \
                        and B[2] <= A[2] + 0.3 * lh and len(a) >= 2 and not any(
                            r["rule"] and A[3] - 2 <= (r["box"][1] + r["box"][3]) / 2 <= B[1] + 2
                            and r["box"][0] < B[2] and r["box"][2] > B[0] for r in self.lines)
                    if side or tail:
                        blocks[i] = sorted(a + b, key=lambda l: (l["box"][1], -l["box"][2]))
                        boxes[i], plains[i] = box(blocks[i]), plain(blocks[i])
                        del blocks[j], boxes[j], plains[j]
                        joined = True
                        break
                if joined:
                    break
        return blocks

    # ---------------------------------------------------------------- the middle
    def _narrow_gutters(self):
        """The gutters between columns of text: on each row, a white run of the gutter mask no wider than about 3%
        of the page with ink on both sides (not a page margin or a blank), joined down the page.
        -> [(x0, x1, y0, y1)] in page pixels, each tall."""
        f = self.f
        # the ink smeared down by about two lines: the white between the lines of a column is closed, the white
        # between columns stays
        k = max(3, int(2.2 * self.lh) // f)
        col = cv2.dilate(self.ink_s.astype(np.uint8), np.ones((k, 1), np.uint8)) > 0
        h, w = col.shape
        nar = np.zeros_like(col)
        minw = max(2, int(0.006 * self.W) // f)
        maxw = max(4, int(0.035 * self.W) // f)
        for y in range(h):
            for a, b in _runs(~col[y]):
                if a > 0 and b < w and minw <= b - a <= maxw:
                    nar[y, a:b] = True
        self._nar = nar
        n, lab, stats, _ = cv2.connectedComponentsWithStats(nar.astype(np.uint8), connectivity=8)
        comps = [list(stats[i][:4]) for i in range(1, n) if stats[i][3] * f >= 0.03 * self.H]
        comps = [(x * f, (x + cw) * f, y * f, (y + ch) * f) for x, y, cw, ch in comps]
        # pieces of one gutter (broken by a heading's white, a line across): joined when they overlap sideways
        comps.sort(key=lambda c: c[2])
        groups = []
        for c in comps:
            for gr in groups:
                if min(gr["x1"], c[1]) - max(gr["x0"], c[0]) > 0:
                    gr["parts"].append(c)
                    gr["x0"], gr["x1"] = min(gr["x0"], c[0]), max(gr["x1"], c[1])
                    break
            else:
                groups.append({"x0": c[0], "x1": c[1], "parts": [c]})
        out = []
        for gr in groups:
            ps = gr["parts"]
            out.append({"x": (gr["x0"], gr["x1"]), "y": (min(p[2] for p in ps), max(p[3] for p in ps)),
                        "run": sum(p[3] - p[2] for p in ps), "parts": ps})
        return out

    def _middle(self):
        """The middle block: between the long gutters each side of the page's middle (the longest each side; where a
        side has none - no long column on that side - the text's own edge), on the rows where they run.  -> {"box": its bounding box, "rows": [(y0, y1, x0, x1)]}."""
        gs = [g for g in self._narrow_gutters() if g["run"] >= 0.25 * self.H]
        self.long_gutters = gs
        if not gs or not self.lines:
            return None
        tx0 = float(np.percentile([l["box"][0] for l in self.lines], 2))
        tx1 = float(np.percentile([l["box"][2] for l in self.lines], 98))
        mid, tw = (tx0 + tx1) / 2, tx1 - tx0
        # (a side column is narrow: its gutter lies within 31% of the text's width from its edge; a gutter further in
        # is inside the main text - two columns of it side by side)
        left = [g for g in gs if (g["x"][0] + g["x"][1]) / 2 < mid - 0.12 * tw and g["x"][0] - tx0 <= 0.31 * tw]
        right = [g for g in gs if (g["x"][0] + g["x"][1]) / 2 > mid + 0.12 * tw and tx1 - g["x"][1] <= 0.31 * tw]
        lg = max(left, key=lambda g: g["run"]) if left else None       # (a river of word gaps runs short)
        rg = max(right, key=lambda g: g["run"]) if right else None
        if lg and rg and min(lg["run"], rg["run"]) < 0.4 * max(lg["run"], rg["run"]):
            if lg["run"] < rg["run"]:                  # (one side has a long column, the other only a short one)
                lg = None
            else:
                rg = None
        if not lg and not rg:
            return None
        ys = [g["y"] for g in (lg, rg) if g]
        y0, y1 = min(y[0] for y in ys), max(y[1] for y in ys)
        rows, step = [], 8
        for y in range(int(y0), int(y1), step):
            lc = bool(lg) and lg["y"][0] <= y <= lg["y"][1]
            rc = bool(rg) and rg["y"][0] <= y <= rg["y"][1]
            if not lc and not rc:
                continue
            x0 = lg["x"][1] if lg else tx0
            x1 = rg["x"][0] if rg else tx1
            if (lg and not lc) or (rg and not rc):
                continue                               # (above or below one side's column: not the middle)
            rows.append((y, y + step, int(x0), int(x1)))
        if len(rows) * step < 0.15 * self.H:
            return None
        box = [min(r[2] for r in rows), rows[0][0], max(r[3] for r in rows), rows[-1][1]]
        return {"box": box, "rows": rows, "left": lg, "right": rg}

    def in_middle(self, box):
        """The share of a box inside the middle block."""
        m = self.middle
        if not m:
            return 0.0
        inter = 0
        for y0, y1, x0, x1 in m["rows"]:
            inter += max(0, min(y1, box[3]) - max(y0, box[1])) * max(0, min(x1, box[2]) - max(x0, box[0]))
        area = max(1, (box[2] - box[0]) * (box[3] - box[1]))
        return inter / area
