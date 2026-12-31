"""A leaning or curved page made straight, before anything is looked for on it.

Paper lies curved under a camera: the rows lean differently at the page's two sides, so turning the whole page is not
enough.  The lean is measured in tiles over the page (the slope that makes the tile's rows of ink sharpest), a smooth
surface is laid through the tiles (a tile that disagrees, a picture or a heading, is let go), and every column of dots
is moved up or down by it.  A page that is straight already comes back as it was, the same dots."""
import cv2
import numpy as np

WIDTH = 1650            # the page is measured at this width
STRIP = 11              # columns of dots taken together
SLOPES = np.arange(-0.07, 0.0701, 0.001)
LEAST = 0.0015          # a lean under this (1.5 dots in a thousand) over the whole page is left alone


def _terms(x, y):
    """The lean's surface: across the page up to a curve that turns twice, up and down the page a steady change."""
    return np.stack([np.ones_like(x), x, x * x, y, x * y], -1)


def tiles(gray, nx=9, ny=9):
    """[(x, y, slope, weight)], x and y from -1 to 1 across and down the page."""
    f = WIDTH / gray.shape[1]
    a = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA).astype(np.float32)
    ink = (a < cv2.blur(a, (61, 61)) - 22).astype(np.float32)
    H, n = ink.shape[0], ink.shape[1] // STRIP
    strips = ink[:, :n * STRIP].reshape(H, n, STRIP).sum(2)
    tw, th, out = max(8, 2 * n // (nx + 1)), 2 * H // (ny + 1), []
    c = np.arange(tw) - (tw - 1) / 2
    pad = int(np.ceil(0.07 * STRIP * tw / 2)) + 2
    for i in range(nx):
        for j in range(ny):
            l, t = i * (n - tw) // (nx - 1), j * (H - th) // (ny - 1)
            z = strips[t:t + th, l:l + tw]
            if z.mean() < 0.03 * STRIP or (z.sum(0) > 0.02 * z.size / tw * STRIP).mean() < 0.6:
                continue                                    # (too little print in it to say)
            z = np.pad(z, ((pad, pad), (0, 0)))
            y = np.arange(pad, pad + th)
            sc = np.empty(len(SLOPES))
            for k, s in enumerate(SLOPES):
                p = z[y[:, None] + np.round(s * STRIP * c).astype(int)[None], np.arange(tw)[None]].sum(1)
                sc[k] = ((p[1:] - p[:-1]) ** 2).sum()
            k = int(sc.argmax())
            clear = sc[k] / max(1.0, np.median(sc))
            if 0 < k < len(SLOPES) - 1 and clear > 1.25:
                near = np.arange(max(0, k - 8), min(len(SLOPES), k + 9))    # (dots are whole: slopes close together
                up = np.maximum(0, sc[near] - .9 * sc[k])                   # move them alike; the middle of the peak)
                out.append(((l + tw / 2) / n * 2 - 1, (t + th / 2) / H * 2 - 1,
                            float((SLOPES[near] * up).sum() / up.sum()), min(4.0, clear) - 1))
    return out


def surface(gray):
    """The lean as five numbers (see _terms), or None: too little print, or no lean the tiles agree on."""
    T = np.array(tiles(gray))
    if len(T) < 12:
        return None
    x, y, s, w = T.T
    A, ok = _terms(x, y), np.ones(len(T), bool)
    ok &= np.abs(s - np.median(s)) < 0.02
    for _ in range(4):
        if ok.sum() < 10:
            return None
        q = np.sqrt(w[ok])[:, None]
        keep = np.diag([0, .02, .05, .02, .05]) * np.sqrt(w.sum())  # (no curve is claimed from a few tiles)
        c = np.linalg.lstsq(np.vstack([A[ok] * q, keep]), np.concatenate([s[ok] * q[:, 0], np.zeros(5)]), rcond=None)[0]
        ok = np.abs(A @ c - s) < 0.004
    if ok.mean() < 0.5 or np.abs(A[ok] @ c).mean() < LEAST:
        return None
    return [float(v) for v in c]


def moved(c, shape):
    """How far down the page each dot's print lies from where it belongs."""
    H, W = shape
    x = np.linspace(-1, 1, W, dtype=np.float32)[None]
    y = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
    return (W / 2 * (c[0] * x + c[1] * x ** 2 / 2 + c[2] * x ** 3 / 3 + c[3] * y * x + c[4] * y * x ** 2 / 2)).astype(np.float32)


def straighten(gray):
    """-> (the page straight, its lean's surface or None when it was left as it was)."""
    c = surface(gray)
    if c is None:
        return gray, None
    H, W = gray.shape
    d = moved(c, gray.shape)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(gray, X, Y + d, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), c
