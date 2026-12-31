"""Leaning and curved pages (straight.py): made-up pages of rows of dots, no real text."""
import numpy as np

from hebrew_ocr_review.straight import moved, straighten, surface


def page(lean=None, W=1650, H=2200):
    """Rows of blocks for letters, the print pushed down the page by the lean."""
    rng = np.random.default_rng(3)
    a = np.full((H, W), 235, np.uint8)
    for y in range(120, H - 120, 42):
        x = 110
        while x < W - 130:
            w = int(rng.integers(9, 17))
            a[y:y + 20, x:x + w] = 30
            x += w + int(rng.choice([4, 4, 5, 18]))
    if lean:
        d = moved(lean, a.shape)
        rows = np.clip(np.arange(H)[:, None] - np.round(d).astype(int), 0, H - 1)
        a = a[rows, np.arange(W)[None]]
    return a


def test_a_straight_page_is_left_as_it_was():
    a = page()
    b, lean = straighten(a)
    assert lean is None and b is a


def test_a_curved_page_comes_out_straight():
    a = page([0.012, 0.01, 0.0, 0.004, 0.0])
    b, lean = straighten(a)
    assert lean is not None and abs(lean[0] - 0.012) < 0.002
    assert b.shape == a.shape and surface(b) is None
    white = lambda z: int(((z[:, 200:-200] < 128).sum(1) == 0)[150:-150].sum())
    assert white(b) > 2.5 * white(a)                    # (clear white between the rows again)


def test_an_empty_page_is_left():
    a = np.full((2200, 1650), 235, np.uint8)
    assert straighten(a)[1] is None
