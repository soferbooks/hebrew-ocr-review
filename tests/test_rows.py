"""SYNTHETIC TEST FIXTURE - not a real text.  A region given as one printed row is one line, whatever is in it."""
import numpy as np
from PIL import Image

from hebrew_ocr_review import areas, ocr


class Pr(dict):
    def __init__(self, work):
        super().__init__(printings=[{"key": "a"}])
        self.work = str(work)


def test_a_row_with_a_large_heading_stays_one_line_and_is_read(tmp_path):
    g = np.full((400, 1200), 255, np.uint8)
    for x in range(100, 1000, 30):
        g[110:135, x:x + 18] = 0
    g[90:140, 1020:1060] = 0; g[90:140, 1080:1120] = 0            # the heading's large letters
    for x in range(100, 1000, 30):
        g[150:175, x:x + 18] = 0                                   # the next row
    Image.fromarray(g).save(tmp_path / "p.png")
    r = areas.shape({"box": [90, 85, 1130, 143], "row": True, "poly": [[90, 85], [1130, 88], [1130, 143], [90, 140]]})
    assert r["row"]
    pages = [{"id": "V_1", "png": str(tmp_path / "p.png"), "printing": "a"}]
    regs = {"V_1": {"regions": [r, areas.shape({"box": [90, 145, 1130, 180], "row": True})]}}
    ls = ocr.make_lines(Pr(tmp_path), regs, pages)
    assert [l["box"] for l in ls] == [[90, 85, 1130, 143], [90, 145, 1130, 180]] and not any(l["big"] for l in ls)
    assert ocr.make_lines(Pr(tmp_path), regs, pages) == ls         # (a second run keeps them)
