"""The page pictures of every printing (work/pages/<page id>.png, grey), and a PDF's own text layer.

A PDF's pages are rendered at the printing's dpi; a folder of pictures is straightened (deskew: the small angle that
makes the rows of ink sharpest).  Both are then made straight where the paper lies curved or the page leans
(straight.py; "straighten": false in the printing leaves them; a PDF read with its own text layer is always left, its
boxes are the PDF's); how far is kept in <page id>.lean.json.  A page picture there already is never touched.  The text layer (an OCR that came with a scan) is read line by line with each
word's box, in page pixels; a space the old OCR put inside a word ("צ ריך") is dropped (see ``_words``).
"""
import glob
import json
import os
import re
import statistics

import numpy as np
from PIL import Image

HEB = re.compile("[א-ת]")
PICS = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff")


def page_numbers(spec):
    """{"from": a, "to": b} or a list of page numbers (1-based)."""
    if isinstance(spec, dict):
        return list(range(spec["from"], spec["to"] + 1))
    return list(spec)


def deskew(im):
    """Projection-profile deskew: the angle (-4..4 deg) that makes the row sums of ink most peaked."""
    small = im.copy()
    small.thumbnail((900, 1200))
    a = np.array(small, dtype=np.float32)
    ink_im = Image.fromarray((a < a.mean() - 25).astype(np.uint8) * 255)
    best = (None, 0.0)
    for ang in np.arange(-4, 4.01, 0.2):
        r = np.array(ink_im.rotate(float(ang), resample=Image.BILINEAR, fillcolor=0), dtype=np.float32)
        prof = r.sum(1)
        sc = float(((prof[1:] - prof[:-1]) ** 2).sum())
        if best[0] is None or sc > best[0]:
            best = (sc, float(ang))
    ang = best[1]
    if abs(ang) < 0.1:
        return im, 0.0
    return im.rotate(ang, resample=Image.BICUBIC, fillcolor=255, expand=False), ang


def _straight(im, p, base):
    """The page made straight if it leans (see straight.py), and its lean kept beside it."""
    if not p.get("straighten", True) or p.get("text_layer") or p.get("areas", {}).get("mode") == "heading":
        return im
    from .straight import straighten
    a, lean = straighten(np.asarray(im))
    if lean is None:
        return im
    json.dump({"lean": lean}, open(base + ".lean.json", "w"))
    return Image.fromarray(a)


def make_pages(pr, log=print):
    """-> [{id, printing, label, src, png, pdf_page?}] for every printing, pictures made where missing."""
    out_dir = os.path.join(pr.work, "pages")
    os.makedirs(out_dir, exist_ok=True)
    pages = []
    for p in pr["printings"]:
        prefix = p.get("id_prefix", p["key"] + "_")
        if p.get("pdf"):
            import pypdfium2 as pdfium
            pdf = None
            dpi = p.get("dpi", 400)
            for n in page_numbers(p["pages"]):
                pid = f"{prefix}{n}"
                png = os.path.join(out_dir, pid + ".png")
                if not os.path.exists(png):
                    pdf = pdf or pdfium.PdfDocument(pr.path(p["pdf"]))
                    im = pdf[n - 1].render(scale=dpi / 72).to_pil().convert("L")
                    _straight(im, p, png[:-4]).save(png)
                pages.append({"id": pid, "printing": p["key"], "label": f"{p.get('label', p['key'])} page {n}",
                              "src": f"PDF page {n}", "png": png, "pdf_page": n})
        else:
            files = sorted(f for pat in PICS for f in glob.glob(os.path.join(pr.path(p["images"]), pat)))
            for f in files:
                stem = os.path.splitext(os.path.basename(f))[0]
                pid = prefix + stem.split("-")[0]
                png = os.path.join(out_dir, pid + ".png")
                meta = os.path.join(out_dir, pid + ".json")
                if not os.path.exists(meta):
                    im = Image.open(f).convert("L")
                    ang = 0.0
                    if p.get("deskew", True):
                        im, ang = deskew(im)
                    _straight(im, p, png[:-4]).save(png)
                    json.dump({"skew": ang}, open(meta, "w"))
                pages.append({"id": pid, "printing": p["key"], "label": f"{p.get('label', p['key'])}: {stem.split('-')[0]}",
                              "src": os.path.basename(f), "png": png})
    log(f"{len(pages)} pages")
    return pages


# ---------------------------------------------------------------- a PDF's own text layer
def text_layer(pdf_path, page_numbers_, dpi=400, prefix="p_"):
    """{page id: [line {'words': [{'t', 'box'}], 'box', 'text'}]} of the given PDF pages."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(pdf_path)
    return {f"{prefix}{n}": page_lines(pdf, n - 1, dpi) for n in page_numbers_}


def page_lines(pdf, n, dpi=400):
    """-> the lines of PDF page n (0-based), in the layer's order; boxes in page pixels at ``dpi``."""
    p = pdf[n]
    W, H = p.get_size()
    tp = p.get_textpage()
    k = dpi / 72
    lines, cur = [], []
    for i in range(tp.count_chars()):
        c = tp.get_text_range(i, 1)
        x0, y0, x1, y1 = tp.get_charbox(i)
        if c in "\r\n":
            if cur:
                lines.append(cur)
                cur = []
            continue
        cur.append((c, (x0 * k, (H - y1) * k, x1 * k, (H - y0) * k)))
    if cur:
        lines.append(cur)
    out = []
    for chars in lines:
        ws = _words(chars)
        if not ws:
            continue
        box = (min(w["box"][0] for w in ws), min(w["box"][1] for w in ws),
               max(w["box"][2] for w in ws), max(w["box"][3] for w in ws))
        out.append({"words": ws, "box": box, "text": " ".join(w["t"] for w in ws)})
    return out


def _words(chars):
    """Characters of one line -> words; a space between two letters that are almost touching is not a space: the
    widest jump between neighbouring gap sizes splits the line's spaces into fake and real."""
    gaps = []
    for i, (c, b) in enumerate(chars):
        if c == " " and 0 < i < len(chars) - 1 and chars[i - 1][0] != " " and chars[i + 1][0] != " ":
            gaps.append(chars[i - 1][1][0] - chars[i + 1][1][2])
    hs = [b[3] - b[1] for c, b in chars if HEB.match(c)]
    h = statistics.median(hs) if hs else 10
    thr = 0.3 * h
    sg = sorted(g for g in gaps if g > 0)
    if len(sg) >= 2:
        j = max(range(len(sg) - 1), key=lambda i: sg[i + 1] / max(sg[i], 0.5))
        if sg[j + 1] / max(sg[j], 0.5) >= 1.8 and sg[j] < 1.2 * h:
            thr = (sg[j] * sg[j + 1]) ** 0.5
    ws, cur = [], []
    for i, (c, b) in enumerate(chars):
        if c == " ":
            if 0 < i < len(chars) - 1 and chars[i - 1][0] != " " and chars[i + 1][0] != " ":
                if chars[i - 1][1][0] - chars[i + 1][1][2] < thr:
                    continue
            if cur:
                ws.append(cur)
                cur = []
            continue
        cur.append((c, b))
    if cur:
        ws.append(cur)
    out = []
    for w in ws:
        bs = [b for _, b in w if b[2] > b[0]]
        if bs:
            out.append({"t": "".join(c for c, _ in w), "box": (min(b[0] for b in bs), min(b[1] for b in bs),
                                                             max(b[2] for b in bs), max(b[3] for b in bs))})
    return out
