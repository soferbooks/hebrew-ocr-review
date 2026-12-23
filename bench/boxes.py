"""How near the program's own boxes come to the boxes a person set, on pages a person corrected.

    python bench/boxes.py project.json [...] [-v]      (nothing is written in the projects)

For each page a person edited, the boxes are made again as if no one had (the same steps as `areas`), and compared
line by line (layout.Page's lines; a line is in the box holding its middle): lines missed, lines taken that are not
the text, order (neighbouring lines of the person's reading order that the program also reads one after the other),
and lines cut (a box edge through the letters)."""
import json
import os
import sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hebrew_ocr_review import areas, rules, snap                # noqa: E402
from hebrew_ocr_review.layout import Page                       # noqa: E402
from hebrew_ocr_review.pages import make_pages                    # noqa: E402
from hebrew_ocr_review.project import load                       # noqa: E402


def program_boxes(pr, pages, ids):
    auto = json.load(open(os.path.join(pr.work, "regions_auto.json"), encoding="utf8"))
    layers = json.load(open(os.path.join(pr.work, "text_layer.json"), encoding="utf8"))
    for p in pr["printings"]:                       # (a text found by matching: matched again, not the stored guess)
        mine = [g for g in pages if g["printing"] == p["key"] and g["id"] in ids]
        if p["areas"]["mode"] == "match" and mine:
            words = areas.reference_words(pr, pr.printing(p["areas"]["reference"]), pages, auto, layers)
            auto.update(areas.match_areas(pr, p, [g for g in pages if g["printing"] == p["key"]], words, {}))
    final = areas.merge({p: auto[p] for p in ids}, None)
    pages = [g for g in pages if g["id"] in ids]
    keep = {g["id"] for g in pages if pr.printing(g["printing"])["areas"].get("columns") is False}
    ruled = quiet_rules(pr, pages, final, layers)
    areas.columns_only(pr, final, keep | ruled)
    snap.apply(pr, pages, final, lambda *a: None, skip=ruled)
    return final


def quiet_rules(pr, pages, final, layers):
    made = set()
    for g in pages:
        s = rules.settings(pr, pr.printing(g["printing"]))
        if s is None:
            continue
        f = final[g["id"]]
        if not f["regions"] and not s["heading"]:
            continue
        gray = np.array(Image.open(g["png"]).convert("L"))
        regs, flags, about = rules.check_page(gray, f["regions"], rules.page_words(pr, g["id"], layers), s["heading"],
                                              s["stops"], cut_columns=pr.printing(g["printing"])["areas"].get("columns") is not False)
        if not f["regions"] and not regs:
            continue
        f["regions"], f["flags"] = regs, flags
        made.add(g["id"])
    return made


def seq(lines, regs):
    """The lines in reading order: [line number], and those cut by a box's side."""
    out, seen, cut = [], set(), 0
    for r in regs:
        b = r["box"]
        ins = [l for l in lines if b[0] <= (l["box"][0] + l["box"][2]) / 2 <= b[2]
               and b[1] <= (l["box"][1] + l["box"][3]) / 2 <= b[3] and l["i"] not in seen]
        for l in sorted(ins, key=lambda l: l["box"][1]):
            seen.add(l["i"])
            out.append(l["i"])
            x0, y0, x1, y1 = l["box"]
            h = y1 - y0
            cut += x0 + 0.6 * h < b[0] or x1 - 0.6 * h > b[2] or y0 + 0.4 * h < b[1] or y1 - 0.4 * h > b[3]
    return out, cut


def main():
    verbose = "-v" in sys.argv
    for proj in [a for a in sys.argv[1:] if not a.startswith("-")]:
        pr = load(proj)
        pages = make_pages(pr, lambda *a: None)
        done = json.load(open(os.path.join(pr.folder, "regions.json"), encoding="utf8"))["pages"]
        only = os.environ.get("ONLY", "").split()                 # (ONLY="V_ W_274": those pages alone)
        ids = [p for p in done if done[p].get("edited") and (not only or any(p.startswith(o) for o in only))]
        got = program_boxes(pr, pages, ids)
        json.dump({p: got[p]["regions"] for p in got}, open(os.path.join(os.environ["TEMP"], "bench_boxes_got.json"), "w"))
        tot = {}
        for g in pages:
            if g["id"] not in ids:
                continue
            P = Page(np.array(Image.open(g["png"]).convert("L")))
            lines = [l for l in P.lines if not l["rule"] and l["box"][2] - l["box"][0] > P.lh]
            h, hc = seq(lines, done[g["id"]]["regions"])
            a, ac = seq(lines, got[g["id"]]["regions"])
            H, A = set(h), set(a)
            pairs = {(x, y) for x, y in zip(a, a[1:])}
            both = [x for x in h if x in A]
            ok = sum((x, y) in pairs for x, y in zip(both, both[1:]))
            r = {"pages": 1, "exact": int(a == h and ac <= hc), "lines": len(h), "missed": len(H - A), "extra": len(A - H),
                 "order_breaks": max(0, len(both) - 1 - ok), "cut": ac, "hand_cut": hc}
            t = tot.setdefault(g["printing"], dict.fromkeys(r, 0))
            for k, v in r.items():
                t[k] += v
            if verbose and not r["exact"]:
                print(" ", g["id"], {k: v for k, v in r.items() if v and k not in ("pages", "exact")},
                      len(done[g["id"]]["regions"]), "->", len(got[g["id"]]["regions"]))
        for k, t in tot.items():
            print(pr["key"], k, t)


main()
