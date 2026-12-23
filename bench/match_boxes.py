"""The "match" areas (areas.match_areas) against a person's boxes, fast: the page lines are kept in work/bench_lines.json.
    python bench/match_boxes.py project.json printing [-v]"""
import json, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hebrew_ocr_review import areas                            # noqa: E402
from hebrew_ocr_review.layout import Page                       # noqa: E402
from hebrew_ocr_review.pages import make_pages                   # noqa: E402
from hebrew_ocr_review.project import load                       # noqa: E402

pr, key = load(sys.argv[1]), sys.argv[2]
p = pr.printing(key)
pages = make_pages(pr, lambda *a: None)
auto = json.load(open(os.path.join(pr.work, "regions_auto.json"), encoding="utf8"))
layers = json.load(open(os.path.join(pr.work, "text_layer.json"), encoding="utf8"))
done = json.load(open(os.path.join(pr.folder, "regions.json"), encoding="utf8"))["pages"]
pgs = [g for g in pages if g["printing"] == key]
cf = os.environ.get("BENCH_LINES") or os.path.join(os.environ["TEMP"], f"bench_lines_{pr['key']}_{key}.json")
kept = json.load(open(cf)) if os.path.exists(cf) else {}
wf = cf[:-5] + "_words.json"                                  # (the reference printing's words, kept)
if not os.path.exists(wf):
    json.dump(areas.reference_words(pr, pr.printing(p["areas"]["reference"]), pages, auto, layers), open(wf, "w"))
words = json.load(open(wf))
got = areas.match_areas(pr, p, pgs, words, {})
shown, tot = {}, dict(pages=0, exact=0, lines=0, missed=0, extra=0)
for g in pgs:
    if not done[g["id"]].get("edited"):
        continue
    f = {g["id"]: {"regions": got[g["id"]]}}
    areas.columns_only(pr, f)
    shown[g["id"]] = f[g["id"]]["regions"]
    if g["id"] not in kept:
        P = Page(np.array(Image.open(g["png"]).convert("L")))
        kept[g["id"]] = [l["box"] for l in P.lines if not l["rule"] and l["box"][2] - l["box"][0] > P.lh]
        json.dump(kept, open(cf, "w"))
    ls = kept[g["id"]]
    ins = lambda regs: {i for i, b in enumerate(ls) for q in [r["box"] for r in regs] if q[0] <= (b[0] + b[2]) / 2 <= q[2] and q[1] <= (b[1] + b[3]) / 2 <= q[3]}
    h, a = ins(done[g["id"]]["regions"]), ins(f[g["id"]]["regions"])
    r = dict(pages=1, exact=int(h == a), lines=len(h), missed=len(h - a), extra=len(a - h))
    for k in tot:
        tot[k] += r[k]
    if "-v" in sys.argv and h != a:
        print(g["id"], r, len(done[g["id"]]["regions"]), "->", len(f[g["id"]]["regions"]))
json.dump(shown, open(cf[:-5] + "_got.json", "w"))
print(key, tot)
