"""Step 4: the review of the words the program is still unsure of, and the answers back.

package: <project>/review/ - review.html, data.json (+ data.js for opening from the disk), close-ups of a few lines
  around each word (full sharpness, grey JPEG) and each page that has one, small.  Only printings whose
  "show_pictures" is not false are shown.  No paths of this computer, no PDF.  The page writes back
  review_decisions.json (and regions_edited.json if a box was changed); on a website the same page can send them to
  an address instead (window.REVIEW_API).  It also makes an offline zip of itself, in the browser.
apply: the answers (review_decisions*.json, the newest in Downloads, or a file given) -> review_decisions.json in the
  project folder (merged: a later answer to the same place wins), and a training pair for each answered line
  (learning/line_pairs: the line's picture and its right text, as Tesseract's and Kraken's training data).
"""
import datetime
import glob
import json
import os
import re
import shutil

from PIL import Image

from .areas import areas_version, shape

HERE = os.path.dirname(os.path.abspath(__file__))


def load(f):
    return json.load(open(f, encoding="utf8"))


def jpeg(im, f, q):
    im.convert("L").save(f, "JPEG", quality=q, optimize=True, progressive=True)
    return os.path.getsize(f)


def region_of(regions, pid, box):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for r in regions.get(pid, {}).get("regions", []):
        b = r["box"]
        if b[0] - 5 <= cx <= b[2] + 5 and b[1] - 5 <= cy <= b[3] + 5:
            return b
    return None


def close_up(cfg, w, key, regions, lines, page_im):
    """A few lines around a word in one printing: (picture, the word's box in it, page id, its line, its box)."""
    wb = w["where"].get(key)
    if not wb:
        return None
    pid, box = wb[0], wb[1:]
    ln = lines.get(w["where"].get(key + " line"))
    lh = (ln["box"][3] - ln["box"][1]) if ln else 30
    reg = region_of(regions, pid, box) or (ln["box"] if ln else box)
    x0, x1 = reg[0] - 8, reg[2] + 8
    if x1 - x0 > cfg["crop_max_width"]:
        x0 = max(x0, (box[0] + box[2]) / 2 - cfg["crop_max_width"] / 2)
        x1 = x0 + cfg["crop_max_width"]
    y0, y1 = box[1] - cfg["crop_lines"] * lh, box[3] + cfg["crop_lines"] * lh
    im = page_im(pid)
    x0, y0, x1, y1 = [int(round(v)) for v in (max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1))]
    return im.crop((x0, y0, x1, y1)), [round(box[0] - x0), round(box[1] - y0), round(box[2] - x0), round(box[3] - y0)], pid, ln, box


def source_names(pr):
    """'<key> <engine>' -> '<label> - <engine's plain name>'."""
    plain = {"tess": "Tesseract", "kraken": "Kraken", "paddle": "Paddle", "text layer": "the scan's own text"}
    out = {}
    for p in pr["printings"]:
        for e in p.get("engines", []) + (["text layer"] if p.get("text_layer") else []):
            fam = e.split(":")[0]
            nm = plain.get(fam, fam) + (f" ({e.split(':')[1]})" if ":" in e else "")
            out[f"{p['key']} {e}"] = f"{p.get('label', p['key'])} - {nm}"
    return out


def package(pr, log=print):
    cfg = pr["review"]
    work = pr.work
    W = load(os.path.join(work, "words.json"))
    words = W["words"]
    lines = {l["id"]: l for l in load(os.path.join(work, "lines.json"))}
    regions = load(os.path.join(pr.folder, "regions.json"))["pages"]
    auto = load(os.path.join(work, "regions_auto.json"))
    js = open(os.path.join(pr.folder, "regions_data.js"), encoding="utf8").read()
    labels = {p["id"]: (p["label"], p["w"], p["h"]) for p in json.loads(re.search(r"window\.PAGES = (.*);", js).group(1))}
    out = os.path.join(pr.folder, "review")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "img", "pages"))
    os.makedirs(os.path.join(out, "img", "near"))
    size = {"pages": 0, "close-ups": 0}
    opened = {}

    def page_im(pid):
        if pid not in opened:
            opened.clear()
            opened[pid] = Image.open(os.path.join(work, "pages", pid + ".png")).convert("L")
        return opened[pid]

    shown = [p for p in pr["printings"] if p.get("show_pictures", True)]
    base = pr.base
    names = source_names(pr)
    items, used = [], set()
    flagged = [w for w in words if w.get("doubt") and w["how"] != "settled by hand"]
    for n, w in enumerate(flagged):
        filled = w.get("from", "") if w.get("from", "").startswith("from ") else ""
        it = {"n": n + 1, "k": w["k"], "id": f"{w['line']}|{w['k']}|{w['vote_choice']}", "line": w["line"],
              "note": w.get("note_kind") or "",
              "vote_choice": w["vote_choice"], "word": w["word"], "conf": w["conf"],
              "options": [[f, p] for f, p in w["options"].items()], "filled": filled,
              "readings": [[names.get(s, s), r[0], r[1], r[2] if len(r) > 2 else None] for s, r in w["readings"].items()],
              "pictures": []}
        for p in sorted(shown, key=lambda p: p is not base):
            got, near = close_up(cfg, w, p["key"], regions, lines, page_im), False
            for d in (1, -1, 2, -2, 3, -3):
                if got:
                    break
                # (this printing has nothing read at the word itself: the place around it, from the words beside)
                j = w["k"] + d
                if 0 <= j < len(words) and words[j]["where"].get(p["key"] + " word"):
                    got, near = close_up(cfg, words[j], p["key"], regions, lines, page_im), True
            if not got:
                continue
            crop, cbox, pid, ln, box = got
            f = f"img/near/{n + 1}_{p['key']}.jpg"
            size["close-ups"] += jpeg(crop, os.path.join(out, f), cfg["quality"])
            it["pictures"].append({"printing": p.get("label", p["key"]), "img": f, "w": crop.width, "h": crop.height,
                                   "box": cbox, "near": near,
                                   "whole_line": not near and not w["where"].get(p["key"] + " word"),
                                   "page": pid, "at": ln["box"] if ln else box})
            used.add(pid)
        items.append(it)
    shown_keys = {p["key"] for p in shown}
    index = load(os.path.join(work, "pages_index.json"))
    pages = []
    for pid in sorted(used):
        lab, pw, ph = labels[pid]
        t = Image.open(os.path.join(work, "pages", pid + ".png")).convert("L")
        t.thumbnail((cfg["page_width"], int(cfg["page_width"] * ph / pw) + 1))
        f = f"img/pages/{pid}.jpg"
        size["pages"] += jpeg(t, os.path.join(out, f), cfg["page_quality"])
        r = regions[pid]
        pages.append({"id": pid, "label": lab, "img": f, "w": pw, "h": ph, "regions": [shape(x) for x in r["regions"]],
                      "none_here": r["none_here"], "edited": r["edited"], "auto": auto.get(pid, [])})
    edited = {pid: {"regions": [shape(x) for x in r["regions"]], "none_here": r["none_here"], "edited": True,
                    "program": auto.get(pid, []), "label": labels.get(pid, (pid,))[0]}
              for pid, r in regions.items() if r.get("edited")}
    nsrc = sum(len(p.get("engines", [])) + bool(p.get("text_layer")) for p in pr["printings"])
    labs = [p.get("label", p["key"]) for p in pr["printings"]]
    data = {"project": {"key": pr["key"], "title": pr.get("title", pr["key"]) + " - words to check",
                        "name": pr.get("name", "the text"), "version": areas_version(regions)},
            "flag_below": W["flag"], "strengths": W.get("strengths", {}), "source_names": names,
            "explain": (f"It is how sure our program is of each reading. {nsrc} readers read every word (in "
                        + (" and ".join([", ".join(labs[:-1]), labs[-1]]) if len(labs) > 1 else labs[0]) + "). We checked each one against the many places where nearly all of them "
                        "agree, so we know how often it is right and which letters it mixes up, and its vote counts "
                        "that much. Where they still differ, how well each reading fits the sentence decides."),
            "filled_key": (f"blue: not read in {base.get('label', base['key'])} here, so taken from another printing."
                           if base is not pr.anchor or len(pr["printings"]) > 1 else ""),
            "text": [w["word"] for w in words], "items": items,
            # (notes in smaller letters, notes.py: shown as notes in the text; each part [first word, last word])
            "notes": W.get("notes", []),
            "filled": [w["k"] for w in words if w.get("from", "").startswith("from ")],
            # (a page of a printing whose pictures are not shown is never sent, not even its boxes)
            "pages": pages, "edited_pages": {pid: v for pid, v in edited.items() if index.get(pid) in shown_keys},
            "made": datetime.date.today().isoformat()}
    s = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    open(os.path.join(out, "data.json"), "w", encoding="utf8").write(s)
    open(os.path.join(out, "data.js"), "w", encoding="utf8").write("window.REVIEW = " + s + ";\n")
    shutil.copy(os.path.join(HERE, "web", "review.html"), os.path.join(out, "review.html"))
    total = sum(os.path.getsize(f) for f in glob.glob(os.path.join(out, "**", "*"), recursive=True) if os.path.isfile(f))
    log(f"{len(items)} words to check, {len(pages)} pages; package {total / 1e6:.2f} MB in {out}")
    return total


def latest_answers():
    dl = sorted(glob.glob(os.path.join(os.path.expanduser("~"), "Downloads", "review_decisions*.json")), key=os.path.getmtime)
    return dl[-1] if dl else None


def save_pair(pr, page_png, box, text, meta):
    """One training pair: the line's picture and its right text (learning/line_pairs/<id>.png, .gt.txt, .json)."""
    d = os.path.join(pr.folder, "learning", "line_pairs")
    os.makedirs(d, exist_ok=True)
    pid = re.sub(r"[^\w.-]", "_", f"{pr['key']}_{meta.get('page', 'p')}_{int(box[1])}_{int(box[0])}")
    Image.open(page_png).crop(tuple(int(v) for v in box)).save(os.path.join(d, pid + ".png"))
    open(os.path.join(d, pid + ".gt.txt"), "w", encoding="utf8").write(text.strip() + "\n")
    json.dump({**meta, "box": [int(v) for v in box]}, open(os.path.join(d, pid + ".json"), "w", encoding="utf8"),
              ensure_ascii=False, indent=1)
    return pid


def apply(pr, f=None, log=print):
    f = f or latest_answers()
    if not f:
        log("no review_decisions.json found in Downloads")
        return 0
    got = load(f)
    if got.get("project") not in (None, pr["key"]):
        raise SystemExit(f"{f} is for the project {got.get('project')!r}, not {pr['key']!r}")
    new = got.get("answers", [])
    dec = os.path.join(pr.folder, "review_decisions.json")
    old = load(dec).get("answers", []) if os.path.exists(dec) else []
    byid = {a["id"]: a for a in old}
    for a in new:
        byid[a["id"]] = a
    json.dump({"about": "Answers from the review page: each place by its line, the word number and the readers' "
                        "choice there; \"answer\" is the right text (\"\" = no word).", "project": pr["key"],
               "answers": list(byid.values())}, open(dec, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    words = load(os.path.join(pr.work, "words.json"))["words"]
    lines = {l["id"]: l for l in load(os.path.join(pr.work, "lines.json"))}
    online = {}
    for w in words:
        online.setdefault(w["line"], []).append(w)
    n = 0
    for a in new:
        ln, ws = lines.get(a["line"]), online.get(a["line"])
        if not ln or not ws:
            continue
        text = " ".join((a["answer"] if w["k"] == a["k"] else w["word"]) for w in ws).split()
        save_pair(pr, os.path.join(pr.work, "pages", ln["page"] + ".png"), ln["box"], " ".join(text),
                  {"project": pr["key"], "page": ln["page"], "printing": ln["printing"],
                   "checked": "one word by hand, the rest by the program", "word": a["answer"]})
        n += 1
    log(f"{len(new)} answers read from {f}; {len(byid)} kept in all; {n} training pairs saved.")
    return len(new)
