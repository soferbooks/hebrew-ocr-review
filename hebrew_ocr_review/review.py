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
import collections
import datetime
import glob
import hashlib
import json
import os
import re
import shutil

from PIL import Image

from . import findword
from .areas import areas_version, shape
from .ocr import readings


def build_id(pr) -> str:
    """The text build a review page was made from (its words.json): answers carry it, so an answer kept in the
    browser from an earlier build is never taken again."""
    f = os.path.join(pr.work, "words.json")
    return hashlib.sha1(open(f, "rb").read()).hexdigest()[:12] if os.path.exists(f) else ""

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


def close_up(cfg, pid, box, ln, regions, page_im):
    """A few lines around a box (a word's, or a line's) on page pid: (picture, the box in it)."""
    lh = (ln["box"][3] - ln["box"][1]) if ln else 30
    reg = region_of(regions, pid, box) or (ln["box"] if ln else box)
    x0, x1 = reg[0] - 8, reg[2] + 8
    # (never cut the marked box itself: a whole line shown is shown whole)
    widest = max(cfg["crop_max_width"], box[2] - box[0] + 16)
    if x1 - x0 > widest:
        x0 = max(x0, (box[0] + box[2]) / 2 - widest / 2)
        x1 = x0 + widest
    y0, y1 = box[1] - cfg["crop_lines"] * lh, box[3] + cfg["crop_lines"] * lh
    im = page_im(pid)
    x0, y0, x1, y1 = [int(round(v)) for v in (max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1))]
    return im.crop((x0, y0, x1, y1)), [round(box[0] - x0), round(box[1] - y0), round(box[2] - x0), round(box[3] - y0)]


def earlier_ids(f):
    """The ids of the last package's words, by (line, the readers' choice): [(k, id)]."""
    out = {}
    if os.path.exists(f):
        for it in load(f).get("items", []):
            out.setdefault((it["line"], it["vote_choice"]), []).append((it["k"], it["id"]))
    return out


def same_id(earlier, w):
    """A word's id ("line|word number|choice"); a word that was in the last package keeps the id it had there (found
    by its line and choice, the nearest number), though its number moved when words before it came or went: the
    answers given in the browser are kept by id."""
    c = earlier.get((w["line"], w["vote_choice"]))
    if c:
        k, i = min(c, key=lambda x: abs(x[0] - w["k"]))
        c.remove((k, i))
        return i
    return f"{w['line']}|{w['k']}|{w['vote_choice']}"


def page_lines(words, lines, pids):
    """{page id: [{"box": the line's box, "region": its area, "ks": the numbers of the text's words on it}]}: every
    line of the pages pids (not the 'big' ones, of larger letters), in reading order (area by area, top to bottom),
    each with the words of the text the printing has on that line."""
    on = {}
    for k, w in enumerate(words):
        where = w.get("where") or {}
        for key, v in where.items():
            if key.endswith(" line") and v:
                on.setdefault(v, []).append(k)
    out = {}
    for l in sorted((l for l in lines if l["page"] in pids and not l.get("big")),
                    key=lambda l: (l["region"], l["box"][1])):
        out.setdefault(l["page"], []).append({"box": l["box"], "region": l["region"], "ks": on.get(l["id"], [])})
    return out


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
    earlier = earlier_ids(os.path.join(out, "data.json"))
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
    allines = list(lines.values())
    boxed = {p["key"]: {e: v for e, v in readings(pr, p["key"]).items() if v[1]} for p in shown}
    orders = {p["key"]: findword.reading_order(allines, words, p["key"]) for p in shown}
    allrd = {p["key"]: readings(pr, p["key"]) for p in shown}
    dropped = collections.Counter()
    flagged = [w for w in words if w.get("doubt") and w["how"] != "settled by hand"]
    for n, w in enumerate(flagged):
        filled = w.get("from", "") if w.get("from", "").startswith("from ") else ""
        it = {"n": n + 1, "k": w["k"], "id": same_id(earlier, w), "line": w["line"],
              "note": w.get("note_kind") or "",
              "vote_choice": w["vote_choice"], "word": w["word"], "conf": w["conf"],
              "options": [[f, p] for f, p in w["options"].items()], "filled": filled,
              "readings": [[names.get(s, s), r[0], r[1], r[2] if len(r) > 2 else None] for s, r in w["readings"].items()],
              "pictures": []}
        for p in sorted(shown, key=lambda p: p is not base):
            # (the word looked for again in this printing's own words, by itself and the words around it: the vote
            # sometimes kept the box of the word beside it; not found with confidence: the line, marked lightly)
            got = findword.locate(words, w["k"], p["key"], boxed[p["key"]], orders[p["key"]])
            if not got:
                continue
            fit = findword.context_fit(words, w["k"], allrd[p["key"]], got["line"])
            if fit < (findword.APPROX_FIT if got["approx"] else findword.EXACT_FIT) and p is not base:
                dropped["other passage"] += 1          # (a close-up of some other passage: better none than that)
                continue
            crop, cbox = close_up(cfg, got["page"], got["box"], got["line"], regions, page_im)
            f = f"img/near/{n + 1}_{p['key']}.jpg"
            size["close-ups"] += jpeg(crop, os.path.join(out, f), cfg["quality"])
            it["pictures"].append({"printing": p.get("label", p["key"]), "img": f, "w": crop.width, "h": crop.height,
                                   "box": cbox, "approx": got["approx"], "lacks": got["lacks"],
                                   "page": got["page"], "at": got["line"]["box"]})
            used.add(got["page"])
        items.append(it)
    if dropped:
        log(f"  close-ups left out because they showed another passage: {dict(dropped)}")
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
            # (each page's lines as printed in that printing, with the text's words on each: the text under the picture)
            "page_lines": page_lines(words, list(lines.values()), {p["id"] for p in pages}),
            "pages": pages, "edited_pages": {pid: v for pid, v in edited.items() if index.get(pid) in shown_keys},
            "made": datetime.date.today().isoformat(), "build": build_id(pr)}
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


LATIN = re.compile(r"[A-Za-z]")



def fresh_answers(new: list, old: list, build: str, log=print, seen=()) -> list:
    """The answers of a saved file that are really new: the newest of each word only; none made on an earlier build
    (a page keeps its answers in the browser, and an older page's answers would come back, undoing later ones); none
    the same as one already taken (the same word, the same time: ``seen``, every answer ever taken); none older than the answer already kept."""
    have = {a["id"]: a for a in old}
    newest = {}
    for a in new:
        if a["id"] not in newest or (a.get("when") or "") > (newest[a["id"]].get("when") or ""):
            newest[a["id"]] = a
    out, stale = [], 0
    for a in newest.values():
        o = have.get(a["id"])
        if (build and a.get("build") and a["build"] != build) or \
                f"{a['id']}|{a.get('when')}" in seen or \
                (o and (o.get("when") or "") == (a.get("when") or "") and o.get("answer") == a.get("answer")) or \
                (not a.get("build") and o and (o.get("when") or "") > (a.get("when") or "")):
            stale += 1
            continue
        out.append(a)
    if stale:
        log(f"{stale} answers left out: from an earlier build, already taken, or older than the one kept")
    return out

def apply(pr, f=None, log=print):
    f = f or latest_answers()
    if not f:
        log("no review_decisions.json found in Downloads")
        return 0
    got = load(f)
    if got.get("project") not in (None, pr["key"]):
        raise SystemExit(f"{f} is for the project {got.get('project')!r}, not {pr['key']!r}")
    new = got.get("answers", [])
    # an answer in Latin letters is a comment written in the answer's place ("Remove", "a line is missing here"): kept
    # as the word's comment, never put into the text
    for a in new:
        if a.get("answer") and LATIN.search(a["answer"]):
            a["comment"] = ((a.get("comment") or "") + " " + a["answer"]).strip()
            a["answer"] = None
            a["how"] = "a note only"
    dec = os.path.join(pr.folder, "review_decisions.json")
    old = load(dec).get("answers", []) if os.path.exists(dec) else []
    seen = set(load(dec).get("seen", [])) if os.path.exists(dec) else set()
    seen |= {f"{a['id']}|{a.get('when')}" for a in old}
    new = fresh_answers(new, old, build_id(pr), log, seen)
    seen |= {f"{a['id']}|{a.get('when')}" for a in new}
    byid = {a["id"]: a for a in old}
    for a in new:
        byid[a["id"]] = a
    # each answer keeps its word's place on the page, so it finds its word again if the line is cut again
    from .merge import word_place
    wf = os.path.join(pr.work, "words.json")
    at = {(w["line"], w["k"]): w for w in load(wf)["words"]} if os.path.exists(wf) else {}
    for a in byid.values():
        w = at.get((a.get("line"), a.get("k")))
        if w and not a.get("where") and word_place(pr, w):
            a["where"] = word_place(pr, w)
    # a comment on a page ("a line is missing here", "wrong area"): kept by its page, the newest of each; listed for
    # the person who fixes the areas (page_comments.txt beside)
    old_c = load(dec).get("page_comments", []) if os.path.exists(dec) else []
    notes = {q["page"]: q for q in old_c if q.get("page")}
    for q in got.get("page_comments", []) or []:
        if q.get("page"):
            notes[q["page"]] = q
    json.dump({"about": "Answers from the review page: each place by its line, the word number and the readers' "
                        "choice there; \"answer\" is the right text (\"\" = no word). page_comments: a comment on a "
                        "page {page, text, when}.",
               "project": pr["key"], "answers": list(byid.values()), "page_comments": list(notes.values()),
               "seen": sorted(seen)},
              open(dec, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    said = [a for a in byid.values() if a.get("comment")]
    if said:
        with open(os.path.join(pr.folder, "word_comments.txt"), "w", encoding="utf8") as nf:
            for a in sorted(said, key=lambda a: a["id"]):
                nf.write(f"{a.get('line')} word {a.get('k')} ('{a.get('vote_choice')}'): {a['comment'].strip()}"
                         + ("" if a.get("answer") is None else f"  [answer: {a['answer'] or '(no word)'}]") + "\n")
        log(f"{len(said)} comment(s) on words: {os.path.join(pr.folder, 'word_comments.txt')}")
    if notes:
        with open(os.path.join(pr.folder, "page_comments.txt"), "w", encoding="utf8") as nf:
            for q in sorted(notes.values(), key=lambda q: q["page"]):
                nf.write(f"{q['page']}: {(q.get('text') or '').strip()}\n")
        log(f"{len(notes)} comment(s) on pages: {os.path.join(pr.folder, 'page_comments.txt')}")
    words = load(os.path.join(pr.work, "words.json"))["words"]
    lines = {l["id"]: l for l in load(os.path.join(pr.work, "lines.json"))}
    online = {}
    for w in words:
        online.setdefault(w["line"], []).append(w)
    n = 0
    for a in new:
        ln, ws = lines.get(a["line"]), online.get(a["line"])
        if not ln or not ws or a.get("answer") is None:
            continue
        text = " ".join((a["answer"] if w["k"] == a["k"] else w["word"]) for w in ws).split()
        save_pair(pr, os.path.join(pr.work, "pages", ln["page"] + ".png"), ln["box"], " ".join(text),
                  {"project": pr["key"], "page": ln["page"], "printing": ln["printing"],
                   "checked": "one word by hand, the rest by the program", "word": a["answer"]})
        n += 1
    log(f"{len(new)} answers read from {f}; {len(byid)} kept in all; {n} training pairs saved.")
    return len(new)
