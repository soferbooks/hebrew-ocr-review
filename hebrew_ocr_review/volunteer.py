"""A clean copy of the review package for a public website, where volunteers correct the OCR.

    python -m hebrew_ocr_review volunteer <project.json> <out_dir>

Takes the package review.py made (<project>/review: review.html, data.json, img/) and writes to out_dir:
  review.html, data.json, img/ (smaller pictures, WebP).  No data.js.
Removed from data.json: which engine or reader read what ("source_names", "strengths", "explain", each item's
  "readings"), the program's notes on its own areas.  Kept: ids, line, k, the choice fields, "how sure" (conf and the
  options' numbers), so the answers come back in the same shape ({project, answers: [{id, line, k, vote_choice,
  answer, how}]}).
Never in the copy: text or pictures of a printing that is not marked in the project as "public_domain": true, or
  whose "show_pictures" is false; a choice that only a "learning" / "reference" printing read (a printing marked
  "learning": true or "reference": true); anything from a place in your list of private names
  (private_names, below).  A package that would carry
  one is refused (VolunteerError), and a last scan of everything written looks for the names and fields again.
"volume": a printing may say "volume": "<label>", or the project "volumes": [{"label": ..., "pages": [first, last]}]
  (by the page number at the end of the page id); each item gets the label of its first picture's page.
"""
import io
import json
import time
import os
import re
import shutil

from PIL import Image
import numpy as np

from . import gutter as _gutter
from . import settings as _settings

# names that may never be anywhere in the copy (case-insensitive); your own list of private names is added to them
FORBIDDEN_TERMS = ["tesseract", "kraken", "paddle", "dicta", "text layer", "c:\\", "c:/", "\\users\\", "/users/"]
# fields (keys) that may never be in data.json
FORBIDDEN_KEYS = {"source_names", "strengths", "explain", "readings", "engines", "engine", "sources"}


class VolunteerError(Exception):
    pass


def private_names():
    """Your own list of names that may never be shown (sources, folders), lower case: "private_names" in this computer's
    settings (settings.py).  None there: refused, so that a lost list never lets a name through; [] says there are none."""
    names = _settings.read().get("private_names")
    if names is None:
        raise VolunteerError(f'no "private_names" list in {_settings.path()}: write one there, [] for none')
    return [str(n).lower() for n in names]


def public_scans():
    """Folders of this computer that hold only public scans ("public_scans" in its settings): the way to such a folder may
    have a private name in it (the user's own folder); what is under it is still looked at."""
    return [str(d).lower().replace("\\", "/").rstrip("/") + "/" for d in _settings.read().get("public_scans") or []]


def _load(f):
    with open(f, encoding="utf8") as fh:
        return json.load(fh)


def _small(src, dst, scale, quality):
    im = Image.open(src).convert("L")
    if scale < 1:
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
    im.save(dst, "WEBP", quality=quality, method=6)
    return os.path.getsize(dst)


def _paths_of(p):
    """Every path-like value of a printing (a pdf, a folder of pictures, an areas file ...)."""
    out = []
    for k, v in p.items():
        if isinstance(v, str) and k in ("pdf", "images", "text_layer_file"):
            out.append(v)
        if isinstance(v, dict):
            out += [x for x in v.values() if isinstance(x, str)]
    return out


def allowed_printings(pr):
    """{key: label} of the printings whose pictures may go on the website; refuses a shown printing from a
    forbidden place."""
    ok = {}
    for p in pr["printings"]:
        if p.get("show_pictures", True) is False:
            continue
        for path in _paths_of(p):
            low = path.lower().replace("\\", "/")
            if "/../" not in low:
                low = next((low[len(d):] for d in public_scans() if low.startswith(d)), low)
            if any(w in low for w in private_names()):
                raise VolunteerError(f"printing {p['key']!r} comes from a forbidden place ({path}); its pictures "
                                     "are shown in the package: set show_pictures to false")
        if p.get("learning") or p.get("reference"):
            continue            # (a learning/reference printing: no pictures, no choices of its own)
        if p.get("public_domain") is True:
            ok[p["key"]] = p.get("label", p["key"])
    return ok


def _volume_finder(pr, index):
    vols = pr.get("volumes") or []
    pvol = {p["key"]: p["volume"] for p in pr["printings"] if p.get("volume")}

    def find(page):
        key = index.get(page)
        if key in pvol:
            return pvol[key]
        m = re.search(r"(\d+)$", page)
        if m:
            n = int(m.group(1))
            for v in vols:
                if v["pages"][0] <= n <= v["pages"][1]:
                    return v["label"]
        return None
    return find


def _strip_notes(boxes):
    return [{"box": b["box"]} for b in boxes or []]


def clean_data(pr, D, allowed, index, log=print):
    """data.json of the package -> data.json for volunteers (and a list of what was refused)."""
    dropped_labels = {p.get("label", p["key"]) for p in pr["printings"] if p.get("learning") or p.get("reference")}
    vol = _volume_finder(pr, index)
    out = {k: v for k, v in D.items() if k not in FORBIDDEN_KEYS}
    items, n_opts, n_items = [], 0, 0
    for it in D["items"]:
        it = dict(it)
        # (a choice only a learning/reference printing read: dropped; the readings say who read what)
        if dropped_labels:
            mine = {r[1] for r in it.get("readings", []) if r[0].rsplit(" - ", 1)[0] not in dropped_labels}
            keep = [o for o in it["options"] if o[0] == "" or o[0] in mine]
            n_opts += len(it["options"]) - len(keep)
            if not keep:
                n_items += 1
                continue
            it["options"] = keep
            if it["vote_choice"] not in {o[0] for o in keep} and it["word"] not in {o[0] for o in keep}:
                it["word"] = keep[0][0]
        it.pop("readings", None)
        pics = []
        for pc in it["pictures"]:
            key = os.path.basename(pc["img"]).rsplit(".", 1)[0].split("_", 1)[1]
            if key not in allowed or index.get(pc["page"]) not in allowed:
                raise VolunteerError(f"a picture of printing {key!r} (page {pc['page']}) is in the package, but "
                                     "that printing is not public domain and shown")
            pics.append(pc)
        if not pics:
            n_items += 1
            continue
        it["pictures"] = pics
        v = vol(pics[0]["page"])
        if v:
            it["volume"] = v
        items.append(it)
    out["items"] = items
    for i, it in enumerate(items):          # (numbers 1..n again if some were left out)
        it["n"] = i + 1
    for pg in D["pages"]:
        if index.get(pg["id"]) not in allowed:
            raise VolunteerError(f"page {pg['id']} of a printing that is not public domain and shown is in the package")
    out["pages"] = [{**pg, "auto": _strip_notes(pg.get("auto"))} for pg in D["pages"]]
    out["edited_pages"] = {pid: {**v, "program": _strip_notes(v.get("program"))}
                           for pid, v in D.get("edited_pages", {}).items() if index.get(pid) in allowed}
    log(f"  {len(D['items']) - len(items)} words left out, {n_opts} choices left out (only a learning/reference "
        "printing had them)" if dropped_labels else "  nothing left out of the words")
    return out


def only_passages(pr, data, log=print):
    """A project's "passages_file" (``{"passages": [{"page": page id, "ks": [first word, last word], "box": [l, t, r, b]}]}``,
    the words' numbers of the text and the box in the page's pixels): only the words in doubt inside those passages are
    asked, and each page shows the passage's box (not the whole area read), so a volunteer checks just the passage."""
    f = pr.path(pr["passages_file"])
    passages = _load(f)["passages"]
    spans = [(p["ks"][0], p["ks"][1]) for p in passages]
    items = [it for it in data["items"] if any(a <= it["k"] <= b for a, b in spans)]
    for n, it in enumerate(items, 1):
        it["n"] = n
    log(f"  passages only: {len(items)} of {len(data['items'])} words, {len(passages)} passages")
    data["items"] = items
    boxes = {}
    for p in passages:
        boxes.setdefault(p["page"], []).append({"box": list(p["box"])})
    for pg in data["pages"]:
        if pg["id"] in boxes:
            pg["regions"] = boxes[pg["id"]]
            pg["auto"] = [dict(b) for b in boxes[pg["id"]]]
            pg["edited"] = False
    return data


def crop_clarity(path, line_h=None):
    """How clear a close-up is: the ink's contrast (dark against paper) times the strength of its edges, on the picture
    scaled so a text line is the same height whatever the scan's resolution.  Bigger = clearer."""
    try:
        im = Image.open(path).convert("L")
    except OSError:
        return 0.0
    if line_h:
        f = 80.0 / max(1, line_h)
        im = im.resize((max(8, int(im.width * f)), max(8, int(im.height * f))), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float32)
    if a.size < 64:
        return 0.0
    lo, hi = np.percentile(a, 3), np.percentile(a, 60)
    contrast = max(0.0, (hi - lo) / 255.0)
    gy, gx = np.abs(np.diff(a, axis=0))[:, :-1], np.abs(np.diff(a, axis=1))[:-1, :]
    g = np.hypot(gx, gy).ravel()
    edge = float(np.mean(np.sort(g)[-max(1, g.size // 20):])) / 255.0      # (the sharpest 5%: the letters' edges)
    return contrast * edge


def order_pictures(items, src, margin=0.08):
    """Each word's pictures: the clearer printing's first (the page shows the first one).  A picture of the exact word
    comes before one of only its line; otherwise by ``crop_clarity``; when two are within ``margin`` of each other the
    printing that is clearer over the whole book goes first.  -> {printing: median clarity}."""
    score, per = {}, {}
    for it in items:
        for pc in it["pictures"]:
            h = (pc.get("at") or [0, 0, 0, 0])
            lh = (h[3] - h[1]) if len(h) == 4 else None
            sc = crop_clarity(os.path.join(src, pc["img"]), lh)
            score[id(pc)] = sc
            per.setdefault(pc["printing"], []).append(sc)
    med = {k: float(np.median(v)) for k, v in per.items() if v}
    for it in items:
        pics = it["pictures"]
        if len(pics) < 2:
            continue

        def worse_place(pc):
            return bool(pc.get("approx") or pc.get("whole_line"))

        def better(a, b):                   # a before b?
            if worse_place(a) != worse_place(b):
                return not worse_place(a)
            sa, sb = score[id(a)], score[id(b)]
            if abs(sa - sb) <= margin * max(sa, sb, 1e-9):
                return med.get(a["printing"], 0) >= med.get(b["printing"], 0)
            return sa > sb
        best = pics[0]
        for pc in pics[1:]:
            if better(pc, best):
                best = pc
        if best is not pics[0]:
            pics.remove(best)
            pics.insert(0, best)
    return med


def scan(out_dir):
    """The last look: forbidden fields and names anywhere in what was written.  Raises VolunteerError."""
    found, terms = [], FORBIDDEN_TERMS + private_names()
    allowed_top = {"review.html", "data.json", "img"}
    for name in os.listdir(out_dir):
        if name not in allowed_top:
            found.append(f"unexpected file {name}")

    def check_text(where, s):
        low = s.lower()
        for t in terms:
            if t in low:
                found.append(f"{t!r} in {where}")

    def walk(x, where):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in FORBIDDEN_KEYS:
                    found.append(f"field {k!r} in {where}")
                check_text(where + " (a key)", str(k))
                walk(v, where)
        elif isinstance(x, list):
            for v in x:
                walk(v, where)
        elif isinstance(x, str):
            check_text(where, x)

    walk(_load(os.path.join(out_dir, "data.json")), "data.json")
    check_text("review.html", open(os.path.join(out_dir, "review.html"), encoding="utf8").read())
    for root, _, files in os.walk(os.path.join(out_dir, "img")):
        for f in files:
            check_text("a picture's name", f)
            if not f.endswith(".webp"):
                found.append(f"unexpected picture file {f}")
    if found:
        raise VolunteerError("the copy carries what it must not: " + "; ".join(found[:12]))


def _size(d):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs)


def make(pr, out_dir, scale=0.75, quality=65, page_quality=60, log=print, page_scale=1.0):
    src = os.path.join(pr.folder, "review")
    if not os.path.exists(os.path.join(src, "data.json")):
        raise VolunteerError(f"no review package in {src}: run the 'review' command first")
    allowed = allowed_printings(pr)
    if not allowed:
        raise VolunteerError("no printing is marked \"public_domain\": true (and shown) in the project")
    index = _load(os.path.join(pr.work, "pages_index.json"))
    D = _load(os.path.join(src, "data.json"))
    data = clean_data(pr, D, allowed, index, log)
    if pr.get("passages_file"):
        data = only_passages(pr, data, log)
    if pr.get("volunteer_note"):
        data["note"] = pr["volunteer_note"]         # (shown to the volunteer by the site: {"en": ..., "he": ...})
    med = order_pictures(data["items"], src)
    log("  the clearer printing's picture first: median clarity " + ", ".join(f"{k} {v:.3f}" for k, v in med.items()))
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "img", "near"))
    os.makedirs(os.path.join(out_dir, "img", "pages"))
    for it in data["items"]:
        for pc in it["pictures"]:
            f = pc["img"].rsplit(".", 1)[0] + ".webp"
            if not os.path.exists(os.path.join(out_dir, f)):
                _small(os.path.join(src, pc["img"]), os.path.join(out_dir, f), scale, quality)
            pc["img"] = f          # (w, h and the box stay the picture's own size: the page draws it that size)
    used = {pc["page"] for it in data["items"] for pc in it["pictures"]}
    data["pages"] = [pg for pg in data["pages"] if pg["id"] in used]
    for pg in data["pages"]:
        f = pg["img"].rsplit(".", 1)[0] + ".webp"
        _small(os.path.join(src, pg["img"]), os.path.join(out_dir, f), page_scale, page_quality)
        pg["img"] = f
    data["edited_pages"] = {k: v for k, v in data["edited_pages"].items() if k in used}
    if "page_lines" in data:
        data["page_lines"] = {k: v for k, v in data["page_lines"].items() if k in used}
    open(os.path.join(out_dir, "data.json"), "w", encoding="utf8").write(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    html = open(os.path.join(src, "review.html"), encoding="utf8").read()
    tag = '<script src="data.js"></script>'
    if tag not in html:
        raise VolunteerError("review.html no longer has its data.js line: change volunteer.py")
    html = html.replace(tag, "")
    html = html.replace("</head>", "<style>#mixups,#explain{display:none}</style>\n</head>", 1)
    open(os.path.join(out_dir, "review.html"), "w", encoding="utf8").write(html)
    scan(out_dir)
    before, after = _size(src), _size(out_dir)
    log(f"volunteer package: {len(data['items'])} words, {len(data['pages'])} pages; {before / 1e6:.1f} MB -> "
        f"{after / 1e6:.1f} MB in {out_dir}; scan for forbidden names and fields passed")
    return before, after


# ------------------------------------------------------------------------------------------ boxes only
def _page_key(pid):
    m = re.match(r"^(.*?)(\d+)$", pid)
    return (m.group(1), int(m.group(2))) if m else (pid, 0)


PICTURE_WIDTH = 1000


def _picture_size(ow, oh, width=PICTURE_WIDTH):
    w = min(width, ow)
    return w, max(1, round(oh * w / ow))


def _to_picture(box, sx, sy, w, h):
    x0, y0, x1, y1 = box
    return [max(0, min(w, round(x0 * sx))), max(0, min(h, round(y0 * sy))),
            max(0, min(w, round(x1 * sx))), max(0, min(h, round(y1 * sy)))]


def _boxes_scan(out_dir):
    """The last look at a boxes-only package: only boxes.json and img/pages/*.webp, no forbidden names."""
    found, terms = [], FORBIDDEN_TERMS + private_names()
    for name in os.listdir(out_dir):
        if name not in ("boxes.json", "img"):
            found.append(f"unexpected file {name}")
    for root, dirs, files in os.walk(os.path.join(out_dir, "img")):
        if os.path.relpath(root, out_dir).replace("\\", "/") != "img/pages" and files:
            found.append("a picture outside img/pages")
        for f in files:
            if not f.endswith(".webp"):
                found.append(f"unexpected picture file {f}")
            for t in terms:
                if t in f.lower():
                    found.append(f"{t!r} in a picture's name")

    def walk(x, where):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in FORBIDDEN_KEYS:
                    found.append(f"field {k!r} in {where}")
                walk(v, where)
                if any(t in str(k).lower() for t in terms):
                    found.append(f"a forbidden name in a key of {where}")
        elif isinstance(x, list):
            for v in x:
                walk(v, where)
        elif isinstance(x, str):
            low = x.lower()
            found.extend(f"{t!r} in {where}" for t in terms if t in low)

    walk(_load(os.path.join(out_dir, "boxes.json")), "boxes.json")
    if found:
        raise VolunteerError("the copy carries what it must not: " + "; ".join(found[:12]))


def _flags_by_page(pr):
    f = os.path.join(pr.work, "layout_flags.json")
    return _load(f).get("pages", {}) if os.path.exists(f) else {}


def make_boxes(pr, out_dir, width=PICTURE_WIDTH, quality=70, need_share=0.2, log=print):
    """boxes.json + img/pages/*.webp (about `width` pixels wide) from the project's current areas."""
    allowed = allowed_printings(pr)
    if not allowed:
        raise VolunteerError("no printing is marked \"public_domain\": true (and shown) in the project")
    rf = os.path.join(pr.folder, "regions.json")
    if not os.path.exists(rf):
        raise VolunteerError(f"no areas yet ({rf}): run the 'areas' command first")
    regions = _load(rf)["pages"]
    index = _load(os.path.join(pr.work, "pages_index.json"))
    flags = _flags_by_page(pr)
    vol = _volume_finder(pr, index)
    confs = _page_word_confs(pr)
    import numpy as np
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(os.path.join(out_dir, "img", "pages"))
    pages, skipped, ids = [], 0, set(regions)
    known_empty = set(pr.get("known_empty_pages") or [])      # pages where the known text has no gloss: an empty page is right
    scales = {}
    nogray = {}
    for pid in sorted(regions, key=_page_key):
        if index.get(pid) not in allowed:
            skipped += 1
            continue
        png = os.path.join(pr.work, "pages", pid + ".png")
        im = Image.open(png).convert("L")
        ow, oh = im.size
        w, h = _picture_size(ow, oh, width)
        im.resize((w, h), Image.LANCZOS).save(os.path.join(out_dir, "img", "pages", pid + ".webp"), "WEBP",
                                              quality=quality, method=6)
        sx, sy = w / ow, h / oh
        scales[pid] = (sx, sy, w, h)
        regs = [] if regions[pid].get("none_here") else regions[pid].get("regions", [])
        cr = _gutter.settings(pr, index.get(pid))
        gutter_flags = []
        if cr and regs:
            new, _chg, probs = _gutter.split_wide(np.array(Image.open(png).convert("L")), [r["box"] for r in regs],
                                                  page_ok=pid in cr["full_width_ok_pages"])
            regs = [{"box": b} for b in new]
            gutter_flags = [{"box": b, "rule": "columns", "why": f"This box runs across both columns ({why})."}
                            for b, why in probs]
        boxes = [_to_picture(r["box"], sx, sy, w, h) for r in regs]
        fl = []
        for g in gutter_flags:
            gb = _to_picture(g["box"], sx, sy, w, h)
            fl.append({"box": boxes.index(gb) if gb in boxes else gb, "rule": "columns", "text": g["why"]})
        for g in flags.get(pid, []):
            gb = _to_picture(g["box"], sx, sy, w, h)
            fl.append({"box": boxes.index(gb) if gb in boxes else gb, "rule": g.get("rule"),
                       "text": g.get("why", "")})
        gray = np.array(im)
        hand = bool(regions[pid].get("edited")) and bool(boxes)
        sure = page_sureness(gray, [r["box"] for r in regs], hand, list(flags.get(pid, [])) + gutter_flags,
                             confs.get(pid, []))
        sugg = []
        if not boxes:
            nogray[pid] = np.array(im.resize((w, h), Image.LANCZOS))
        m = re.match(r"^(.*?)(\d+)$", pid)
        prev = f"{m.group(1)}{int(m.group(2)) - 1}" if m and f"{m.group(1)}{int(m.group(2)) - 1}" in ids else None
        rec = {"page": pid, "width": w, "height": h, "boxes": boxes, "flags": fl, "sure": sure,
               "suggested": sugg, "prev": prev}
        v = vol(pid)
        if v:
            rec["volume"] = v
        pages.append(rec)
    for p in pages:
        if p["page"] in nogray:
            p["suggested"] = _suggest_for(p, pages, nogray[p["page"]], out_dir)
    # the line, per printing (page ids' letters): the least sure ~20% of its pages that have boxes and no hand-drawn areas
    lines = {}
    for pre in sorted({_page_key(p["page"])[0] for p in pages}):
        cand = sorted(p["sure"] for p in pages if _page_key(p["page"])[0] == pre and p["boxes"] and p["sure"] < 100)
        lines[pre.rstrip("_")] = cand[int(len(cand) * need_share)] if cand else 0
    known = None
    if (pr.get("reference") or pr.get("references")) and pr.get("known_text_check", True):
        from . import knowntext
        known = knowntext.check(pr, log)
    for p in pages:
        line = lines[_page_key(p["page"])[0].rstrip("_")]
        p["needs_person"] = bool(not p["boxes"] or p["flags"] or p["sure"] < line)
        if not p["boxes"] and p["page"] in known_empty:
            p["needs_person"] = False
            p["known_empty"] = True
        if known:
            # what the known text says (the counts and boxes only: none of its words goes into the package)
            ok, miss = knowntext.page_verdict(known, p["page"])
            sx, sy, pw, ph = scales[p["page"]]
            if miss:
                p["known_missing"] = [{"words": m["words"], "where": m["where"],
                                       "box": _to_picture(m["box"], sx, sy, pw, ph) if m["box"] else None} for m in miss]
                p["needs_person"] = True
            elif ok:
                p["known_confirmed"] = True
                p["needs_person"] = False
            if not p["boxes"] and p["page"] in known["empty"]:
                p["needs_person"] = False
                p["known_empty"] = True
    out = {"project": pr["key"], "needs_person_below": lines, "pages": pages}
    if pr.get("volunteer_note"):
        out["note"] = pr["volunteer_note"]
    json.dump(out, open(os.path.join(out_dir, "boxes.json"), "w", encoding="utf8"), ensure_ascii=False, separators=(",", ":"))
    _boxes_scan(out_dir)
    log(f"boxes package: {len(pages)} pages ({skipped} of other printings left out), "
        f"{sum(len(p['boxes']) for p in pages)} boxes, {sum(len(p['flags']) for p in pages)} flags; "
        f"{sum(p['needs_person'] for p in pages)} need a person (sure below {lines}); "
        f"{_size(out_dir) / 1e6:.1f} MB in {out_dir}; scan for forbidden names and fields passed")
    return pages


def _suggest_for(rec, pages, gray, out_dir):
    """rec's page has no boxes: the two nearest pages before and the two nearest after, of its printing, that have boxes, their
    boxes scaled to this picture, fitted to its ink (see suggest_from_neighbours)."""
    pre, num = _page_key(rec["page"])
    near = [(abs(n - num), n < num, q) for q in pages for pre2, n in [_page_key(q["page"])]
            if pre2 == pre and q["boxes"] and n != num]
    sets = []
    for before in (True, False):
        for dist, _, q in sorted((x for x in near if x[1] == before), key=lambda t: t[0])[:2]:
            sx, sy = rec["width"] / q["width"], rec["height"] / q["height"]
            with Image.open(os.path.join(out_dir, "img", "pages", q["page"] + ".webp")) as qi:
                hh = _header_height(np.array(qi.convert("L")), q["boxes"])
            sets.append((dist, [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in q["boxes"]], round(hh * sy)))
    sets.sort(key=lambda t: t[0])
    return suggest_from_neighbours(gray, [t[1] for t in sets], header_hs=[t[2] for t in sets])


def refresh_suggestions(out_dir):
    """Rebuild only the "suggested" field of a finished boxes package, in place, from its own pictures."""
    import numpy as np
    f = os.path.join(out_dir, "boxes.json")
    d = _load(f)
    pages = d["pages"]
    changed = {}
    for rec in pages:
        if rec["boxes"]:
            rec["suggested"] = []
            continue
        with Image.open(os.path.join(out_dir, "img", "pages", rec["page"] + ".webp")) as im:
            gray = np.array(im.convert("L"))
        rec["suggested"] = _suggest_for(rec, pages, gray, out_dir)
        changed[rec["page"]] = len(rec["suggested"])
    json.dump(d, open(f, "w", encoding="utf8"), ensure_ascii=False, separators=(",", ":"))
    return changed


def take_in(pr, answers_file, out_file=None, width=PICTURE_WIDTH, log=print):
    """Read volunteers' areas ({page: [[x0,y0,x1,y1], ...]} in the picture's pixels, optionally {"project", "pages"}),
    scale them back to the project's pixels and write them, as the editor does, into regions_edited.json (out_file).
    Only pages whose areas differ from the project's current ones are written.  Returns the pages changed."""
    from .areas import shape
    got = _load(answers_file)
    if "pages" in got and isinstance(got["pages"], dict):
        if got.get("project") not in (None, pr["key"]):
            raise VolunteerError(f"{answers_file} is for the project {got.get('project')!r}, not {pr['key']!r}")
        got = got["pages"]
    current = _load(os.path.join(pr.folder, "regions.json"))["pages"]
    out_file = out_file or os.path.join(pr.folder, "regions_edited.json")
    base = _load(out_file) if os.path.exists(out_file) else {}
    pages = base.get("pages", {})
    changed = []
    for pid, boxes in got.items():
        if pid not in current:
            raise VolunteerError(f"page {pid!r} is not in the project")
        png = os.path.join(pr.work, "pages", pid + ".png")
        with Image.open(png) as im:
            ow, oh = im.size
        regs = [] if current[pid].get("none_here") else current[pid].get("regions", [])
        pw, ph = _picture_size(ow, oh, width)      # (the picture's size: the same rule as make_boxes)
        sx, sy = ow / pw, oh / ph
        asked = []
        for b in boxes:
            if len(b) != 4 or not (b[0] < b[2] and b[1] < b[3]):
                raise VolunteerError(f"page {pid}: a box that is not [x0,y0,x1,y1] with room inside: {b}")
            keep = next((r for r in regs
                         if _to_picture(r["box"], pw / ow, ph / oh, pw, ph) == [int(v) for v in b]), None)
            if keep:
                asked.append(shape(keep, keep.get("note")))
            else:
                asked.append({"box": [max(0, min(ow, round(b[0] * sx))), max(0, min(oh, round(b[1] * sy))),
                                      max(0, min(ow, round(b[2] * sx))), max(0, min(oh, round(b[3] * sy)))],
                              "note": "drawn by a volunteer"})
        now = [r["box"] for r in regs]
        if [a["box"] for a in asked] == now:
            continue
        pages[pid] = {"regions": asked, "none_here": not asked, "edited": True,
                      "program": [{"box": r["box"]} for r in regs]}
        changed.append(pid)
    if changed:
        if os.path.exists(out_file):
            shutil.copy(out_file, out_file + f".before-volunteers-{time.strftime('%Y%m%d-%H%M%S')}")
        base.update({"project": pr["key"], "pages": pages,
                     "saved": time.strftime("%Y-%m-%d %H:%M"),
                     "about": base.get("about", "Areas drawn by hand.")})
        json.dump(base, open(out_file, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    log(f"{len(got)} pages read, {len(changed)} with changed areas" + (f" -> {out_file}" if changed else ""))
    return changed


# ------------------------------------------------------------------ how sure, who needs a person, suggestions
def suggest_boxes(gray):
    """The program's loose guess at a page's text areas, for a page with none: the largest text blocks (lines joined
    sideways and a little downwards, the top header band and the foot left out), cut into columns, in reading order.
    [] when nothing is found."""
    import cv2
    import numpy as np
    from . import columns as C
    H, W = gray.shape
    ink = (C.ink_of(gray) > 0).astype(np.uint8)
    ink[:int(H * 0.08)] = 0
    ink[int(H * 0.95):] = 0
    side = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, W // 70), 3)))
    block = cv2.dilate(side, cv2.getStructuringElement(cv2.MORPH_RECT, (3, max(3, H // 60))))
    n, _, stats, _ = cv2.connectedComponentsWithStats(block)
    boxes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w >= W * 0.12 and h >= H * 0.05 and ink[y:y + h, x:x + w].sum() > 0.02 * w * h * 0.3:
            boxes.append([int(x), int(y), int(x + w), int(y + h)])
    if not boxes:
        return []
    return sorted([list(map(int, b)) for b in C.final_areas(gray, boxes)], key=C.order_key)


def _fit_edge(prof, pos, reach, hug=3):
    """The nearest gap in a 1-d ink profile to `pos` (within `reach`): -> (edge, side) or None.  The edge is put
    `hug` pixels out from the ink on the box's side."""
    n = len(prof)
    lo, hi = max(0, pos - reach), min(n, pos + reach + 1)
    best = None
    for q in range(lo, hi):
        if prof[q] == 0:
            d = abs(q - pos)
            if best is None or d < best:
                best = d
    return best


def _header_height(gray, boxes):
    """The height of the running header of a page that has boxes: the ink above its highest box (0 if none, or if it
    is too tall to be a header)."""
    from .snap import _ink
    H = gray.shape[0]
    top = int(min(b[1] for b in boxes))
    ink = _ink(gray)
    ink[:2] = False
    rows = np_rows(ink[:max(0, top - 1)])
    if not rows.any():
        return 0
    idx = rows.nonzero()[0]
    h = int(idx[-1] - idx[0] + 1)
    return h if h <= 0.05 * H else 0


def np_rows(ink):
    return ink[:, 2:-2].sum(axis=1) > 2


def fit_boxes(gray, boxes, reach_share=0.03, header_h=0):
    """Boxes from another page fitted to this page's ink: each edge moves to the nearest blank row/column (within
    reach_share of the page), then is pulled in to `hug` pixels from the text.  None if the fit is poor (an edge
    with no gap near, a box with no text in it, boxes now overlapping)."""
    import numpy as np
    from .snap import _ink
    H, W = gray.shape
    ink = _ink(gray)
    ink[:2], ink[-2:], ink[:, :2], ink[:, -2:] = False, False, False, False
    if header_h:                           # (the running header is not a box's text: its height as the neighbour has it)
        r0 = np_rows(ink[:int(H * 0.2)])
        if r0.any():
            ink[:int(r0.nonzero()[0][0]) + header_h] = False
    rx, ry = max(6, int(W * reach_share)), max(6, int(H * reach_share))
    out = []
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 20 or y1 - y0 < 10:
            return None
        # the inner part decides what the text is (a few pixels in, so the neighbour's ink beside it is not taken)
        for _ in range(2):
            cols = ink[y0:y1, :].sum(axis=0)
            rows = ink[:, x0:x1].sum(axis=1)
            fit = []
            for prof, pos, reach, span in ((cols, x0, rx, y1 - y0), (cols, x1, rx, y1 - y0),
                                           (rows, y0, ry, x1 - x0), (rows, y1, ry, x1 - x0)):
                # a "gap" is a line with next to no ink (scanner specks and edge shadows are not text)
                p = np.where(prof <= max(1, 0.01 * span), 0, prof)
                d = _fit_edge(p, pos, reach)
                if d is None:
                    return None
                fit.append(p)
            x0, x1 = _hug(fit[0], x0, rx, +1), _hug(fit[1], x1, rx, -1)
            y0, y1 = _hug(fit[2], y0, ry, +1), _hug(fit[3], y1, ry, -1)
            if None in (x0, x1, y0, y1):
                return None
        if x1 - x0 < 20 or y1 - y0 < 10 or ink[y0:y1, x0:x1].sum() < 0.01 * (x1 - x0) * (y1 - y0) * 0.3:
            return None
        out.append([int(x0), int(y0), int(x1), int(y1)])
    if _overlaps(out):
        return None
    return out


def _hug(prof, pos, reach, inward, hug=3):
    """From the box's edge `pos`: the edge of the text nearest to it, found as the nearest blank spot, then the first
    ink going `inward` from there, less `hug` pixels."""
    n = len(prof)
    cand = [q for q in range(max(0, pos - reach), min(n, pos + reach + 1)) if prof[q] == 0]
    if not cand:
        return None
    q = min(cand, key=lambda c: abs(c - pos))
    # walk inward through the blank run, to the ink
    i = q
    while 0 <= i < n and prof[i] == 0:
        i += inward
    if not (0 <= i < n):
        return None
    return int(max(0, min(n, i - inward * hug)))


def suggest_from_neighbours(gray, neighbour_sets, max_share=0.6, header_hs=()):
    """A guess for a page with no boxes: the boxes of the nearest pages before and after (same printing) that have
    boxes -- each set in this picture's pixels -- fitted to the page's ink; the first set that fits well.  [] when no
    neighbour has boxes, or none fits, or a box would cover most of the page (never a whole-page box)."""
    H, W = gray.shape
    for i, boxes in enumerate(neighbour_sets):
        if any((b[2] - b[0]) * (b[3] - b[1]) > max_share * W * H for b in boxes):
            continue                    # (a neighbour's whole-page box is no pattern to follow)
        got = fit_boxes(gray, boxes, header_h=header_hs[i] if i < len(header_hs) else 0)
        if got and not any((b[2] - b[0]) * (b[3] - b[1]) > max_share * W * H for b in got):
            return got
    return []


def _cut_ink(ink, box):
    """How much ink crosses the box's edges (a line cut through by the box)."""
    H, W = ink.shape
    x0, y0, x1, y1 = [int(v) for v in box]
    n = 0
    for y, out in ((y0, y0 - 1), (y1 - 1, y1)):
        if 0 <= out < H:
            n += int((ink[y, x0:x1] & ink[out, x0:x1]).sum())
    for x, out in ((x0, x0 - 1), (x1 - 1, x1)):
        if 0 <= out < W:
            n += int((ink[y0:y1, x] & ink[y0:y1, out]).sum())
    return n


def _overlaps(boxes):
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if w > 0 and h > 0 and w * h > 0.05 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])):
                return True
    return False


def page_sureness(gray, boxes, hand_drawn, flags, word_confs):
    """0-100: how sure the program is of a page's areas.  From what the tool knows: boxes drawn by hand (100);
    each layout-rule flag (-25); ink crossing the boxes' edges (a line cut); how much of the body's ink the boxes
    cover (a low weight: a page of the main text in the middle is rightly left out); boxes overlapping; the
    readers' confidence in the words inside (when the page was read).  No boxes: 0."""
    import numpy as np
    from . import columns as C
    if not boxes:
        return 0
    if hand_drawn:
        return 100
    H, W = gray.shape
    ink = C.ink_of(gray) > 0
    body = np.zeros_like(ink)
    body[int(H * 0.08):int(H * 0.95)] = True
    inside = np.zeros_like(ink)
    for x0, y0, x1, y1 in boxes:
        inside[int(y0):int(y1), int(x0):int(x1)] = True
    cov = float((ink & body & inside).sum()) / max(1, int((ink & body).sum()))
    cut = sum(_cut_ink(ink, b) for b in boxes)
    s_cut = 100 * (1 - min(1.0, cut / 1200))
    s_cov = 100 * min(1.0, cov / 0.5)
    if word_confs:
        low = sum(c < 0.8 for c in word_confs) / len(word_confs)
        mean = sum(word_confs) / len(word_confs)
        s_conf = 0.5 * 100 * max(0.0, min(1.0, (mean - 0.9) / 0.1)) + 0.5 * 100 * (1 - min(1.0, low / 0.08))
        s = 0.4 * s_cut + 0.4 * s_conf + 0.2 * s_cov
    else:
        s = s_cov      # (a printing nobody read: no word confidence; the cut-ink part is left out, the parts it has remain)
    s -= 25 * len(flags)
    if _overlaps(boxes):
        s -= 20
    return int(round(max(0, min(99, s))))      # (100 only for boxes drawn by hand)


def _page_word_confs(pr):
    f = os.path.join(pr.work, "words.json")
    out = {}
    if os.path.exists(f):
        for w in _load(f).get("words", []):
            for v in (w.get("where") or {}).values():
                if isinstance(v, list) and v:
                    out.setdefault(v[0], []).append(w.get("conf", 1.0))
                    break
    return out
