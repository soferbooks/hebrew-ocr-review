"""The printer's footnotes at a page's foot (rules.py, rule b), read as a text of their own.

In the Vilna Shas the printer set short notes under the commentaries: each starts with a letter and a bracket
("א)", "ב)" ...) answering the same mark in the text above it (the mishnah or a commentary).  The layout rules keep
them out of the commentary's areas and list their lines (work/footnote_areas.json).  Here they are read and split:

- each page's footnote lines are read in order (the PDF's text layer where the printing has one, else the page's
  Tesseract reading, work/tsv) and cut into notes at each mark;
- each note's mark is looked for in the text above the notes on that page (a word that is the mark, or begins or
  ends with it): its place is the note's anchor;
- footnotes.json: [{page, mark, text, anchor: {box, word} or null}], and work/footnote_marks.json: the anchors'
  boxes by page, which the text step (merge.py) uses to take the marks out of the commentary's words (a mark read
  as a stray letter).

Each block of notes stands under a text (rules.note_blocks_of: "commentary", "main text" or "another text"); only
those under the commentary and the main text are read as ours.  "python -m hebrew_ocr_review footnotes project.json"
reads them with the full OCR vote: a project of their own in <folder>/footnotes (the same printings, each reading
the footnote areas the rules found, through the same engines and vote), whose words are then cut into notes at
their marks (footnotes.json).

Nothing here is about one book.
"""
import json
import os
import re

from . import rules

# a mark: one or two letters and a bracket, the bracket either side (a text layer often turns it round)
MARK = re.compile(r"^[^\w\s]?([א-ת]{1,2})[()]|^[()]([א-ת]{1,2})$|^([א-ת]{1,2})[()]$")


def mark_of(t):
    m = MARK.match(t or "")
    if not m:
        return None
    g = next(g for g in m.groups() if g)
    # (two letters are a mark only as a number - יא, כג; "(דף" opening a reference is a word)
    if len(g) == 2 and not (g[0] in "יכלמנסעפצ" and g[1] in "אבגדהוזחט"):
        return None
    return g


LETTERS = "אבגדהוזחטיכלמנסעפצקרשת"
# (the letters a reader takes a mark's letter for)
LOOKS = {"ב": "נכ", "ג": "נ", "ד": "ר", "ה": "חת", "ו": "יז", "ז": "ו", "ח": "הת", "ט": "מ", "י": "ו", "כ": "ב",
         "ל": "", "מ": "ט", "נ": "בג", "ס": "ם", "ע": "צ", "פ": "", "צ": "ע", "ק": "", "ר": "ד", "ש": "", "ת": "ח"}
LOOSE = re.compile(r"^[^\w\s]?([א-ת])[^\w\s]{0,2}$|^[^\w\s]?([א-ת])[()\]<>{}\[]|^([א-ת])[ןוז]$")


def _next(m):
    return LETTERS[LETTERS.index(m) + 1] if m in LETTERS[:-1] else None


def _is(letter, want):
    return letter == want or letter in LOOKS.get(want, "")


def page_marks(tokens, known=()):
    """The notes' marks in one reader's words of a page, in reading order: [(index, letter)].  The marks run in order
    א ב ג ... on a page: a word is the next mark when it is that letter (or one a reader takes it for) with a bracket
    ("א)", "א(", "א]", "נ<" for ב), a mark glued to the note's first word ("א)ר"ל"), or the letter alone ("ב'", "ד"), or
    with its bracket read as ן or ו ("אן" for "א)") - an ordinary word is never one.  When the mark after next is found first, the one missed is looked for between
    them, as any short word starting with its letter ("דו" for "ד)").  A mark read without its bracket counts only
    right after a note's end (a word ending "." or ":"), so a number in a reference ("דף כ'") is never one."""
    known = set(known)
    out, want = [], (_next(max(known, key=LETTERS.index)) if known else "א")
    for k, t in enumerate(tokens):
        m = MARK.match(t)
        if not m and (k == 0 or tokens[k - 1].rstrip()[-1:] in ".:"):
            m = LOOSE.match(t)                       # (a mark read without its bracket: only where a note ended)
            if m and not re.search(r"[()\[\]<>{}]", t) and next(g for g in m.groups() if g) != want:
                m = None                             # ("ב'": the letter itself, not one it is taken for)
        got = next((g for g in m.groups() if g), None) if m else None
        if got and len(got) == 1 and want and _is(got, want):
            out.append((k, want))
            want = _next(want)
        elif got and len(got) == 1 and want and _next(want) and _is(got, _next(want)) and MARK.match(t):
            prev = out[-1][0] if out else -1
            miss = next((x for x in range(prev + 1, k) if len(tokens[x]) <= 2 and tokens[x]
                         and _is(tokens[x][0], want)), None)
            if miss is not None:
                out.append((miss, want))
            out.append((k, _next(want)))
            want = _next(_next(want))
    # (a letter still missing before the last one found - a note in the other column, read after the later ones -
    # is looked for again anywhere a note may start, read without its bracket)
    have = {m for _, m in out} | known
    top = max((LETTERS.index(m) for m in have), default=-1)
    for want in [c for c in LETTERS[:max(top, 0)] if c not in have]:
        for k, t in enumerate(tokens):
            if any(k == x for x, _ in out) or not (k == 0 or tokens[k - 1].rstrip()[-1:] in ".:"):
                continue
            m = MARK.match(t) or LOOSE.match(t)
            got = next((g for g in m.groups() if g), None) if m else None
            if got == want and want not in known:
                out.append((k, want))
                break
    return sorted(out)


def _words_in(words, boxes):
    out = []
    for w in words:
        if any(rules._inside({"box": w["box"]}, b) for b in boxes):
            out.append(w)
    return out


def _reading_order(words, lh):
    rows = []
    for w in sorted(words, key=lambda w: (w["box"][1] + w["box"][3]) / 2):
        cy = (w["box"][1] + w["box"][3]) / 2
        for r in rows:
            if abs(r["cy"] - cy) <= 0.5 * lh:
                r["w"].append(w)
                break
        else:
            rows.append({"cy": cy, "w": [w]})
    return [w for r in rows for w in sorted(r["w"], key=lambda w: -w["box"][2])]


def make(pr, layers, log=print):
    f = os.path.join(pr.work, "footnote_areas.json")
    if not os.path.exists(f):
        return []
    blocks_by = json.load(open(f, encoding="utf8")).get("pages", {})
    areas = {pid: [b for bl in bls for b in bl["lines"]] for pid, bls in blocks_by.items()}
    under_of = {(pid, tuple(b)): bl["under"] for pid, bls in blocks_by.items() for bl in bls for b in bl["lines"]}
    notes, marks, text_marks = [], {}, {}
    for pid, boxes in sorted(areas.items()):
        tsv, layer = rules.page_words(pr, pid, layers)
        words = layer or tsv
        if not words or not boxes:
            continue
        lh = sorted(b[3] - b[1] for b in boxes)[len(boxes) // 2] or 40
        mine = _reading_order(_words_in(words, boxes), lh)
        cur = None
        for w in mine:
            m = mark_of(w["t"])
            if m:
                where = next((b for b in boxes if rules._inside({"box": w["box"]}, b)), None)
                cur = {"page": pid, "mark": m, "words": [], "box": list(w["box"]),
                       "under": under_of.get((pid, tuple(where)), "another text") if where else "another text"}
                notes.append(cur)
                rest = MARK.sub("", w["t"]).strip()
                if rest:
                    cur["words"].append(rest)
                continue
            if cur is not None and cur["page"] == pid:
                cur["words"].append(w["t"])
        # each mark in the text above the notes
        top = min(b[1] for b in boxes)
        above = [w for w in (tsv + layer) if w["box"][3] <= top + 0.5 * lh
                 and not any(rules._inside({"box": w["box"]}, b) for b in boxes)]
        for letter in LETTERS:                       # (every mark in the text above, for the notes read later)
            cand = [w for w in above if mark_of(w["t"]) == letter or
                    re.search(r"[()]" + letter + r"$|^" + letter + r"[()]", w["t"])]
            if cand:
                w = max(cand, key=lambda w: w["box"][3])
                text_marks.setdefault(pid, {})[letter] = {"box": [int(v) for v in w["box"]], "word": w["t"]}
        for n in [n for n in notes if n["page"] == pid]:
            cand = [w for w in above if mark_of(w["t"]) == n["mark"] or
                    re.search(r"[()]" + re.escape(n["mark"]) + r"$|^" + re.escape(n["mark"]) + r"[()]", w["t"])]
            if cand:
                # (the nearest above the notes: marks are set close to the notes they open)
                w = max(cand, key=lambda w: w["box"][3])
                n["anchor"] = {"box": [int(v) for v in w["box"]], "word": w["t"]}
                marks.setdefault(pid, []).append(n["anchor"]["box"])
            else:
                n["anchor"] = None
    out = [{"page": n["page"], "mark": n["mark"], "under": n["under"], "text": " ".join(n["words"]).strip(),
            "anchor": n.get("anchor"), "read_by": "the page's own text layer or Tesseract (a first reading)"}
           for n in notes]
    # the areas to read with the full vote: the notes under the commentary and the main text
    regs = {pid: [{"box": [min(b[0] for b in bl["lines"]), min(b[1] for b in bl["lines"]),
                           max(b[2] for b in bl["lines"]), max(b[3] for b in bl["lines"])],
                   "note": "footnotes under the " + bl["under"], "under": bl["under"]}
                  for bl in bls if bl["under"] in ("commentary", "main text")]
            for pid, bls in blocks_by.items()}
    json.dump({k: v for k, v in regs.items() if v},
              open(os.path.join(pr.work, "footnote_regions.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    json.dump({"about": "The printer's footnotes (footnotes.py): each note's page, mark, text, and the place of its "
                        "mark in the text above (anchor; null: not found).", "notes": out},
              open(os.path.join(pr.folder, "footnotes.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    json.dump({"about": "Each page's note marks found in the text above its notes (footnotes.py): page -> letter -> "
                        "{box, word}.", "pages": text_marks},
              open(os.path.join(pr.work, "footnote_text_marks.json"), "w", encoding="utf8"), ensure_ascii=False,
              indent=1)
    json.dump({"about": "Where the footnotes' marks stand in the text (footnotes.py): taken out of the commentary's "
                        "words.", "pages": marks},
              open(os.path.join(pr.work, "footnote_marks.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    if out:
        from collections import Counter
        log(f"footnotes: {len(out)} notes on {len(areas)} page(s), {sum(1 for n in out if n['anchor'])} with their "
            f"mark found in the text (footnotes.json); under: "
            + ", ".join(f"{k} {v}" for k, v in Counter(n["under"] for n in out).items()))
    return out


# ---------------------------------------------------------------- read with the full vote
def project(pr):
    """<folder>/footnotes/project.json: the same printings, each reading only the footnote areas (under the
    commentary and the main text) the rules found on its pages.  -> its path."""
    regs = json.load(open(os.path.join(pr.work, "footnote_regions.json"), encoding="utf8"))
    # (areas of notes drawn by hand, for pages whose notes the rules did not find: "footnote_regions_by_hand": a JSON
    # file {page: [{"box": [l, t, r, b], "under": "commentary"}]}; a page given as [] has none.  They replace the
    # rules' areas of that page.)
    hand = pr.get("footnote_regions_by_hand")
    if hand:
        for pid, rs in json.load(open(pr.path(hand), encoding="utf8")).items():
            if pid.startswith("_"):
                continue
            if rs:
                regs[pid] = [{"box": r["box"], "note": r.get("note", "footnotes drawn by hand"),
                              "under": r.get("under", "commentary")} for r in rs]
            else:
                regs.pop(pid, None)
    folder = os.path.join(pr.folder, "footnotes")
    os.makedirs(os.path.join(folder, "work", "pages"), exist_ok=True)
    d = {k: v for k, v in pr.items() if not k.startswith("_")}
    for k in ("notes", "reference", "drop_title_line"):
        d.pop(k, None)
    if pr.get("footnotes_line_vote_weights"):         # (the short notes' lines: the engines that read them best count more)
        d["line_vote_weights"] = pr["footnotes_line_vote_weights"]
    d.pop("footnotes_line_vote_weights", None)
    d["key"] = pr["key"] + "_footnotes"
    d["title"] = (pr.get("title") or pr["key"]) + ": the printer's footnotes"
    d["work"] = "work"
    for k in ("word_list", "word_forms", "fill_decisions"):
        if d.get(k):
            d[k] = pr.path(d[k])
    prints = []
    for p in pr["printings"]:
        pref = p.get("id_prefix", "")
        mine = {pid: v for pid, v in regs.items() if pid.startswith(pref)} if pref else {}
        if not mine and p.get("role") != "anchor":
            continue
        q = dict(p)
        for k in ("pdf", "folder", "images"):
            if isinstance(q.get(k), str):
                q[k] = pr.path(q[k])
        q.pop("layout_rules", None)
        json.dump(mine, open(os.path.join(folder, f"regions_{p['key']}.json"), "w", encoding="utf8"),
                  ensure_ascii=False, indent=1)
        q["areas"] = {"mode": "file", "file": f"regions_{p['key']}.json", "columns": False}
        prints.append(q)
        for pid in mine:                         # (the page pictures already made: used, not made again)
            src = os.path.join(pr.work, "pages", pid + ".png")
            dst = os.path.join(folder, "work", "pages", pid + ".png")
            if os.path.exists(src) and not os.path.exists(dst):
                import shutil
                shutil.copyfile(src, dst)
    d["printings"] = prints
    path = os.path.join(folder, "project.json")
    json.dump(d, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    return path


def split(pr, fpr, log=print, layers=None):
    """The footnotes project's chosen words cut into notes at their marks -> footnotes.json (read with the full
    vote), each note with its page, mark, text, the text it stands under, and where its mark stands above.  The marks
    are found in the anchor printing's own readers (page_marks: the marks run א ב ג ... on a page; the text layer
    first, Tesseract for a mark it missed), and each starts a note at the chosen word that comes after it on its line
    (by its count of words on the line, set right by the first word's letters)."""
    import difflib
    from .vote import key as vkey
    words = json.load(open(os.path.join(fpr.work, "words.json"), encoding="utf8"))["words"]
    if layers is None:
        f = os.path.join(pr.work, "text_layer.json")
        layers = json.load(open(f, encoding="utf8")) if os.path.exists(f) else {}
    first = {}
    for n in json.load(open(os.path.join(pr.folder, "footnotes.json"), encoding="utf8"))["notes"]:
        first.setdefault((n["page"], n["mark"]), n)
    regs = json.load(open(os.path.join(pr.work, "footnote_regions.json"), encoding="utf8"))
    # (a note under the commentary answers a mark in the commentary: the marks read inside its areas, the lowest
    # of each letter - marks are set close above their notes)
    f = os.path.join(pr.folder, "regions.json")
    areas_of = {pid: [r["box"] for r in (v.get("regions") or [])]
                for pid, v in (json.load(open(f, encoding="utf8"))["pages"] if os.path.exists(f) else {}).items()}
    tm = {}
    for pid in regs:
        for ws in rules.page_words(pr, pid, layers):
            for w in ws:
                if not any(rules._inside({"box": w["box"]}, b) for b in areas_of.get(pid, [])):
                    continue
                # (a mark: the letter alone in its bracket, "א)", "(א", "א)" glued to the next word)
                for letter in re.findall(r"^[(\[]?([א-ת])[)\]]|[(\[]([א-ת])[)\]]?$", w["t"]):
                    letter = letter[0] or letter[1]
                    old = tm.setdefault(pid, {}).get(letter)
                    if old is None or w["box"][3] > old["box"][3]:
                        tm[pid][letter] = {"box": [int(v) for v in w["box"]], "word": w["t"]}
    akey = pr.anchor["key"]

    def places(w):
        return [v for v in (w.get("where") or {}).values() if isinstance(v, list) and len(v) == 5]

    lines_of = {}                                    # anchor line id -> [word index] in the vote's order
    for k, w in enumerate(words):
        lid = (w.get("where") or {}).get(akey + " line")
        if lid:
            lines_of.setdefault(lid, []).append(k)
    from .vote import key as vkey
    by_page = {}
    for lid in lines_of:
        parts = lid.split("_")
        by_page.setdefault("_".join(parts[:-4]), []).append((lid, [int(x) for x in parts[-4:]]))
    starts = {}
    for pid, lns in by_page.items():
        lns.sort(key=lambda t: (t[1][1], -t[1][2]))
        found = {}
        for ws in reversed(rules.page_words(pr, pid, layers)):         # (text layer first, then Tesseract)
            seq = []                                                   # (line id, place on the line, word)
            for lid, box in lns:
                toks = sorted((w for w in ws if rules._inside({"box": w["box"]}, box)), key=lambda w: -w["box"][2])
                if len(toks) < 0.5 * len(lines_of[lid]):
                    toks = []                        # (a line read as words run together: its places mean nothing)
                seq += [(lid, x, w["t"]) for x, w in enumerate(toks)]
            ts = [t for _, _, t in seq]
            marks = page_marks(ts, found)
            at = {g for g, _ in marks}
            for g, m in marks:
                if m in found:
                    continue
                lid, x, t = seq[g]
                ks = lines_of[lid]
                # (its place among the line's words: the words before it on the line that are not marks)
                n = sum(1 for h in range(g - x, g) if h not in at)
                rest = MARK.sub("", t).strip() if MARK.match(t) else ""
                nxt = rest or (ts[g + 1] if g + 1 < len(ts) and seq[g + 1][0] == lid else "")
                cands = list(range(max(0, n - 6), min(len(ks), n + 7)))
                if not cands:
                    continue

                def sim(c):
                    r = difflib.SequenceMatcher(None, vkey(words[ks[c]]["word"]), vkey(nxt)).ratio()
                    return (round(r, 1) if r >= 0.6 else 0, -abs(c - n))
                best = max(cands, key=sim)
                found[m] = ks[best]
        # (the vote's own words: a mark it kept as a word starts the note after it)
        ks = [k for lid, _ in lns for k in lines_of[lid]]
        for g, m in page_marks([words[k]["word"] for k in ks], found):
            if m not in found and g + 1 < len(ks):
                found[m] = ks[g + 1] if len(vkey(words[ks[g]]["word"])) <= 1 or not MARK.match(
                    words[ks[g]]["word"]) or not MARK.sub("", words[ks[g]]["word"]).strip() else ks[g]
        for m, k in found.items():
            starts.setdefault(k, m)
    notes, cur = [], None
    for k, w in enumerate(words):
        pages = places(w)
        page = pages[0][0] if pages else (cur or {}).get("page")
        m = starts.get(k)
        if not m and mark_of(w["word"]) and any(x in starts for x in (k - 1, k + 1, k + 2)):
            continue                                 # (a mark the vote kept, beside the note's start found)
        same = k + 1 < len(words) and {v[0] for v in pages} & {v[0] for v in places(words[k + 1])}
        if not m and (mark_of(w["word"]) or (k + 1 in starts and same and (LOOSE.match(w["word"]) or len(vkey(
                w["word"])) == 1) and _is(vkey(w["word"])[:1], starts[k + 1]))):
            if k + 1 in starts:                      # (the mark itself, kept by the vote: the note starts after it)
                continue
            m = mark_of(w["word"])
        if m or cur is None or (page and cur["page"] and page != cur["page"] and not any(
                v[0] in cur["pages"] for v in pages)):
            under = "commentary"
            for v in pages:
                for r in regs.get(v[0], []):
                    if rules._inside({"box": v[1:]}, r["box"]):
                        under = r["under"]
            cur = {"page": page, "pages": sorted({v[0] for v in pages}), "mark": m, "under": under, "words": [],
                   "doubts": 0}
            notes.append(cur)
            if mark_of(w["word"]):                   # (the mark itself: only what is glued after it is the note's)
                rest = MARK.sub("", w["word"]).strip()
                if rest:
                    cur["words"].append(rest)
                continue
        cur["words"].append(w["word"])
        cur["doubts"] += bool(w.get("doubt"))
        cur["cut"] = cur.get("cut", 0) + str(w.get("fill_check", "")).startswith("kept by ruling")
        for v in pages:
            if v[0] not in cur["pages"]:
                cur["pages"].append(v[0])
    out = []
    for n in notes:
        old = next(({"anchor": tm[p][n["mark"]]} for p in n["pages"] if n["mark"] in tm.get(p, {})), None)
        m83 = (pr.get("note_marks_1883") or {}).get(n["page"], {}).get(n["mark"])   # (the 1883's own letter, where it differs)
        out.append({"page": n["page"], "pages": n["pages"], "mark": m83 or n["mark"], "under": n["under"],
                    **({"mark_in_modern_vilna": n["mark"]} if m83 else {}),
                    "text": " ".join(n["words"]).strip(), "in_doubt": n["doubts"],
                    "anchor": old and old.get("anchor"), "read_by": "the full OCR vote (footnotes/)",
                    **({"wording_from": "the modern Vilna only: the 1883 scan is cut off at the foot here, but the 1883 "
                        "prints this note's mark in its text"} if n.get("cut") else {})})
    json.dump({"about": "The printer's footnotes under the commentary and the main text, read with the full OCR "
                        "vote (footnotes.py): page, mark, the text it stands under, text, words in doubt, and where "
                        "its mark stands in the text above (anchor).", "notes": out},
              open(os.path.join(pr.folder, "footnotes.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    log(f"footnotes read with the vote: {len(out)} notes, {sum(n['in_doubt'] for n in out)} words in doubt "
        f"(footnotes.json)")
    return out
