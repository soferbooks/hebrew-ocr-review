"""Three extra checks on the words the vote left in doubt, and the choices offered for a note's letter.

1. The library's phrases: a reading the library prints beside the neighbouring words, where no other reading ever is.
2. Note letters run in order ([ק] then [ר]): the letter before and after on the page settles one.
3. Learned fixes: what people corrected, per reader, added to what the vote learned about each reader.
4. The only real word among the readings; one letter read as two (plain_words, one_letter_as_two).
The choices offered for a word in doubt also mix the readings piece by piece (ר and [ד] also give [ר] and ד)."""
from __future__ import annotations

import difflib
import glob
import json
import os
import re
from collections import Counter

from . import vote as V

LETTERS_IN_ORDER = "אבגדהוזחטיכלמנסעפצקרשת"
NOTE = re.compile(r"^\[?([א-ת]{1,2})\]?[:.]?$")
SURE_NOTE = re.compile(r"^\[([א-ת])\][:.]?$")


# ---- choices mixed piece by piece

MARKS = "[](){}\"'.,:;-?!"
PAIRS = {("[", "]"), ("(", ")")}


def _align(a: str, b: str):
    """Two readings, character by character: [(x, y)], "" where one has nothing.  A mark never stands for a letter."""
    def sub(x, y):
        return 0 if x == y else 1 if (x in MARKS) == (y in MARKS) else 3
    d = [[i + j if not i or not j else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i, x in enumerate(a, 1):
        for j, y in enumerate(b, 1):
            d[i][j] = min(d[i - 1][j - 1] + sub(x, y), d[i - 1][j] + 1, d[i][j - 1] + 1)
    out, i, j = [], len(a), len(b)
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + sub(a[i - 1], b[j - 1]):
            out.append((a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((a[i - 1], ""))
            i -= 1
        else:
            out.append(("", b[j - 1]))
            j -= 1
    return out[::-1]


def mixes(a: str, b: str) -> list:
    """The other words that can be made of two readings: a's pieces with one or more taken from b.  A piece is a
    run of differing letters or one differing mark; a pair of brackets is one piece."""
    cols = _align(a, b)
    pieces = []                                    # [[column numbers]]
    last_letter = None
    for n, (x, y) in enumerate(cols):
        if x == y:
            last_letter = None
        elif x in MARKS and y in MARKS:            # ("" counts as a mark: a missing one)
            if (x + y).strip() and all(c in MARKS for c in x + y):
                pieces.append([n])
                last_letter = None
            continue
        elif last_letter is not None:
            last_letter.append(n)
        else:
            last_letter = [n]
            pieces.append(last_letter)
    for i, one in enumerate(pieces):               # (tie an opening bracket to its closing one)
        for other in pieces[i + 1:]:
            if not one or not other:
                continue
            x, y = cols[one[0]], cols[other[0]]
            if (x[0], y[0]) in PAIRS | {("", "")} and (x[1], y[1]) in PAIRS | {("", "")} \
                    and (x[0] or x[1], y[0] or y[1]) in PAIRS:
                one.extend(other)
                other.clear()
    pieces = [p for p in pieces if p]
    if not 2 <= len(pieces) <= 3:
        return []
    out = []
    for mask in range(1, 2 ** len(pieces) - 1):
        take = {n for i, p in enumerate(pieces) if mask >> i & 1 for n in p}
        w = "".join(cols[n][1] if n in take else cols[n][0] for n in range(len(cols)))
        if V.key(w) and w not in (a, b) and w not in out:
            out.append(w)
    return out


def _alike(a: str, b: str) -> bool:
    x, y = V.key(a), V.key(b)
    return max(len(x), len(y)) <= 2 or difflib.SequenceMatcher(None, x, y).ratio() >= 0.5


def _bracketed(w: str):
    """A word with one kind of bracket on one side and another on the other ("(דומה]"): the matched pair."""
    if len(w) > 2 and w[0] in "([" and w[-1] in ")]" and (w[0], w[-1]) not in PAIRS:
        return ["[" + w[1:-1] + "]", "(" + w[1:-1] + ")"]
    return []


def mixed_choices(r, most=4) -> int:
    """A word in doubt is offered up to ``most`` words: the readings' own, and those made of their pieces, the best
    first (by how many of the choices' chances stand behind each character)."""
    opts = dict(r.get("options") or {})
    said = [f for f in opts if f and V.key(f)]
    read = [v[0] for v in (r.get("readings") or {}).values() if v and v[0] and V.key(v[0])]
    pool = list(dict.fromkeys(said + read))
    if not r.get("doubt") or len(pool) < 2:
        return 0
    chance = {f: opts.get(f, 0) or max((p for g, p in opts.items() if V.key(g) == V.key(f)), default=0.05)
              for f in pool}
    made = {}
    for a in pool:
        for f in _bracketed(a):
            made.setdefault(f, chance[a] * 0.95)
        for b in pool:
            if a != b and _alike(a, b):
                for w in mixes(a, b):
                    made[w] = max(made.get(w, 0), min(chance[a], chance[b]) * 0.9)
    made = {w: p for w, p in made.items() if w not in opts}
    if not made:
        return 0
    first = r.get("word")
    words = {w: p for w, p in list(opts.items()) + list(made.items()) if w}
    ranked = sorted(words, key=lambda w: (w != first, -words[w]))[:most]
    if not set(ranked) & set(made):              # (no room: the last of the readings' own gives way to one mix)
        ranked = ranked[:most - 1] + [max(made, key=made.get)]
    new = {w: round(words[w], 3) for w in sorted(ranked, key=lambda w: -words[w])}
    if "" in opts:
        new[""] = opts[""]
    r["options"] = new
    return 1


# ---- note letters

def _forms(r):
    return list(r.get("options") or {}) + [v[0] for v in (r.get("readings") or {}).values() if v and v[0]] + \
        [r.get("word") or ""]


def is_note_place(r) -> bool:
    """A short letter (or two) that some reader saw with a bracket."""
    forms = [f for f in _forms(r) if f]
    opts = [f for f in (r.get("options") or {}) if f] or forms
    return any(NOTE.match(f) and ("[" in f or "]" in f) for f in forms) and all(NOTE.match(f) for f in opts)


def _step(letter, by):
    if len(letter) != 1 or letter not in LETTERS_IN_ORDER:
        return None
    return LETTERS_IN_ORDER[(LETTERS_IN_ORDER.index(letter) + by) % len(LETTERS_IN_ORDER)]


def _page(r):
    for v in (r.get("where") or {}).values():
        if isinstance(v, (list, tuple)) and v:
            return v[0]
    return None


def _settle(r, word, how):
    r.update(word=word, conf=0.95, doubt=False, how=how)


def note_order(words_out, log=print) -> int:
    """A doubtful note letter that is the next one after the letter before it (and agrees with the one after)."""
    sure = [(i, SURE_NOTE.match(r["word"]).group(1)) for i, r in enumerate(words_out)
            if not r.get("doubt") and SURE_NOTE.match(r["word"] or "")]
    n = 0
    for i, r in enumerate(words_out):
        if not r.get("doubt") or not is_note_place(r):
            continue
        before = next((x for j, x in reversed(sure) if j < i and _page(words_out[j]) == _page(r)), None)
        after = next((x for j, x in sure if j > i and _page(words_out[j]) == _page(r)), None)
        a, b = before and _step(before, 1), after and _step(after, -1)
        cands = {V.key(f) for f in r["options"] if f}
        fits = [x for x in {a, b} if x and x in cands]
        if len(fits) != 1 or (a and b and a != b and fits[0] != a):
            continue
        _settle(r, f"[{fits[0]}]", "settled by the order of the note letters")
        sure.append((i, fits[0]))
        sure.sort()
        n += 1
    return n


# ---- numbers in brackets that count up through the book: (מט) (נ) (גא) (נב) - the third is נא

NUMBER_ORDER = 1
_VALUE = dict(zip("אבגדהוזחטיכלמנסעפצקרשת", [*range(1, 10), *range(10, 100, 10), *range(100, 500, 100)]))
_MIXED = {}
for _p in ("נג", "סם", "סט", "טם", "כב", "דר", "הח", "חת", "זו", "עט", "פכ", "ינ", "לצ"):
    for _a, _b in (_p, _p[::-1]):
        _MIXED.setdefault(_a, set()).add(_b)
_BRACKETED = re.compile(r"^([(\[])([א-ת]{1,3})([)\]])([.:,]?)$")


def number(k: str):
    """The value of a number written in letters as numbers are printed (קכג, טו), or None (גא, שם)."""
    if k in ("טו", "טז"):
        return 15 if k == "טו" else 16
    if k[-2:] in ("טו", "טז") and len(k) == 3 and _VALUE.get(k[0], 0) >= 100:
        return _VALUE[k[0]] + (15 if k[-1] == "ו" else 16)
    vs = [_VALUE.get(c) for c in k]
    if None in vs or k[-2:] in ("יה", "יו"):
        return None
    size = [len(str(v)) for v in vs]
    return sum(vs) if all(a > b for a, b in zip(size, size[1:])) else None


def number_order(words_out, log=print, least: int = 8) -> int:
    """A bracketed number misread in a look-alike letter, where the numbers before and after it count up: put right.
    The cheapest way to read all the brackets as one count (a letter changed: 1; a number skipped: 0.6 each, three at
    most; a bracket that is no part of the count: 1; a new count from א: 1.5).  Only where a run of ``least`` holds."""
    if not NUMBER_ORDER:
        return 0
    marks = []
    for i, r in enumerate(words_out):
        m = _BRACKETED.match(r.get("word") or "")
        if m and r.get("how") != "settled by hand":
            k = m.group(2)
            c = {number(k): (0.0, k)} if number(k) else {}
            for j, ch in enumerate(k):
                for o in _MIXED.get(ch, ()):
                    x = k[:j] + o + k[j + 1:]
                    if number(x) and number(x) not in c:
                        c[number(x)] = (1.0, x)
            marks.append((i, m, c))
    best = {0: (0.0, None)}                       # {the last number counted: (cost, the way here)}
    for n, (_, _, c) in enumerate(marks):
        new = {v: (cost + 1.0, way) for v, (cost, way) in best.items()}
        low = min(cost for cost, _ in best.values())
        low_way = next(way for cost, way in best.values() if cost == low)
        for v, (price, k) in c.items():
            ways = [(best[v - s][0] + 0.6 * (s - 1), best[v - s][1]) for s in (1, 2, 3, 4) if v - s in best and v > s]
            ways.append((low + (1.5 if v == 1 else 2.5), low_way))
            cost, way = min(ways, key=lambda t: t[0])
            if v not in new or cost + price < new[v][0]:
                new[v] = (cost + price, (n, v, k, way))
        low = min(cost for cost, _ in new.values())
        best = {v: x for v, x in new.items() if x[0] <= low + 6}
    chain, way = [], min(best.values(), key=lambda t: t[0])[1]
    while way:
        chain.append(way[:3])
        way = way[3]
    chain.reverse()
    done, a = 0, 0
    while a < len(chain):                          # (each run of the count by itself)
        b = a
        while b + 1 < len(chain) and 0 < chain[b + 1][1] - chain[b][1] <= 4:
            b += 1
        if b - a + 1 >= least and sum(marks[n][2][v][0] == 0 for n, v, _ in chain[a:b + 1]) >= 0.6 * (b - a + 1):
            for x in range(a, b + 1):
                n, v, k = chain[x]
                i, m, _ = marks[n]
                beside = (x > a and chain[x - 1][1] == v - 1) + (x < b and chain[x + 1][1] == v + 1)
                if k != m.group(2) and beside:
                    r = words_out[i]
                    r["options"] = {f"{m[1]}{k}{m[3]}": 0.9, r["word"]: 0.1}
                    r.update(word=f"{m[1]}{k}{m[3]}{m[4]}", conf=0.95 if beside == 2 else 0.8, doubt=beside < 2,
                             how="settled by the order of the numbers" if beside == 2 else "in doubt")
                    done += 1
        a = b + 1
    if done:
        log(f"  numbers in brackets put right by the numbers around them: {done}")
    return done


# ---- the library's phrases

NOT_WORDS = re.compile(r"[^א-ת\s]+")


def _words(text):
    """The words as vote.key would give them, a whole paragraph at a time (the library is large)."""
    return NOT_WORDS.sub("", text.replace("־", " ")).split()


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, list):
        for y in x:
            yield from _strings(y)
    elif isinstance(x, dict):
        for y in x.values():
            yield from _strings(y)


TAGS = re.compile(r"<[^>]*>")


def count_phrases(folders, wanted: set, log=print) -> Counter:
    """How often each wanted phrase (a tuple of 2 or 3 words) is in the library's Hebrew texts, in one pass."""
    got: Counter = Counter()
    starts = {p[0] for p in wanted}
    files = [f for d in folders for f in glob.glob(os.path.join(d, "**", "Hebrew", "merged.json"), recursive=True)]
    for n, f in enumerate(files, 1):
        with open(f, encoding="utf8") as fh:
            text = json.load(fh).get("text")
        for s in _strings(text):
            ws = _words(TAGS.sub(" ", s) if "<" in s else s)
            for i, w in enumerate(ws):
                if w in starts:
                    for size in (2, 3):
                        p = tuple(ws[i:i + size])
                        if p in wanted:
                            got[p] += 1
        if n % 1000 == 0:
            log(f"  library phrases: {n} of {len(files)} texts")
    return got


def phrase_asks(words_out):
    """For each word in doubt with two or more readings of two letters or more: {index: {reading key: [phrases]}}."""
    keys = [V.key(r.get("word") or "") for r in words_out]
    asks = {}
    for i, r in enumerate(words_out):
        if not r.get("doubt"):
            continue
        cands = {V.key(f): f for f in reversed(list(r.get("options") or {})) if len(V.key(f)) >= 2}
        if len(cands) < 2:
            continue
        p = keys[i - 1] if i else ""
        q = keys[i + 1] if i + 1 < len(keys) else ""
        asks[i] = {c: [(p, c) if p else None, (c, q) if q else None, (p, c, q) if p and q else None] for c in cands}
    return asks


def phrase_winner(by_cand: dict, counts: Counter, least=5):
    """The reading found ``least`` times or more beside its neighbours, where no other reading is found even once."""
    totals = {c: [counts[p] if p else 0 for p in ps] for c, ps in by_cand.items()}
    found = [c for c, t in totals.items() if any(t)]
    if len(found) != 1 or max(totals[found[0]]) < least:
        return None
    return found[0]


def phrase_check(pr, words_out, log=print) -> int:
    folders = [pr.path(d) for d in pr.get("phrase_library") or []]
    asks = phrase_asks(words_out)
    if not folders or not asks:
        return 0
    wanted = {p for by in asks.values() for ps in by.values() for p in ps if p}
    # (the pass over the library takes a few minutes: its counts are kept and only new phrases are looked for)
    cf = pr.path(pr.get("phrase_cache")) or os.path.join(pr.work, "phrase_cache.json")
    cache = json.load(open(cf, encoding="utf8")) if os.path.exists(cf) else {}
    new = {p for p in wanted if " ".join(p) not in cache}
    if new:
        got = count_phrases(folders, new, log)
        cache.update({" ".join(p): got[p] for p in new})
        json.dump(cache, open(cf, "w", encoding="utf8"), ensure_ascii=False)
    counts = Counter({p: cache[" ".join(p)] for p in wanted})
    n = 0
    for i, by in asks.items():
        r = words_out[i]
        win = phrase_winner(by, counts)
        if win is None or not r.get("doubt"):
            continue
        # (a whole other word than the readers chose is left to a person: only a misreading of it is taken)
        if difflib.SequenceMatcher(None, V.key(r.get("vote_choice") or ""), win).ratio() < 0.5:
            continue
        form = next(f for f in r["options"] if V.key(f) == win)
        _settle(r, form, "settled by the library's phrase")
        n += 1
    return n


# ---- a plain word against non-words, and two look-alike letters where the print has one

RASHI = re.compile('^[ובכלמשדפ]{0,2}רש"י$')
ALEF_BET = "אבגדהוזחטיכלמנסעפצקרשתךםןףץ"
LETTERS_EDGE = re.compile(r"^[^א-ת]+|[^א-ת]+$")


def one_off(a: str, b: str) -> bool:
    """One letter changed, or one letter more or less."""
    if a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, l = sorted((a, b), key=len)
    return len(l) - len(s) == 1 and any(l[:i] + l[i + 1:] == s for i in range(len(l)))


def both_letters(w: str, others) -> bool:
    """The word has, side by side, two different letters of which the other readings have one each (רש"י read as
    דרש"י beside דש"י): one printed letter taken as two."""
    k, o = V.key(w), {V.key(x) for x in others}
    return any(k[i] != k[i + 1] and k[:i] + k[i + 1:] in o and k[:i + 1] + k[i + 2:] in o for i in range(len(k) - 1))


def _near(k: str) -> set:
    """Every string one letter changed or one letter less."""
    return {k[:i] + c + k[i + 1:] for i in range(len(k)) for c in ALEF_BET} | {k[:i] + k[i + 1:] for i in range(len(k))}


def plain_words(words_out, words, log=print, least: int = 50) -> int:
    """A word in doubt settled without a person: the vote's own choice is a word the library has ``least`` times or
    more, each of the other readings, one letter off, is never found in it, and no other word one letter from those
    is even a third as common (measured on known texts: 18 of 19 right; without the last two conditions only 6 of 10,
    the true word often being one no reader has).  Or one reading is Rashi's name (with or without a prefix) and the
    others are one letter off."""
    if words is None:
        return 0
    seen = Counter()
    for w, c in words.counts.items():
        seen[V.key(w)] += c
    n = 0
    for r in words_out:
        if not r.get("doubt") or "" in (r.get("options") or {}):
            continue
        opts = r.get("options") or {}
        said = list(opts) + [v[0] for v in (r.get("readings") or {}).values() if v and v[0]]
        forms = {}
        for f in sorted(dict.fromkeys(f for f in said if V.key(f)), key=lambda f: -opts.get(f, 0)):
            forms.setdefault(V.key(f), f)
        if len(forms) < 2:
            continue
        name = [k for k, f in forms.items() if RASHI.match(LETTERS_EDGE.sub("", f))]
        if len(name) > 1:                      # (with a prefix or without: a person's to say)
            continue
        win = name[0] if name else None
        if win is None:
            win = max(forms, key=lambda k: seen[k])
            if len(win) < 3 or seen[win] < least or any(seen[k] for k in forms if k != win) \
                    or V.key(r.get("vote_choice") or "") != win \
                    or any(seen[x] * 3 >= seen[win] for k in forms if k != win for x in _near(k) if x not in forms) \
                    or any(seen[x] >= seen[win] * 100 for x in _near(win)):       # (חלכה, itself a misread הלכה)
                continue
        if all(one_off(win, k) for k in forms if k != win):
            _settle(r, forms[win], "settled as the only real word")
            n += 1
    if n:
        log(f"  settled as the only real word among the readings: {n} words")
    return n


def one_letter_as_two(words_out, log=print) -> int:
    """In a word still in doubt, a choice with both of two letters the others have one each of goes last (one made
    only by mixing the readings goes out).  The word printed meanwhile stays the vote's: measured, it is the better."""
    n = 0
    for r in words_out:
        opts = r.get("options") or {}
        if not r.get("doubt") or len(opts) < 3:
            continue
        read = {V.key(v[0]) for v in (r.get("readings") or {}).values() if v and v[0]}
        bad = [f for f in opts if f != r["word"] and both_letters(f, [x for x in opts if x])]
        if not bad or len(bad) == len([f for f in opts if f]):
            continue
        keep = {f: p for f, p in opts.items() if f not in bad}
        low = min(keep.values())
        keep.update({f: round(min(opts[f], low * 0.9), 3) for f in bad if V.key(f) in read})
        r["options"] = keep
        n += 1
    if n:
        log(f"  one letter read as two: put last among the choices of {n} words")
    return n


# ---- learned fixes

WEIGHT = 3      # a person's correction counts as this many places the readers agreed on


def reader(src: str) -> str:
    """"vilna tess:DictaRashi" -> "tess:DictaRashi": a reader is the same in every book."""
    return src.split(" ", 1)[-1]


def collect_fixes(answer_files, words_files: dict) -> dict:
    """answers files + each project's work/words.json -> what each reader got right and mixed up where a person said
    the word.  words_files: {project key: [words.json, ...]}."""
    table: dict = {}
    seen = set()
    for f in answer_files:
        doc = json.load(open(f, encoding="utf8"))
        rows = []
        for wf in words_files.get(doc.get("project"), []):
            rows += json.load(open(wf, encoding="utf8"))["words"]
        at = {(w["line"], w["vote_choice"]): w for w in rows}
        for a in doc.get("answers", []):
            truth = V.key(a.get("answer") or "")
            w = at.get((a.get("line"), a.get("vote_choice")))
            ident = (a.get("line"), a.get("k"), a.get("vote_choice"))
            if not w or not truth or " " in a["answer"].strip() or re.search("[A-Za-z]", a["answer"]) or ident in seen:
                continue
            seen.add(ident)
            for src, v in (w.get("readings") or {}).items():
                t = V.key(v[0] or "")
                m = table.setdefault(reader(src), {"right": 0, "n": 0, "mixes_up": {}})
                m["n"] += 1
                m["right"] += t == truth
                if t and t != truth and len(t) == len(truth):
                    for x, y in zip(t, truth):
                        if x != y:          # (the page's letter, then what the reader saw, as vote.learn_engines)
                            m["mixes_up"][y + x] = m["mixes_up"].get(y + x, 0) + 1
    return table


def add_fixes(model: dict, table: dict, weight=WEIGHT):
    for src, m in model.items():
        t = table.get(reader(src))
        if not t:
            continue
        m["n"] += weight * t["n"]
        m["right"] += weight * t["right"]
        for yx, c in t["mixes_up"].items():
            m["sub"][yx] += weight * c


if __name__ == "__main__":
    # python -m hebrew_ocr_review.decide <answers folder> <out.json> <project.json> ...
    import sys
    from .project import load
    files, words = glob.glob(os.path.join(sys.argv[1], "*_review_decisions.json")), {}
    for pj in sys.argv[3:]:
        pr = load(pj)
        words.setdefault(pr["key"], []).append(os.path.join(pr.work, "words.json"))
        own = os.path.join(pr.folder, "review_decisions.json")
        if os.path.exists(own):
            files.append(own)
    table = collect_fixes(files, words)
    json.dump({"about": "What each reader got right and mixed up where a person said the word (page letter, then the "
                        "letter read).", "readers": table}, open(sys.argv[2], "w", encoding="utf8"),
              ensure_ascii=False, indent=1)
    print({k: (v["right"], v["n"]) for k, v in table.items()})


# ---------------------------------------------------------------- the print's good readers all say the same
def readers_agree(words_out, readers, weak=(), log=print) -> int:
    """A word in doubt settled without a person ("settle_when_agree": the readers known to read this print well): all
    of them read the letters chosen on one printing, or all but one of them and a reader of another printing too
    (``weak``: readers that do not count there).  On a print where one reader is poor, most doubts were only that
    reader against the others (measured by eye on the small Rashi letters of an old Shas: 110 of 110 right, where
    two readers alone were right 5 times in 6)."""
    n = 0
    for r in words_out:
        k = V.key(r.get("word") or "")
        if not r.get("doubt") or not k:
            continue
        said = {}
        for name, v in (r.get("readings") or {}).items():
            printing, _, reader = name.partition(" ")
            said.setdefault(printing, {})[reader] = V.key(v[0] or "") if v else ""
        for printing, got in said.items():
            same = sum(got.get(e) == k for e in readers)
            other = any(x == k for q, g in said.items() if q != printing for e, x in g.items() if e not in weak)
            if len(readers) >= 3 and (same == len(readers) or (same == len(readers) - 1 and other)):
                _settle(r, r["word"], "settled: the good readers agree")
                n += 1
                break
    if n:
        log(f"  settled where the print's good readers agree: {n} words")
    return n
