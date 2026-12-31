"""Note letters that start again from א on every page - (א) (ב) (ג), as the Bach's on the Vilna's page - and the word each
one opens with (גמ', רש"י, תוס' ...).

A letter misread is put right by the letters around it on its page; a letter missing from the count is reported and, where
some reader saw it, asked about.  Used only in a work whose letters do count so on most of its pages (``counts_by_page``):
nothing has to be set, and a work numbered through the whole book is left to decide.number_order."""
from __future__ import annotations

import re
from collections import Counter

from . import vote as V
from .decide import _MIXED, _page, number

HOW = "settled by the order of the page's letters"
HOW_WORD = "settled by the words such a note opens with"
_CORE = re.compile(r"^[(\[{]?['’]?([א-ת]{1,2}|1)['’]?[)\]}('’]*[.:,]?$")
_WHOLE = re.compile(r"^([(\[])([א-ת]{1,2})([)\]])[.:,]?$")
_FORM = re.compile(r"^([(\[]?)[א-ת]{1,2}([)\]])[.:,]?$")
_BR = re.compile(r"[()\[\]{}]")
_GLUED = re.compile(r"^[(\[]([א-ת]{1,2}|1)[)\](]+['’]?([א-ת\[(].+)$")       # a note letter and the word after it as one: "(ב)ד"ה"


def letter(t: str):
    """The note letter(s) a reading shows, with a bracket at least on one side: "(ה)", "(ה", "ה)", "(1)" (a ו) -> ה, ה, ה, ו."""
    t = (t or "").strip()
    if not _BR.search(t):
        return None
    m = _CORE.match(t)
    return ("ו" if m.group(1) == "1" else m.group(1)) if m else None


def _of(v: int):
    ones, tens = " אבגדהוזחט", " יכלמנ"
    return {15: "טו", 16: "טז"}.get(v) or (tens[v // 10] + ones[v % 10]).replace(" ", "")


def _place(word: str, mark: str):
    """The word with its note letter put right: in place of a misread letter, or beside a real word that some reader ran
    together with it - before it, after it where it ends a note ("הס"ד:").  None: a bracketed word, a person decides."""
    word = (word or "").strip()
    if len(V.key(word)) == 1 and '"' in word.replace("״", '"'):          # (the half of an abbreviation: ד"ה)
        return None
    if not word or letter(word) or len(V.key(word)) <= 1:
        return mark
    m = _GLUED.match(word)
    if m:
        return f"{mark} {m.group(2)}"
    if _BR.search(word):
        return None
    if V.key(word)[:4] in ("הגהו", "הנהו") or V.key(word) in ("הבח", "הבת", "הבה"):       # (the block's heading, on the first note's line)
        return f"{word} {mark}"
    return f"{word} {mark}" if word.endswith(":") else f"{mark} {word}"


def _bracket(words_out) -> str:
    """How this book prints its note letters, as most readings of them have it: "(%s)", "[%s]", "%s]" or "%s)"."""
    n = Counter()
    for r in words_out:
        for x in (r.get("readings") or {}).values():
            m = _FORM.match((x[0] or "").strip())
            if m:
                n[m.group(1) + "%s" + m.group(2)] += 1
    n = Counter({k: c for k, c in n.items() if k in ("(%s)", "[%s]", "%s]", "%s)")})
    return n.most_common(1)[0][0] if n else "(%s)"


def _own(r) -> list:
    """What the readers of the page itself read there (not those of another printing, whose letters may stand elsewhere)."""
    w = r.get("where") or {}
    own = [k[:-5] for k, v in w.items() if k.endswith(" line") and v == r.get("line")]
    return [x[0] for src, x in (r.get("readings") or {}).items() if not own or src.split(" ", 1)[0] in own]


def _in_reference(words_out, i) -> bool:
    """The end of a bracket opened a few words before: "(דברים ח)" - a chapter, not a note letter."""
    if re.match(r"^['’]?[(\[]", words_out[i]["word"] or ""):
        return False
    for r in reversed(words_out[max(0, i - 4):i]):
        t = r["word"] or ""
        if _BR.search(t):
            return bool(re.search(r"[(\[][^)\]]*$", t))
    return False


def _cands(r):
    """{number: cost} of what a word may be as a note letter: as chosen 0, as some reader saw it 0.4, a look-alike letter 0.9."""
    c = {}
    for cost, forms in ((0.0, [r["word"]]), (0.4, [x[0] for x in (r.get("readings") or {}).values()] + list(r.get("options") or {}))):
        for f in forms:
            k = letter(f)
            if k and number(k):
                c.setdefault(number(k), cost)
    k = letter(r["word"])
    for j, ch in enumerate(k or ""):
        for o in _MIXED.get(ch, ()):
            v = number(k[:j] + o + k[j + 1:])
            if v:
                c.setdefault(v, 0.9)
        if len(k) == 2 and number(k[1 - j]):               # (a stroke of the bracket read as a letter: "לו)" for "(ו)")
            c.setdefault(number(k[1 - j]), 0.9)
    return c


def _pages(words_out):
    pages = {}
    for i, r in enumerate(words_out):
        if _page(r) is not None:
            pages.setdefault(_page(r), []).append(i)
    return pages


def _chain(items):
    """[(index, {number: cost})] -> the cheapest reading of them as one count from 1: [(index, number, cost)].
    A letter left out of the count costs 1, one that is no part of it 0.7."""
    best = {0: (0.0, None)}
    for i, c in items:
        new = {v: (cost + 0.7, way) for v, (cost, way) in best.items()}
        for v, price in c.items():
            for u, (cost, way) in best.items():
                if u < v <= u + 4:
                    t = cost + price + (v - u - 1)
                    if v not in new or t < new[v][0]:
                        new[v] = (t, (i, v, price, way))
        best = new
    out, way = [], min(best.values(), key=lambda t: t[0])[1]
    while way:
        out.append(way[:3])
        way = way[3]
    return out[::-1]


def out_of_order(words_out, ix, ch) -> bool:
    """The page's letters are all there but not one after the other (its boxes were read in a wrong order): the letters
    as read, put in order, leave fewer gaps than the count does.  Its letters are right: it is the order that is not."""
    ks = [number(m.group(2)) for i in ix if (m := _WHOLE.match(words_out[i]["word"] or "")) and number(m.group(2))]
    if len(ks) < 3 or all(b > a for a, b in zip(ks, ks[1:])):
        return False
    read = set(ks)
    lost = sum(1 for i, c in ((i, _WHOLE.match(words_out[i]["word"] or "")) for i in ix) if c and number(c.group(2)) and i not in {x[0] for x in ch})
    changed = sum(1 for i, v, _ in ch if (m := _WHOLE.match(words_out[i]["word"] or "")) and number(m.group(2)) not in (None, v))
    have = {v for _, v, _ in ch}
    gaps = lambda x: max(x, default=0) - len(x)
    return (len(ks) - len(read)) + gaps(read) < lost + changed + gaps(have)


def counts_by_page(words_out, least=5) -> bool:
    """Do the bracketed letters count from א on each page?  At least ``least`` pages with two or more, and most of them so."""
    good = n = 0
    for ix in _pages(words_out).values():
        ks = [number(m.group(2)) for i in ix if (m := _WHOLE.match(words_out[i]["word"] or "")) and number(m.group(2))]
        if len(ks) >= 2:
            n += 1
            good += ks[0] == 1 and sum(b == a + 1 for a, b in zip(ks, ks[1:])) >= 0.6 * (len(ks) - 1) or sorted(ks) == list(range(1, len(ks) + 1))
    return n >= least and good >= 0.5 * n


def _openers(words_out, common=12) -> set:
    n = Counter(V.key(words_out[i + 1]["word"]) for i, r in enumerate(words_out[:-1]) if _WHOLE.match(r["word"] or ""))
    return {k for k, c in n.items() if c >= common}


def settle(words_out, log=print, force=None) -> dict:
    """The letters of every page read as one count.  -> {"changed": [...], "asked": [...], "missing": [(page, letter)],
    "order": [pages left alone, whose boxes seem read in a wrong order]}"""
    done = {"changed": [], "asked": [], "missing": [], "order": []}
    if not (counts_by_page(words_out) if force is None else force):
        return done
    opens, form = _openers(words_out), _bracket(words_out)
    for page, ix in _pages(words_out).items():
        items = [(i, c) for i in ix if words_out[i].get("how") != "settled by hand" and not _in_reference(words_out, i) and (c := _cands(words_out[i]))]
        ch = _chain(items)
        have = {v for _, v, _ in ch}
        if out_of_order(words_out, ix, ch):
            done["order"].append(page)
            continue
        for i, v, price in ch:
            r = words_out[i]
            m = _WHOLE.match(r["word"] or "")
            if m and number(m.group(2)) == v:
                continue
            want = _place(r["word"], form % _of(v))
            unclear, want = want is None, want or r["word"]
            sides = (v == 1 or v - 1 in have) + (v + 1 in have)
            last = v == max(have)
            k, mine = letter(r["word"]), [letter(t) for t in _own(r)]
            alike = k and len(k) == len(_of(v)) and all(a == b or b in "החת" and a in "החת" for a, b in zip(k, _of(v)))
            if not k and len(V.key(r["word"])) > 1 and _of(v) not in mine:
                done["missing"].append((page, _of(v)))         # only another printing shows it there: not put in
                continue
            if k and not alike and mine.count(k) >= 2:         # (the page's readers agree on another letter: a person looks)
                r["options"] = {r["word"]: 0.5, want: 0.5}
                r.update(doubt=True, how="in doubt")
                done["asked"].append((page, r["word"], want, i))
                continue
            # (put in before a word no note opens with - a line cut with a piece of the row above it: a person looks)
            if not unclear and want.endswith(" " + r["word"]) and V.key(r["word"]) not in opens:
                unclear = True
            sure = not unclear and (sides == 2 or (last and (v == 1 or v - 1 in have) and price <= 0.4))
            old = r["word"]
            r["options"] = {want if want != old else form % _of(v): 0.5, old: 0.5} if unclear else {want: 0.9, **({old: 0.1} if old and old != want else {})}
            if sure:
                r.update(word=want, conf=0.95, doubt=False, how=HOW)
                done["changed"].append((page, old, want, i))
            else:
                r.update(word=want if price <= 0.4 and not unclear else old, doubt=True, how="in doubt")
                done["asked"].append((page, old, want, i))
        done["missing"] += [(page, _of(v)) for v in range(1, max(have, default=0)) if v not in have]
    log(f"  the letters of each page ({len(_pages(words_out))} pages): put right by their order {len(done['changed'])}, "
        f"asked about {len(done['asked'])}, not found {len(done['missing'])}, "
        f"pages whose boxes seem read in a wrong order {len(done['order'])}")
    return done


def opening_words(words_out, log=print, common=12, times=25) -> list:
    """The word after a note letter is one of a few (גמ', רש"י, שם ...).  One hardly ever found there, a look-alike letter
    away from one found ``times`` times as often, is that one: "(א) גט'" is גמ'.  -> [(index, old, new)]"""
    nxt = [i + 1 for i, r in enumerate(words_out[:-1]) if _WHOLE.match(r["word"] or "") and _page(words_out[i + 1]) == _page(r)]
    seen = Counter(V.key(words_out[i]["word"]) for i in nxt)
    forms = {}
    for i in nxt:
        forms.setdefault(V.key(words_out[i]["word"]), Counter())[words_out[i]["word"]] += 1
    out = []
    for i in nxt:
        r = words_out[i]
        k = V.key(r["word"])
        if not k or len(k) < 2 or r.get("how") == "settled by hand":
            continue
        near = [w for w, n in seen.items() if n >= max(common, times * seen[k]) and len(w) == len(k) and w != k
                and sum(a != b for a, b in zip(w, k)) == 1 and all(a == b or b in _MIXED.get(a, ()) or V.is_lookalike(w, k, V.LOOK_ALIKE) for a, b in zip(w, k))]
        read = {V.key(x[0]) for x in (r.get("readings") or {}).values() if x[0]}
        near = [w for w in near if w in read] or near
        if len(near) == 1:
            new = forms[near[0]].most_common(1)[0][0]
            out.append((i, r["word"], new))
            r["options"] = {new: 0.9, r["word"]: 0.1}
            r.update(word=new, conf=0.95, doubt=False, how=HOW_WORD)
    if out:
        log(f"  words after a page's letter put right (one of the few such a note opens with): {len(out)}")
    return out
