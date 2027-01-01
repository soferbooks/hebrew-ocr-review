"""Checks on a finished text (work/words.json, in reading order; a line's id ends in its box: <page>_<l>_<t>_<r>_<b>).
They need no other copy of the work, and say what a count of doubtful words cannot: what is missing, doubled or out of place.

``catchwords(words)``      the word at a page's foot that is said again overleaf, left in the text: [line ids]
``running_heads(words)``   a page's first row, short, with the same words on many pages: [line ids]
``note_letters(words)``    lettered comments (א] ב] ג] ... or (א) (ב) ...) that do not run on: a letter misread between two
                           right ones is given with what it must be; a jump tells of a lost comment: (mends, gaps)
``tall_rows(words)``       a row much taller than its neighbours: its box may hold two rows: [line ids]
``wide_rows(words)``       a row much wider than its words need: its box may run into the next column: [line ids]
``second_reading(words, again)``  every row read again by another reader ({line id: text}): words of ours it has not
                           (a slip, or two rows' words mixed) and words it has that we have not (lost): (ours, lost)
``filler(words, again)``   a rule, an ornament or empty paper read as letters over and over: [word indexes]

Nothing is changed here.  The places are for the program's other steps, or for a person, to settle.
"""
import collections
import difflib
import re
import statistics

VALUE = dict(zip("אבגדהוזחטיכלמנסעפצקרשת", [*range(1, 10), *range(10, 100, 10), 100, 200, 300, 400]))
VALUE.update({"ך": 20, "ם": 40, "ן": 50, "ף": 80, "ץ": 90})
MARK = re.compile(r"^(?:\(([א-ת]{1,3})\)|\[?([א-ת]{1,3})\])[:,.]*$")


def letters(s):
    return "".join(c for c in s or "" if "א" <= c <= "ת")


def page(line):
    return "_".join(line.split("_")[:-4])


def box(line):
    return [int(x) for x in line.split("_")[-4:]]


def rows(words):
    """{line id: [word indexes]}, in order; a place emptied earlier (word "") is not counted."""
    out = collections.OrderedDict()
    for i, w in enumerate(words):
        if (w.get("word") or "").strip():
            out.setdefault(w["line"], []).append(i)
    return out


def _pages(words):
    out = collections.OrderedDict()
    for line, ix in rows(words).items():
        out.setdefault(page(line), []).append((line, ix))
    return out


def catchwords(words, like=.6):
    got, pages = [], list(_pages(words).values())
    for a, b in zip(pages, pages[1:]):
        line, ix = a[-1]
        if len(a) < 2 or len(ix) > 2 or re.search(r"[:.\][]$", words[ix[-1]]["word"]):
            continue                                            # (a row ending in a stop is the text's own end)
        x = letters("".join(words[i]["word"] for i in ix))
        first = [letters(words[i]["word"]) for i in b[0][1][:3]]
        if len(x) > 1 and max((difflib.SequenceMatcher(None, x, y).ratio() for y in first + ["".join(first[:2])] if y), default=0) >= like:
            got.append(line)
    return got


def running_heads(words, pages=5, longest=6):
    seen = collections.defaultdict(list)
    for p in _pages(words).values():
        line, ix = p[0]
        if len(p) > 1 and len(ix) <= longest:
            key = " ".join(sorted(t for t in (letters(words[i]["word"]) for i in ix) if len(t) > 2))   # (not the page's number)
            if key:
                seen[key].append(line)
    return [line for v in seen.values() if len(v) >= pages for line in v]


def _number(s):
    m = MARK.match(s)
    t = (m[1] or m[2]) if m else ""
    return sum(VALUE[c] for c in t) if t and not (len(t) > 1 and t[-1] in "ךםןףץ") else None     # ((שם) is a word)


def _say(n):
    out = ""
    for v, c in ((400, "ת"), (300, "ש"), (200, "ר"), (100, "ק")):
        while n >= v:
            out, n = out + c, n - v
    if n in (15, 16):
        return out + {15: "טו", 16: "טז"}[n]
    return out + ("יכלמנסעפצ"[n // 10 - 1] if n >= 10 else "") + ("אבגדהוזחט"[n % 10 - 1] if n % 10 else "")


def note_letters(words):
    at = [(i, n) for i, n in ((i, _number(w["word"])) for i, w in enumerate(words)) if n]
    v, mends, gaps = [n for _, n in at], [], []
    for k in range(1, len(v) - 1):
        sure = (k < 2 or v[k - 2] == v[k - 1] - 1) or (k + 2 >= len(v) or v[k + 2] == v[k + 1] + 1)
        if v[k + 1] == v[k - 1] + 2 and v[k] != v[k - 1] + 1 and sure:
            v[k] = v[k - 1] + 1
            mends.append((at[k][0], _say(v[k])))
    for k in range(1, len(v)):
        if v[k] > 1 and v[k] != v[k - 1] + 1:
            gaps.append((at[k][0], _say(v[k - 1]), _say(v[k])))
    return mends, gaps


def _high(line):
    b = box(line)
    return b[3] - b[1]


def tall_rows(words, times=1.5):
    out = []
    for p in _pages(words).values():
        h = [_high(line) for line, _ in p]
        for k, (line, _) in enumerate(p):
            near = h[max(0, k - 4):k] + h[k + 1:k + 5]
            if len(near) >= 3 and h[k] > times * statistics.median(near):
                out.append(line)
    return out


def wide_rows(words, times=1.6):
    out = []
    for p in _pages(words).values():
        per = {}
        for line, ix in p:
            n = len(" ".join(words[i]["word"] for i in ix))
            if n >= 12:
                b = box(line)
                per[line] = (b[2] - b[0]) / n / max(1, b[3] - b[1])
        if len(per) >= 5:
            usual = statistics.median(per.values())
            out += [line for line, x in per.items() if x > times * usual]
    return out


def second_reading(words, again, least=2, like=.6):
    ours, lost = [], []
    for line, ix in rows(words).items():
        if line not in again:
            continue
        a = [letters(words[i]["word"]) for i in ix]
        b = [letters(t) for t in (again[line] or "").split()]
        for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, a, b, False).get_opcodes():
            x, y = "".join(a[i0:i1]), "".join(b[j0:j1])
            if op == "equal" or x and y and difflib.SequenceMatcher(None, x, y, False).ratio() >= like:
                continue                                        # (the same words, a letter read otherwise)
            if sum(len(t) > 1 for t in a[i0:i1]) >= least:
                ours.append((line, " ".join(words[i]["word"] for i in ix[i0:i1])))
            if sum(len(t) > 1 for t in b[j0:j1]) >= least:
                lost.append((line, " ".join((again[line] or "").split()[j0:j1])))
    return ours, lost


def filler(words, again):
    out = []
    for line, ix in rows(words).items():
        if line not in again:
            continue
        j = len(ix)
        while j and words[ix[j - 1]].get("doubt"):
            t = letters(words[ix[j - 1]]["word"])
            if not (re.search(r"([א-ת])\1\1", t) or 1 <= len(t) <= 3 and len(set(t)) <= 2):
                break
            j -= 1
        run = [letters(words[i]["word"]) for i in ix[j:]]
        over = any(re.search(r"([א-ת])\1\1", t) for t in run) or sum(len(t) > 1 and len(set(t)) == 1 for t in run) >= 2
        if over and len(letters(again[line])) < 2:              # (the other reader saw nothing there: no word misread)
            out += ix[j:]
    return out


def check(words, again=None):
    """Every check at once, as numbers and places."""
    mends, gaps = note_letters(words)
    out = {"catchwords": catchwords(words), "running heads": running_heads(words), "note letters to mend": mends,
           "note letters that jump": gaps, "tall rows": tall_rows(words), "wide rows": wide_rows(words)}
    if again:
        out["ours, not in the second reading"], out["in the second reading, not in ours"] = second_reading(words, again)
        out["filler read as letters"] = filler(words, again)
    return out
