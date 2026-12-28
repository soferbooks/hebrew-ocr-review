"""Choosing a text from several OCR readings, with no answer key.

- ``tokens``: a reading cut into words (stray symbols dropped, punctuation kept with the word before it).
- ``rover``: one line read by several engines -> one reading, word by word (ROVER).  The readings are aligned to the
  one nearest all the others; at each word the reading most engines gave wins, and a real word (``WordList``) gets
  a bonus of 0.6 of a vote.
- ``learn_engines`` / ``vote_learned``: each source's honesty (how often it is right at each level of its own
  sureness) and its letter mix-ups, learned from the places most sources agree on, then used to weigh its vote.
- ``combine``: the vote together with how well each reading fits its sentence (a language model's score).
- ``key``: words are compared by their letters only (no nikud, no punctuation, no quote marks).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from rapidfuzz.distance import Levenshtein

NIKUD = re.compile("[֑-ׇ]")
LETTERS = re.compile("[א-ת]")
QUOTES = str.maketrans({"״": '"', "“": '"', "”": '"', "„": '"', "׳": "'", "‘": "'", "’": "'", "`": "'", "´": "'"})
# a cross-reference mark of the page (to a gloss or a source note): "א)" - not a word of the text
# what no reading of a Hebrew text holds: direction marks, the engines' stray bars and symbols
NOISE = re.compile("[^א-ת\"'.,:;()\\[\\]\\-?!\\s]")
MARK = re.compile(r"^\(?[א-ת]{1,2}\)$|^\*$")
# a project whose marks are its structure (glosses lettered (א), (ב) ...: "keep_marks" in the project) keeps them,
# written "(א)"; merge.run sets this from the project
KEEP_MARKS = False
KEPT_MARK = re.compile(r"^\(?([א-ת]{1,2})\)$|^\(([א-ת]{1,2})\)?$")


def key(w: str) -> str:
    """A word's letters only: how two readings of a word are compared."""
    return "".join(LETTERS.findall(NIKUD.sub("", w)))


# (a reference's opening word: the number after it is a chapter's or a page's)
BOOKS = set("""בראשית שמות ויקרא במדבר דברים יהושע שופטים שמואל מלכים ישעיה ישעי ירמיה ירמי יחזקאל הושע יואל עמוס
עובדיה יונה מיכה נחום חבקוק צפניה חגי זכריה מלאכי תהלים תהלי משלי איוב קהלת אסתר דניאל עזרא נחמיה דף""".split())


def _open_bracket(t) -> bool:
    """A word opening a bracket it does not close ("(ישעיה"), or a book's name or "דף" whose bracket a reader lost
    or read as a letter ("וישעיה"): the number after it is the verse's or the page's, not a cross-reference mark."""
    if not t or any(c in t for c in ")]"):
        return False
    if t[0] in "([":
        return True
    w = re.sub(r"[^א-ת]", "", t)
    return w in BOOKS or (w[:1] == "ו" and w[1:] in BOOKS)


def tokens(text: str, prev: str | None = None) -> list[str]:
    """A reading cut into words: quote marks made plain (" and '), nikud dropped, a lone punctuation mark joined to
    the word before it, a cross-reference mark ("א)") left out - not where it closes a bracket the word before it
    opened ("(ישעיה יח)": the chapter).  prev: the word before the text (tokens_with)."""
    out: list[str] = []
    for t in NOISE.sub("", NIKUD.sub("", (text or "").translate(QUOTES))).split():
        before = out[-1] if out else prev
        if MARK.match(t) and not t.startswith("(") and _open_bracket(before):
            out.append(t)
            continue
        if KEEP_MARKS:
            m = KEPT_MARK.match(t)
            if m:
                out.append("(" + (m.group(1) or m.group(2)) + ")")
                continue
        if MARK.match(t):
            continue
        if not key(t):
            p = "".join(c for c in t if c in ":.")
            if p and out:
                out[-1] = out[-1].rstrip(":.,") + p[-1]
            continue
        out.append(unmirror(t))
    return out


_OPEN = {")": "(", "]": "["}
_CLOSE = {"(": ")", "[": "]"}


def unmirror(t: str) -> str:
    """A bracket an engine turned the wrong way (read left to right): ")שבת" -> "(שבת", "שבת(" -> "שבת)"."""
    if len(t) > 1 and t[0] in _OPEN and key(t[1:]):
        t = _OPEN[t[0]] + t[1:]
    if len(t) > 1 and t[-1] in _CLOSE and key(t[:-1]):
        t = t[:-1] + _CLOSE[t[-1]]
    return t


@dataclass
class WordList:
    """Words of the library and how often each is found; a word is "real" when found ``threshold`` times or more."""
    counts: dict = field(default_factory=dict)
    threshold: int = 30

    def real(self, w: str) -> bool:
        k = key(w)
        if not k:
            return False
        return self.counts.get(k, 0) >= self.threshold or self.counts.get(k[:-1] + _FINAL.get(k[-1], k[-1]), 0) >= self.threshold


_FINAL = {"כ": "ך", "מ": "ם", "נ": "ן", "פ": "ף", "צ": "ץ"}


def _form(forms: Counter) -> str:
    """The printed form most witnesses gave (punctuation included)."""
    return forms.most_common(1)[0][0]


def rover(readings: list[list[str]], words: WordList | None = None, bonus: float = 0.6,
          weights: list[float] | None = None) -> list[str]:
    """One line from several engines' readings (each a list of words), word by word.  ``weights``: how much each
    reading counts (the project's "line_vote_weights": the engines known to read this print best count more, so a
    word two good engines read is not voted out by three poor ones that read it each their own way)."""
    wt = list(weights) if weights else [1.0] * len(readings)
    both = [(r, w) for r, w in zip(readings, wt) if r]
    rs, wts = [r for r, _ in both], [w for _, w in both]
    if not rs:
        return []
    ks = [[key(w) for w in r] for r in rs]
    piv = min(range(len(ks)), key=lambda i: (sum(Levenshtein.distance(ks[i], ks[j]) for j in range(len(ks))), i))
    pk = ks[piv]
    slots = [Counter() for _ in pk]
    forms = [dict() for _ in pk]
    ins = [Counter() for _ in range(len(pk) + 1)]
    insf: list[dict] = [dict() for _ in range(len(pk) + 1)]

    def add(slot, k, w):
        slots[slot][k] += cw
        forms[slot].setdefault(k, Counter())[w] += cw
    for r, k, cw in zip(rs, ks, wts):
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(pk, k):
            if tag == "equal":
                for d in range(i2 - i1):
                    add(i1 + d, k[j1 + d], r[j1 + d])
            elif tag == "replace":
                n = min(i2 - i1, j2 - j1)
                for d in range(n):
                    add(i1 + d, k[j1 + d], r[j1 + d])
                for d in range(n, i2 - i1):
                    slots[i1 + d][""] += cw
                if j2 - j1 > n:
                    t = tuple(k[j1 + n:j2])
                    ins[i1 + n][t] += cw
                    insf[i1 + n].setdefault(t, tuple(r[j1 + n:j2]))
            elif tag == "delete":
                for d in range(i1, i2):
                    slots[d][""] += cw
            elif tag == "insert":
                t = tuple(k[j1:j2])
                ins[i1][t] += cw
                insf[i1].setdefault(t, tuple(r[j1:j2]))
    out: list[str] = []
    n = sum(wts)
    for s in range(len(pk) + 1):
        if ins[s]:
            t, c = ins[s].most_common(1)[0]
            # (a small mark in brackets that one reader alone saw stays: others skip them; the word vote doubts it)
            alone = next((insf[s][x] for x in ins[s] if len(x) == 1 and whole_mark(insf[s][x][0])), None)
            # (most of them saw something here, each a little otherwise ("deleted", "deletod"): the word is there, and the
            # word vote decides what it is; only words as many as most of these readings have)
            some = sum(v for x, v in ins[s].items() if any(len(w) > 1 for w in x)) > n / 2 and any(len(w) > 1 for w in t)
            if c > n / 2 or some:
                out.extend(insf[s][t])
            elif alone:
                out.extend(alone)
        if s < len(pk):
            c = slots[s]
            best = max(c, key=lambda k: (c[k] + (bonus if k and words and words.real(k) else 0), c[k], k == pk[s]))
            if not best:                             # (as above: a mark only one reader saw)
                best = next((k for k in c if k and any(whole_mark(f) for f in forms[s][k])), best)
            if best:
                out.append(_form(forms[s][best]))
    return out


def reliability(agree: dict) -> dict:
    """Each witness's share of right words, estimated from how often pairs agree (two witnesses agree on a word
    about as often as both are right: a_xy = p_x p_y, so p_x = sqrt(a_xy a_xz / a_yz)).  agree: {(x, y): share}."""
    names = sorted({n for pair in agree for n in pair})
    out = {}
    for x in names:
        others = [n for n in names if n != x]
        est = []
        for i, y in enumerate(others):
            for z in others[i + 1:]:
                axy, axz = agree.get((x, y), agree.get((y, x))), agree.get((x, z), agree.get((z, x)))
                ayz = agree.get((y, z), agree.get((z, y)))
                if axy and axz and ayz:
                    est.append(min(1.0, math.sqrt(axy * axz / ayz)))
        out[x] = sum(est) / len(est) if est else 0.5
    return out


def three_way(cands: dict, words: WordList | None = None, rank: dict | None = None):
    """One place, read by several witnesses: cands {witness: word, or "" (the witness has nothing there), or None
    (the witness does not cover the place)}.  -> (word or "", in_doubt, why)."""
    have = {w: c for w, c in cands.items() if c is not None}
    if not have:
        return "", True, "no witness"
    votes: Counter = Counter()
    forms: dict = {}
    for w, c in have.items():
        k = key(c)
        votes[k] += 1
        forms.setdefault(k, Counter())[c] += 1
    top = votes.most_common()
    if top[0][1] * 2 > len(have) and len(have) >= 2:
        k = top[0][0]
        return (_pick_form(forms[k], have, rank) if k else ""), False, "majority"
    # no majority: a real word over a non-word, then the more reliable witness
    rank = rank or {}

    def score(item):
        w, c = item
        k = key(c)
        return (bool(k and words and words.real(c)), votes[k], rank.get(w, 0))
    w, c = max(have.items(), key=score)
    why = "only one witness" if len(have) == 1 else "witnesses disagree"
    return (c if key(c) else ""), len(have) > 1 or not (words and words.real(c)), why


def _pick_form(forms: Counter, have: dict, rank: dict | None) -> str:
    """Of the forms of the winning word (with or without its ״, its : ...), the commonest; on a tie, the one of the
    most reliable witness."""
    best = forms.most_common()
    if len(best) > 1 and best[0][1] == best[1][1] and rank:
        tied = {f for f, c in best if c == best[0][1]}
        for w in sorted(have, key=lambda w: -rank.get(w, 0)):
            if have[w] in tied:
                return have[w]
    return best[0][0]


def align(a: list[str], b: list[str]):
    """Word-level alignment of two readings by their letters: [(i or None, j or None)]."""
    ka, kb = [key(w) for w in a], [key(w) for w in b]
    out = []
    for tag, i1, i2, j1, j2 in Levenshtein.opcodes(ka, kb):
        if tag in ("equal", "replace"):
            n = min(i2 - i1, j2 - j1)
            out += [(i1 + d, j1 + d) for d in range(n)]
            out += [(i1 + d, None) for d in range(n, i2 - i1)]
            out += [(None, j1 + d) for d in range(n, j2 - j1)]
        elif tag == "delete":
            out += [(i, None) for i in range(i1, i2)]
        else:
            out += [(None, j) for j in range(j1, j2)]
    return out


# ---- comments of a commentary: the dibbur hamaschil, the mishnah's number
_NUM = {"א": 1, "ב": 2, "ג": 3, "ד": 4, "ה": 5, "ו": 6, "ז": 7, "ח": 8, "ט": 9, "י": 10, "יא": 11, "יב": 12,
        "יג": 13, "יד": 14, "טו": 15, "טז": 16}


def split_comments(words: list[str]) -> list[list[str]]:
    """A commentary's words -> its comments: each ends at a word ending in ':'."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        if w.endswith(":"):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def number_mark(comment: list[str]) -> tuple[int | None, int | None, list[str]]:
    """A comment opening with the perek's mark ("פ"ג", at a new perek) and/or the mishnah's number, a letter standing
    alone ("ז ב"ש אומרים"): (the perek, the mishnah's number, the comment without them).  A one-letter word never
    stands alone in the text itself."""
    perek = None
    if len(comment) > 1 and re.fullmatch(r'פ"([א-ח])', comment[0]):
        perek, comment = _NUM[comment[0][2]], comment[1:]
    if len(comment) > 1 and comment[0] in _NUM and not comment[0].endswith((":", ".")):
        return perek, _NUM[comment[0]], comment[1:]
    return perek, None, comment


def has_dibbur(comment: list[str], longest: int = 14) -> bool:
    """Does the comment open with a dibbur hamaschil (a word ending in '.' within its first words)?"""
    return any(w.endswith(".") for w in comment[:longest][:-1])


def with_dibbur(comment: list[str], longest: int = 14) -> str:
    """A comment as the library keeps one: its dibbur hamaschil (up to the first word ending in '.', within the first
    ``longest`` words) in bold, as Sefaria's commentaries are (``<b>...</b>``)."""
    for i, w in enumerate(comment[:longest]):
        if w.endswith(".") and i < len(comment) - 1:
            return "<b>" + " ".join(comment[:i + 1]) + "</b> " + " ".join(comment[i + 1:])
    return " ".join(comment)


# ---- a confidence for every word: every engine's reading weighed by how reliable it proved, its own confidence,
#      look-alike letters, and how well each reading fits its sentence

def tokens_with(items) -> list:
    """[(raw word, extra), ...] (an engine's words with their confidence, a text layer's with their boxes) ->
    [(token, extra)] cut as ``tokens`` cuts (punctuation joined to the word before, marks left out)."""
    out: list = []
    for raw, extra in items:
        ts = tokens(raw, out[-1][0] if out else None)
        if ts:
            out += [(t, extra) for t in ts]
        elif out:
            p = "".join(c for c in NOISE.sub("", raw or "") if c in ":.")
            if p:
                out[-1] = (out[-1][0].rstrip(":.,") + p[-1], out[-1][1])
    return out


def align_to(pivot: list[str], other: list) -> list:
    """For each word of ``pivot``, the word of ``other`` ([(token, extra)]) aligned to it: (token, extra), or
    ("", None) when ``other`` has nothing there."""
    out = [("", None)] * len(pivot)
    for i, j in align(pivot, [t for t, _ in other]):
        if i is not None and j is not None:
            out[i] = other[j]
    return out


def one_letter_pairs(a: str, b: str):
    """The letters that differ between two readings of the same length that differ in one or two places."""
    ka, kb = key(a), key(b)
    if len(ka) != len(kb) or ka == kb:
        return None
    d = [frozenset((x, y)) for x, y in zip(ka, kb) if x != y]
    return d if len(d) <= 2 else None


def learn_lookalikes(slots: list, winners: list, least: int = 8) -> set:
    """Letter pairs the engines mix up, learned from places that are not in doubt: a reading one or two letters off
    the agreed word.  slots: [{source: (word, conf)}]; winners: the agreed word of each (or None)."""
    c: Counter = Counter()
    for s, w in zip(slots, winners):
        if not w:
            continue
        for tok, _ in s.values():
            d = one_letter_pairs(tok, w) if tok else None
            if d:
                c.update(d)
    return {p for p, n in c.items() if n >= least and len(p) == 2}


# letters that look alike in a worn Rashi-script or square print, whatever this book's readers disagreed about: where
# every reader makes the same mistake (מתשבו, יסזור, ואונם) nothing is learned from their disagreements
LOOK_ALIKE = {frozenset(p) for p in ("חת", "סם", "חס", "הת", "הח", "דר", "בכ", "נג", "זו", "עט", "טמ", "פס", "צנ", "ךד")}
PROPOSE_RATIO = 50.0      # (0: nothing is proposed)
PROPOSE_LEAST = 200
PROPOSE_CHANCE = 0.03
CUT_ENDS = "נמצפכ"


def propose(form: str, words: "WordList", pairs: set, most: int = 3) -> list:
    """Real words one look-alike letter away from ``form``, far commoner in the library than it is (the readers agreed
    on "מתשבו": "מחשבו"); and, for a word ending in a letter that never ends one (שאינ), the word with its lost last
    letter.  The punctuation stays.  Abbreviations, numbers and marks are left alone."""
    if not PROPOSE_RATIO or words is None or re.search(r"['\"׳״()\[\]]", form or ""):
        return []
    k = key(form)
    if len(k) < 3 or k not in form:
        return []
    have = words.counts.get(k, 0)
    least = max(PROPOSE_LEAST, PROPOSE_RATIO * have)
    swap: dict = {}
    for p in pairs:
        if len(p) == 2 and p != frozenset("וי"):
            a, b = p
            swap.setdefault(a, set()).add(b)
            swap.setdefault(b, set()).add(a)
    found = {}
    for i, ch in enumerate(k):
        for o in swap.get(ch, ()):
            x = k[:i] + o + k[i + 1:]
            if words.counts.get(x, 0) >= least:
                found[x] = words.counts[x]
    if k[-1] in CUT_ENDS:
        for o in "אבגדהוזחטיךלםןסעףץקרשת":
            if words.counts.get(k + o, 0) >= least:
                found[k + o] = words.counts[k + o]
    return [form.replace(k, x, 1) for x, _ in sorted(found.items(), key=lambda t: -t[1])[:most]]


def is_lookalike(a: str, b: str, pairs: set) -> bool:
    d = one_letter_pairs(a, b)
    return bool(d) and all(p in pairs for p in d)


def source_weights(slots: list, least_sources: int = 5) -> tuple[dict, list]:
    """How reliable each source is, from the places most sources agree on (each source's share of agreement there),
    as the weight of its vote (the log-odds of being right: Nitzan & Paroush's weighted majority).  -> (weights,
    the agreed word per place or None).  A project with only three or four sources learns from the places where more
    than half of them agree (it learned nothing before, and every reader counted the same)."""
    most = max((len(s) for s in slots), default=0)
    if 3 <= most < least_sources:
        least_sources = most
    winners = []
    hit, seen = Counter(), Counter()
    for s in slots:
        ks = Counter(key(t) for t, _ in s.values())
        if len(s) >= least_sources:
            k, n = ks.most_common(1)[0]
            if n >= 0.7 * len(s) or (len(s) < 5 and n > len(s) / 2):
                winners.append(next(t for t, _ in s.values() if key(t) == k) if k else "")
                for src, (t, _) in s.items():
                    seen[src] += 1
                    hit[src] += key(t) == k
                continue
        winners.append(None)
    w = {}
    for src in seen:
        r = min(0.995, max(0.55, hit[src] / seen[src]))
        w[src] = math.log(r / (1 - r))
    return w, winners


def vote_probs(s: dict, weights: dict, temper: float = 0.5) -> dict:
    """{key: (probability, printed form)} for one place: each source's vote weighed by its reliability and by its
    own confidence in its word (none given: 0.85); tempered, since the engines' errors are not independent."""
    score: dict = {}
    forms: dict = {}
    for src, (t, conf) in s.items():
        q = 0.85 if conf is None else 0.5 + 0.5 * conf
        k = key(t)
        score[k] = score.get(k, 0.0) + weights.get(src, 1.0) * q
        forms.setdefault(k, Counter())[t] += weights.get(src, 1.0) * q
    m = max(score.values())
    z = sum(math.exp(temper * (v - m)) for v in score.values())
    return {k: (math.exp(temper * (v - m)) / z, forms[k].most_common(1)[0][0]) for k, v in score.items()}


# (how much the sentence counts: between look-alike letters, at any other place, for a reading one reader alone saw;
#  and how much of the vote is left between look-alike letters - chosen on lines whose right text is known)
SENTENCE_LOOK, SENTENCE, SENTENCE_ALONE, VOTE_LOOK, REAL_WORD = 1.0, 0.6, 0.5, 0.3, 0.7
KIN = 0.4            # a second reader of the same kind counts as this much of a reader


def combine(pv: dict, ctx: dict | None, words: WordList | None, lookalike: bool, support: dict | None = None) -> dict:
    """The final chance of each reading: the vote, times how well it fits its sentence (``ctx``: {key: score}, the
    language model's, capped at 6 below the best), times a little for a real word (found in the library).  When the
    readings differ only in look-alike letters the sentence counts more (the picture cannot tell them apart); a
    reading only one source saw counts it half (a language model likes a short or common word too well: one engine's
    cut-off "י" for "יתעפשו" must not win by it).  ``support``: {key: how many sources read it}."""
    alpha = SENTENCE_LOOK if lookalike else SENTENCE
    out = {}
    cm = 0.0
    if ctx:
        top = max(ctx.values())
        ctx = {k: max(v, top - 6.0) for k, v in ctx.items()}        # (the model's say has a limit)
        vals = [v for k, v in ctx.items() if k]
        cm = (sum(vals) / len(vals)) if vals else 0.0
    for k, (p, _) in pv.items():
        # between look-alike readings the readers often share one fault (in a small square print most of them
        # may read ר for ד): their vote is flattened, the sentence decides
        lp = (VOTE_LOOK if lookalike and ctx is not None else 1.0) * math.log(max(p, 1e-9))
        if ctx is not None:
            d = ctx.get(k, cm) - cm                  # (above or below the readings' average fit)
            if d > 0 and support is not None and support.get(k, 0) < 2:
                d *= SENTENCE_ALONE
            lp += alpha * d
        if words is not None and k and words.real(k):
            lp += REAL_WORD
        out[k] = lp
    m = max(out.values())
    z = sum(math.exp(v - m) for v in out.values())
    return {k: math.exp(v - m) / z for k, v in out.items()}


# ---- each reader's strong and weak points, learned (an engine sure of a ס where the page has ם counts for less)

BINS = (0.5, 0.7, 0.85, 0.95)


def conf_bin(c) -> str:
    if c is None:
        return "none"
    return str(sum(c >= b for b in BINS))


def difficulty(s: dict):
    """How sure, on average, the sources that give a number are at this place (None when none gives one): a source
    that gives no number of its own is judged by how it does at places this hard."""
    cs = [c for _, c in s.values() if c is not None]
    return sum(cs) / len(cs) if cs else None


def bin_for(c, d) -> str:
    return conf_bin(c) if c is not None else "none" + ("" if d is None else conf_bin(d))


_MARK = re.compile(r"[(\[][א-ת]{1,3}[)\]]|[א-ת]{1,3}[)\]]|[(\[][א-ת]{1,3}")


def small_mark(t: str) -> bool:
    """A note letter or a short reference in brackets: (שם), [ד], כד)."""
    return bool(_MARK.fullmatch(t.strip(".,:")))


_WHOLE_MARK = re.compile(r"\([א-ת]{1,3}\)|\[[א-ת]{1,3}\]")


def whole_mark(t: str) -> bool:
    """A small mark with both its brackets: (שם), [ד] - what a reader hardly ever makes up out of nothing."""
    return bool(_WHOLE_MARK.fullmatch((t or "").strip(".,:")))


def learn_engines(slots: list, winners: list) -> dict:
    """From the places most sources agree on: for each source, how often it is right at each level of its own
    sureness (its sureness made honest), how often it leaves a word out, and which letter it reads for which
    (Kraken reading ס where the page has ם ...)."""
    model: dict = {}
    for s, w in zip(slots, winners):
        if w is None:
            continue
        wk = key(w)
        dd = difficulty(s)
        for src, (t, c) in s.items():
            m = model.setdefault(src, {"bins": {}, "sub": Counter(), "n": 0, "right": 0, "miss": 0, "marks": [0, 0]})
            tk = key(t)
            if small_mark(w):                         # (a reader taught without the small marks skips them)
                m["marks"][0] += not tk
                m["marks"][1] += 1
            ok = tk == wk
            r = m["bins"].setdefault(bin_for(c, dd), [0, 0])
            r[0] += ok
            r[1] += 1
            m["n"] += 1
            m["right"] += ok
            if not ok:
                if not tk:
                    m["miss"] += 1
                elif wk and len(tk) == len(wk):
                    for x, y in zip(tk, wk):
                        if x != y:
                            m["sub"][y + x] += 1          # (the page's letter, then what the reader saw)
    return model


def honest(m: dict, c, d=None) -> float:
    """How often this source is right when it is this sure (its own number made honest; for a source that gives no
    number, how often it is right at places as hard as this one, ``d``: ``difficulty``)."""
    r = m["bins"].get(bin_for(c, d))
    if r and r[1] >= 20:
        return (r[0] + 1) / (r[1] + 2)
    return (m["right"] + 1) / (m["n"] + 2)


def p_read(m: dict, t: str, k: str, c, d=None, mark: bool = False) -> float:
    """The chance this source reads ``t`` where the page has ``k`` (``mark``: k is a small mark in brackets, which
    some readers leave out much oftener than words)."""
    acc = min(0.995, max(0.3, honest(m, c, d)))
    tk, kk = key(t), key(k)
    if tk == kk:
        return acc
    err = 1 - acc
    nerr = max(1, m["n"] - m["right"])
    if not tk:
        skipped, marks = m.get("marks", (0, 0))
        if mark and marks >= 5:
            return max(0.005, min(0.95, (skipped + 0.5) / (marks + 1)))
        return err * (m["miss"] + 0.5) / (nerr + 1)
    if kk and len(tk) == len(kk):
        d = [y + x for x, y in zip(tk, kk) if x != y]
        if len(d) <= 2:
            nsub = sum(m["sub"].values())
            p = err * (nsub + 0.5) / (nerr + 1)
            for yx in d:
                p *= (m["sub"][yx] + 0.2) / (nsub + 5)
            return p
    return err * 0.002                                   # (an unrelated misreading)


def vote_learned(s: dict, model: dict, temper: float = 0.5) -> dict:
    """{key: (probability, printed form)} for one place: each reading the sources gave, as the page's word, weighed
    by how likely every source's reading would be if it were (their learned strengths and weak points); tempered,
    since the readers' mistakes are not independent."""
    forms: dict = {}
    for src, (t, c) in s.items():
        forms.setdefault(key(t), Counter())[t] += 1
    ll = {}
    dd = difficulty(s)
    # (readers of one kind - "kraken" and "kraken:<model>" - make the same mistakes: two of them count as 1.4)
    kin = Counter(src.split(":")[0] for src in s)
    part = {src: (1 + KIN * (kin[src.split(":")[0]] - 1)) / kin[src.split(":")[0]] for src in s} \
        if any(src.startswith("kraken") or " kraken" in src for src in s) else {}
    for k in forms:
        v = 0.0
        mark = bool(k) and any(small_mark(f) for f in forms[k])
        for src, (t, c) in s.items():
            m = model.get(src)
            if m is None:
                continue
            v += (part.get(src, 1.0) if "kraken" in src else 1.0) * math.log(max(p_read(m, t, k, c, dd, mark), 1e-12))
        ll[k] = temper * v
    mx = max(ll.values())
    z = sum(math.exp(v - mx) for v in ll.values())
    return {k: (math.exp(v - mx) / z, forms[k].most_common(1)[0][0]) for k, v in ll.items()}


def strengths(model: dict, top: int = 6) -> dict:
    """A plain summary per source: right how often, at each sureness, and its most common letter mix-ups."""
    out = {}
    for src, m in model.items():
        out[src] = {"right": round(m["right"] / max(1, m["n"]), 3),
                    "right_when_sure": {b: round(r[0] / r[1], 3) for b, r in sorted(m["bins"].items()) if r[1] >= 20},
                    "leaves_out": round(m["miss"] / max(1, m["n"]), 3),
                    "mixes_up": [f"reads {yx[1]} for {yx[0]}: {n}" for yx, n in m["sub"].most_common(top)]}
    return out
