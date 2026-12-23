"""The text's own patterns, used before a person is asked.

A word in doubt whose readings are one real word or pattern and the rest no word is decided here, not asked: "(דף"
against "(רף" and "ודף" before "נג:)" is a reference, and only one of them is one.  What counts as a word:

- a reference opened in brackets: "(" or "[" and a source's name (``source_names``: a masechta of the Bavli, Yerushalmi,
  Mishnah or Tosefta, a book of the Tanach, a Midrash Rabbah, a sefer or rishon often cited, or a short form, "ב"מ"),
  or a reference word ("דף", "שם", "פרק", "ע"ש" ...); the same names further in an open bracket, or right after a
  reference word ("מסכת סוכה", "בפרק") - and then a name read by even one engine decides, the non-name reading
  ("סוכר") is dropped;
- a number after a reference ("(דף נג:)", "(ויקרא כב)"), a chapter number closing a bracket ("יח)"), a comment's
  number after its last word ("...לה: יב");
- a word (abbreviations with their marks: "ע"ש", "ב"מ") found ``least`` times or more in the word forms of the
  printing's kind of text (``build_forms``: the Mishnah, Rashi, Tosafos and the like, and the book's own sure words).

A reading that opens no bracket where the words after it close one ("ודף" before "נג:)") does not fit, when another
reading opens it.  Options shown to a person are only the words among the readings (and "no word" when the vote gave
it a real chance); they can always type another.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter

from . import settings
from . import vote as V

MASECHTOS = {
    "ברכות", "פאה", "דמאי", "כלאים", "שביעית", "תרומות", "מעשרות", "מעשר", "חלה", "ערלה", "ביכורים", "בכורים", "שבת",
    "עירובין", "ערובין", "פסחים", "שקלים", "יומא", "סוכה", "ביצה", "תענית", "מגילה", "חגיגה", "יבמות", "כתובות",
    "נדרים", "נזיר", "סוטה", "גיטין", "קידושין", "קדושין", "סנהדרין", "מכות", "שבועות", "עדיות", "עדויות", "אבות",
    "הוריות", "זבחים", "מנחות", "חולין", "בכורות", "ערכין", "תמורה", "כריתות", "מעילה", "תמיד", "מדות", "מידות",
    "קינים", "כלים", "אהלות", "נגעים", "פרה", "טהרות", "מקואות", "מקוואות", "נדה", "מכשירין", "זבים", "ידים",
    "ידיים", "עוקצין", "עוקצים", "ב\"ק", "ב\"מ", "ב\"ב", "ע\"ז", "ר\"ה", "מ\"ק", "מו\"ק", "ט\"י", "ב\"ר", "ויק\"ר",
    "תוספתא", "ירושלמי", "ספרי", "ספרא", "מכילתא", "תו\"כ",
}
REF_WORDS = {"דף", "שם", "פרק", "פ\"ק", "פ\"ב", "פ\"ג", "פ\"ד", "פ\"ה", "פ\"ו", "פ\"ז", "פ\"ח", "פ\"ט", "פ\"י",
             "ע\"ש", "ע\"א", "ע\"ב", "עיין", "ועיין", "וע\"ש", "כו'", "וכו'", "ושם", "משנה", "מתני'", "גמ'", "סוף",
             "ריש", "פסוק"}
_NAMES: dict = {}
_PREFIX = "ובמלהשכד"
_GENERIC = {"על", "של", "בן", "בר", "רבי", "אבי", "עד", "את", "הוא", "מן", "כל", "לא"}


def source_names() -> dict:
    """{"names": the forms of the source names (library titles, their words, short forms), "refw": the words that
    introduce a reference} from data/source_names.json (made by scripts/build_source_names.py from the library's
    titles, with data/source_names_extra.json); cached."""
    if _NAMES:
        return _NAMES
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "source_names.json")
    try:
        d = json.load(open(f, encoding="utf8"))
    except (OSError, ValueError):
        d = {}
    names = set(MASECHTOS) | set(V.BOOKS)
    for g in ("talmud", "tanach"):
        for t in d.get(g, []):
            names.add(form(t))
            for w in t.split():
                k = form(w)
                if len(k) >= 3 and k not in _GENERIC:
                    names.add(k)
    for g in ("other", "short_forms", "book_short"):
        names.update(form(t) for t in d.get(g, []))
    refw = set(REF_WORDS) | {form(t) for t in d.get("ref_words", [])}
    names.discard("")
    refw.discard("")
    _NAMES.update(names=names, refw=refw)
    return _NAMES


_VAL = {c: v for c, v in zip("אבגדהוזחטיכלמנסעפצקרשת",
                             [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 200, 300, 400])}
_VAL.update({"ך": 20, "ם": 40, "ן": 50, "ף": 80, "ץ": 90})
_HEB = re.compile(r"[\u05d0-\u05ea]")
# letter pairs the readers mix up most (a final י for ו, ר for ד, ב for כ, ה for ח ...): a known word one letter away
# that differs by one of them is a likely word
CONFUSED = {frozenset(p) for p in ("יו", "רד", "בכ", "הח", "זו", "הת", "חת", "סם", "נג", "כמ", "עצ", "טמ", "ןו", "ךר", "ןז")}
_MARKS = str.maketrans({"״": '"', "׳": "'", "”": '"', "’": "'"})


def form(t: str) -> str:
    """A word's letters with its abbreviation marks (״ ׳ as " '), no brackets, stops or nikud: "ע"ש)" -> "ע"ש"."""
    t = (t or "").translate(_MARKS)
    t = re.sub(r"[\u0591-\u05c7]", "", t)
    t = re.sub(r"[^\u05d0-\u05ea\"']", "", t)
    return t.lstrip("\"'").rstrip('"')


def is_number(t: str) -> bool:
    """A Hebrew number of one to four letters, its letters from the largest down ("קכג", "טו", "טז"; not "יכ")."""
    k = re.sub(r"[()\[\].:,'\"׳״]", "", t or "")
    if not (1 <= len(k) <= 4) or not all(c in _VAL for c in k):
        return False
    if k.endswith(("טו", "טז")):
        k = k[:-2] + "ט"
    vals = [_VAL[c] for c in k]
    return all(a > b for a, b in zip(vals, vals[1:])) and "יה" not in k and "יו" not in k


def build_forms(paths, folder_globs=("Vilna Edition.json", "Mishnah, ed. Romm, Vilna 1913.json", "merged.json")) -> Counter:
    """The word forms (``form``) of texts: JSON files (every string in them) or plain text, or folders of them (in each
    folder the first of ``folder_globs`` found).  -> {form: how often}."""
    out = Counter()

    def strings(x):
        if isinstance(x, str):
            yield x
        elif isinstance(x, list):
            for y in x:
                yield from strings(y)
        elif isinstance(x, dict):
            for y in x.values():
                yield from strings(y)

    def take(f):
        if f.endswith(".json"):
            try:
                d = json.load(open(f, encoding="utf8"))
            except (OSError, ValueError):
                return
            texts = strings(d.get("text", d) if isinstance(d, dict) else d)
        else:
            texts = [open(f, encoding="utf8", errors="replace").read()]
        for s in texts:
            s = re.sub(r"<[^>]+>", " ", s)
            for t in s.split():
                k = form(t)
                if _HEB.search(k):
                    out[k] += 1

    for p in paths:
        if os.path.isfile(p):
            take(p)
            continue
        for root, dirs, files in os.walk(p):
            dirs.sort()
            for g in folder_globs:
                if g in files:
                    take(os.path.join(root, g))
                    break
    return out


class Patterns:
    def __init__(self, forms: dict | None = None, least: int = 3):
        self.forms, self.least = forms or {}, least

    def word(self, t: str) -> bool:
        k = form(t)
        if not k or not _HEB.search(k) or len(re.sub(r"[\"']", "", k)) < 2 and "'" not in k:
            return False                # (a letter by itself is a word only as a number: ``known``)
        if self.forms.get(k, 0) >= self.least:
            return True
        k2 = k[:-1] + V._FINAL.get(k[-1], k[-1]) if k else k
        return self.forms.get(k2, 0) >= self.least

    def one_away(self, reading: str, others=()) -> list:
        """Known words one letter from ``reading`` (same length, three letters or more), the letter changed one the
        readers mix up (final י/ו, ר/ד, ב/כ, ה/ח ...) or one that another reading (``others``) has there:
        [(word, count)], the most common first.  Only used where no reading is a word (``settle``)."""
        k = form(reading)
        if len(k) < 3 or not re.fullmatch(r"[\u05d0-\u05ea]+", k):
            return []
        idx = self.__dict__.setdefault("_by_len", None)
        if idx is None:
            idx = {}
            for f, n in self.forms.items():
                if n >= self.least and re.fullmatch(r"[\u05d0-\u05ea]+", f):
                    idx.setdefault(len(f), []).append((f, n))
            self._by_len = idx
        out = []
        for f, n in idx.get(len(k), ()):
            diff = [i for i, (a, b) in enumerate(zip(k, f)) if a != b]
            if len(diff) != 1:
                continue
            i = diff[0]
            if frozenset((k[i], f[i])) in CONFUSED or any(len(o) == len(k) and o[i] == f[i] for o in others):
                out.append((f, n))
        return sorted(out, key=lambda x: -x[1])

    def count(self, t: str, ctx=None) -> int:
        """How often the word's form is found (a reference: as often as can be)."""
        return 10 ** 9 if self.reference(t, ctx) else self.forms.get(form(t), 0)

    @staticmethod
    def is_name(k: str) -> bool:
        """A source's name (``source_names``), alone or after one prefix letter ("בסוכה", "ומסכת" not): True/False."""
        n = source_names()["names"]
        if k in n:
            return True
        return len(k) >= 5 and k[0] in _PREFIX and k[1:] in n and not k[1:].endswith(("'", '"'))

    @staticmethod
    def in_reference(ctx) -> bool:
        """The words before (nearest last) leave us inside a bracket that is still open, or right after a word that
        introduces a reference ("דף", "פרק", "מסכת", "ד"ה" ...) or a source's name."""
        ctx = [w for w in (ctx or []) if w][-6:]
        for w in reversed(ctx):
            if ")" in w or "]" in w:
                break
            if "(" in w or "[" in w:
                return True
        if ctx:
            pk = form(ctx[-1])
            if pk in source_names()["refw"] or (len(pk) >= 3 and Patterns.is_name(pk) and "(" not in ctx[-1]
                                               and "[" not in ctx[-1] and pk in source_names()["names"]):
                return True
        return False

    def reference(self, t: str, ctx=None) -> bool:
        """A reference: an opening bracket and a source's name or reference word ("(דף", "[שם", "(ויקרא", "(ב"מ",
        "(סוכה"); or, with the words before (``ctx``), the same name inside an open bracket or right after a
        reference word ("מסכת סוכה", "ד"ה")."""
        if not t:
            return False
        k = form(t)
        if not k:
            return False
        if t[0] in "([":
            return k in source_names()["refw"] or self.is_name(k) or (k[:1] == "ו" and k[1:] in source_names()["names"])
        return ctx is not None and (k in source_names()["refw"] or self.is_name(k)) and self.in_reference(ctx)

    def known(self, t: str, prev: str = "", nxt: str = "", ctx=None) -> bool:
        """``t`` is a word or a pattern of the text, where it stands (``prev``, ``nxt``: the words beside it;
        ``ctx``: the words before it, nearest last)."""
        if not t:
            return False
        if ctx is None and prev:
            ctx = [prev]
        if self.reference(t, ctx):
            return True
        if is_number(t):
            pk = form(prev)
            if t.rstrip(".:").endswith((")", "]")) or (prev and prev[:1] in "([") or pk in REF_WORDS or \
                    pk in MASECHTOS or pk in V.BOOKS or (prev or "").endswith(":") or pk in ("דף", "פרק") or \
                    (ctx and self.in_reference(ctx) and pk in source_names()["names"]):
                return True
        if t[0] in "([" and not self.reference(t):
            return self.word(t[1:])
        return self.word(t)


def one_letter(a: str, b: str) -> bool:
    """Two forms of one length, one letter apart."""
    a, b = form(a), form(b)
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def opens_needed(before: list[str], after: list[str]) -> bool:
    """The words after close a bracket ("נג:)") that nothing before has opened: the word here should open it."""
    depth = 0
    for w in after[:4]:
        if "(" in w:
            return False
        if ")" in w:
            depth = 1
            break
    if not depth:
        return False
    for w in reversed(before[-6:]):
        if ")" in w:
            return True
        if "(" in w:
            return False
    return True


HOW = "settled by the text's own patterns"


def settle(words_out: list, pat: Patterns, log=print) -> int:
    """Each word still in doubt (not answered by a person): its readings that are no word, where another reading
    is a word or pattern that fits there, are dropped; one left, read by two readers or more, and among the vote's
    options: decided.  Every doubt's options are cut to the words among them.  -> how many were decided."""
    n = 0
    for x, r in enumerate(words_out):
        if not r.get("doubt") or r["how"] == "settled by hand":
            continue
        # (a word only one printing has: the doubt is whether it is there at all - no pattern answers that)
        if r.get("from", "").startswith("only in"):
            continue
        before = [w["word"] for w in words_out[max(0, x - 6):x]]
        after = [w["word"] for w in words_out[x + 1:x + 5]]
        prev, nxt = (before[-1] if before else ""), (after[0] if after else "")
        sup = Counter()
        for src, rd in r["readings"].items():
            if rd and rd[0]:
                sup[rd[0]] += 1
        n += one_letter_away(r, sup, pat, prev, nxt)
        if not r.get("doubt"):
            continue
        cands = list(dict.fromkeys(list(r.get("options", {})) + [f for f, _ in sup.most_common()]))
        cands = [c for c in cands if c]
        ok = [c for c in cands if pat.known(c, prev, nxt, before)]
        # (a rare form a letter away from a very common one - "שס" beside "שם" - is a misreading, not a word here)
        cnt = {c: pat.count(c, before) for c in ok}
        ok = [c for c in ok if not (cnt[c] < 20 and any(one_letter(c, d) and cnt[d] >= 200 * max(1, cnt[c]) for d in ok))]
        if opens_needed(before, after) and any(c[:1] == "(" for c in ok):
            ok = [c for c in ok if c[:1] == "("]
        support = lambda c: sum(n_ for f, n_ in sup.items() if f == c)
        opts = r.get("options", {})
        sure = [c for c in ok if c in opts and support(c) >= 2]
        # (a source's name in a reference - after its bracket, inside an open one, or after "מסכת"/"פרק" - read by even one
        # engine, with no other name there: it is the name, and the readings that are no reference are dropped)
        refs = [c for c in ok if pat.reference(c, before) and (c[:1] in "([" or pat.is_name(form(c))) and not is_number(c)
                and form(c) != form(prev)]            # (the same name twice running is a doubled word, not a reference)
        if refs and len({V.key(c) for c in refs}) == 1 and any(support(c) >= 1 for c in refs):
            ok, sure = refs, refs
        keys = {V.key(c) for c in sure}
        if len(keys) == 1 and len(ok) and len({V.key(c) for c in ok}) == 1:
            w = max(sure, key=lambda c: (opts.get(c, 0), support(c)))
            r.update(word=w, doubt=False, how=HOW, conf=max(r.get("conf", 0), 0.9),
                     patterns={"chosen": w, "was": dict(opts), "words": ok})
            n += 1
            continue
        shown = {c: p for c, p in opts.items() if c in ok}
        for c in ok:
            if c not in shown and len(shown) < 4:
                shown[c] = round(support(c) / max(1, sum(sup.values())), 3)
        if "" in opts and opts[""] >= 0.1:
            shown[""] = opts[""]
        if shown:
            r["options"] = dict(sorted(shown.items(), key=lambda kv: -kv[1])[:4])
            if r["word"] not in r["options"] and r["word"] in opts:
                r["options"] = {r["word"]: opts[r["word"]], **r["options"]}
    if n:
        log(f"  decided by the text's own patterns (references, numbers, words of its kind of text): {n}")
    return n


def one_letter_away(r: dict, sup: Counter, pat: "Patterns", prev: str, nxt: str) -> int:
    """No reading is a known word (and none is a number, a reference or a mark), but a known word is one letter away
    from one (a letter the readers mix up, or one another reading has there): it is offered as a choice, and chosen
    when it is far more common than anything else one letter away and some reading backs its letter.  A reading that
    already is a word is never changed.  -> 1 if the word was decided, else 0."""
    reads = [t for t in sup if t]
    if not reads or any(pat.known(t, prev, nxt) for t in reads) or any(form(t) in REF_WORDS for t in reads):
        return 0
    found = {}
    for t in reads:
        for f, n in pat.one_away(t, [form(o) for o in reads if o != t]):
            found[f] = max(found.get(f, 0), n)
    if not found:
        return 0
    ranked = sorted(found.items(), key=lambda kv: -kv[1])
    best, n1 = ranked[0]
    n2 = ranked[1][1] if len(ranked) > 1 else 0
    opts = dict(r.get("options", {}))
    opts.setdefault(best, 0.05)
    r["options"] = dict(sorted(opts.items(), key=lambda kv: -kv[1])[:5])
    if n1 >= 1000 and n1 >= 20 * max(1, n2):
        r.update(word=best, doubt=False, how=HOW, conf=max(r.get("conf", 0), 0.9),
                 patterns={"chosen": best, "was": dict(opts), "words": [best], "one_letter_away_from": reads})
        return 1
    return 0


LIBRARY = os.environ.get("HEBREW_OCR_LIBRARY") or settings.read().get("library", "sefaria-export/json")


def default_sources(pr, log=print) -> list:
    """The folders a project's word forms are made from when it gives no "word_forms_from": ``base`` of
    data/default_sources.json, the project's "word_forms_genres" (names in its ``genres``), its "word_forms_extra"
    (paths); relative paths are in the library (project "library_root", else ``LIBRARY``).  Missing ones are skipped."""
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "default_sources.json"),
                       encoding="utf8"))
    rel = list(d["base"])
    for g in pr.get("word_forms_genres") or []:
        if g not in d["genres"]:
            log(f"  word forms: unknown genre {g!r} (known: {', '.join(d['genres'])})")
        rel += d["genres"].get(g, [])
    root = pr.get("library_root") or LIBRARY
    out = []
    for p in dict.fromkeys(rel + list(pr.get("word_forms_extra") or [])):
        full = p if os.path.isabs(p) else os.path.join(root, p)
        if os.path.exists(full):
            out.append(full)
        else:
            log(f"  word forms: {p!r} not found, skipped")
    return out


def load_forms(pr, log=print) -> Patterns:
    """The project's lexicon of word forms and the reference rules.  By default every project has them: the word
    forms are made (once, into work/word_forms.json) from ``default_sources``; a project overrides with
    "word_forms" (a JSON {form: count} file; made from "word_forms_from" when missing), or "word_forms": false for
    no lexicon (the reference rules and numbers still hold).  The lexicon only chooses among the readings."""
    f = pr.get("word_forms")
    if f is False:
        return Patterns({}, pr.get("word_forms_least", 3))
    path = pr.path(f or "work/word_forms.json")
    if not os.path.exists(path):
        src = pr.get("word_forms_from") or default_sources(pr, log)
        log(f"  word forms: reading {len(src)} sources ...")
        c = build_forms(src)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(dict(c), open(path, "w", encoding="utf8"), ensure_ascii=False)
    forms = json.load(open(path, encoding="utf8"))
    return Patterns(forms, pr.get("word_forms_least", 3))
