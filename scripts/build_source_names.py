"""Make hebrew_ocr_review/data/source_names.json: the names a reference can hold, from the library's own titles
(Sefaria's schemas: masechtos of the Bavli, Yerushalmi, Mishnah and Tosefta, the books of the Tanach, the Midrash Rabbah
names, the Mishneh Torah, Shulchan Aruch ...), and the short forms and reference words written by hand in
hebrew_ocr_review/data/source_names_extra.json.   python scripts/build_source_names.py [<schemas folder>]"""
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "hebrew_ocr_review", "data")
SCHEMAS = sys.argv[1] if len(sys.argv) > 1 else "sefaria-export/schemas"


def clean(t):
    t = re.sub(r"[\u0591-\u05c7]", "", t or "")
    return t.replace("״", '"').replace("׳", "'").replace("”", '"').strip()


def main():
    groups = {"talmud": set(), "tanach": set(), "other": set()}
    for f in glob.glob(os.path.join(SCHEMAS, "*.json")):
        try:
            d = json.load(open(f, encoding="utf8"))
        except (OSError, ValueError):
            continue
        cat, t = d.get("categories") or [], clean(d.get("heTitle"))
        if not t or " על " in t or d.get("title", "").find(" on ") >= 0:
            continue
        if cat[:2] in (["Talmud", "Bavli"],) and len(cat) == 3:
            groups["talmud"].add(t)
        elif cat[:2] == ["Talmud", "Yerushalmi"]:
            groups["talmud"].add(re.sub(r"^תלמוד ירושלמי ", "", t))
        elif cat[:1] == ["Mishnah"] and len(cat) == 2:
            groups["talmud"].add(re.sub(r"^משנה ", "", t))
        elif cat[:1] == ["Tosefta"] and len(cat) <= 3 and cat[1:2] != ["Lieberman Edition"]:
            groups["talmud"].add(re.sub(r"^תוספתא ", "", t))
        elif cat[:1] == ["Tanakh"] and len(cat) == 2 and cat[1] in ("Torah", "Prophets", "Writings"):
            groups["tanach"].add(t)
        elif cat[:2] in (["Midrash", "Aggadah"], ["Midrash", "Halakhah"], ["Midrash", "Tanchuma"]) or \
                cat[:2] == ["Kabbalah", "Zohar"] or cat[:2] == ["Halakhah", "Shulchan Arukh"]:
            groups["other"].add(t)
        elif cat[:2] == ["Halakhah", "Mishneh Torah"] and t.startswith("משנה תורה, הלכות "):
            groups["other"].add(t.split(", ", 1)[1])
    extra = json.load(open(os.path.join(DATA, "source_names_extra.json"), encoding="utf8"))
    junk = re.compile(r"מבוא|הקדמות|קריאה|אהבוך|עין אי|;|טבול יום|דרכי התלמוד|דרך חיים|אגדות היהודים|אורים ותומים")
    out = {k: sorted(x for x in v if not junk.search(x)) for k, v in groups.items()}
    out.update({k: v for k, v in extra.items() if not k.startswith("_")})
    json.dump(out, open(os.path.join(DATA, "source_names.json"), "w", encoding="utf8"), ensure_ascii=False, indent=0)
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
