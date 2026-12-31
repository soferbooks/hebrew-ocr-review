"""A project file: what is read, from which printings, with which engines.  Everything about one book is here, not
in the code.  JSON; paths are relative to the project file's folder (or absolute).  See examples/project.json.

Each printing:
  key          a short name, used in file names (e.g. "scan", "older")
  label        shown to people ("The 1883 edition")
  pdf / pages  a PDF and the pages to read (1-based; [first, last] or a list), rendered at "dpi" (default 400)
  images       or a folder of page pictures (jpg/png/tif), deskewed unless "deskew": false
  straighten   false: leaning or curved pages are left as they are (default: made straight, straight.py)
  id_prefix    page ids are <prefix><page number> (PDF) or <prefix><file name up to its first "-"> (pictures)
  text_layer   true: the PDF's own text layer is one more reader (and is used to find headings)
  engines      the OCR engines for this printing's script, e.g. ["tess:heb4", "kraken"] (see "engines" below)
  areas        how its areas are found: {"mode": "heading", "heading_key": ..., "stop_headings": [...]} (text layer),
               {"mode": "match", "reference": <printing key>, "known_texts": <folder of .txt>, "tsv_model": ...}
               (line pieces that match the reference printing's text), {"mode": "file", "file": ...} (boxes found by another
               program, in reading order), {"mode": "parts"} (shown by you on one page,
               found on the others: parts.py; "known_texts" and "reader": by the words too, whose.py), or {"mode": "manual"} (drawn in the editor)
  role         "anchor": its order is the order of the text and the others are placed onto it (exactly one);
               "base": its words are the text, the others correct it (default: the anchor);
               "fill": where the base has nothing, its readings give the words (the anchor fills by default);
               "vote": it only votes on words the others read
  only_votes   true (with "anchor"): it gives the order only; its readings vote but never give a word where a base or
               fill printing read one
  show_pictures  false: its pictures are never put in the review package (e.g. a scan that may not be shared)
"""
import json
import os

DEFAULTS = {
    "work": "work",
    "decide": {"sure": 0.97, "flag": 0.80, "flag_sentence": 0.90, "temper": 0.35,
               "drop_bracketed_where_base_lacks": True},
    "thumb_width": 900,
    "review": {"page_width": 560, "crop_lines": 2.5, "crop_max_width": 760, "quality": 90, "page_quality": 55},
}


class Project(dict):
    @property
    def folder(self):
        return self["_folder"]

    def path(self, p):
        if p is None:
            return None
        p = os.path.expanduser(p)
        return p if os.path.isabs(p) else os.path.normpath(os.path.join(self.folder, p))

    @property
    def work(self):
        return self.path(self["work"])

    def printing(self, key):
        return next(p for p in self["printings"] if p["key"] == key)

    @property
    def anchor(self):
        return next(p for p in self["printings"] if p.get("role") == "anchor")

    @property
    def base(self):
        return next((p for p in self["printings"] if p.get("role") == "base"), self.anchor)

    def fills(self):
        f = [p for p in self["printings"] if p.get("role") == "fill"]
        return f or [self.anchor]

    def shown(self, key):
        return self.printing(key).get("show_pictures", True)


def load(path):
    path = os.path.abspath(path)
    with open(path, encoding="utf8") as f:
        d = json.load(f)
    pr = Project({**DEFAULTS, **d})
    for k, v in DEFAULTS.items():
        if isinstance(v, dict):
            pr[k] = {**v, **d.get(k, {})}
    pr["_folder"] = os.path.dirname(path)
    pr["_file"] = path
    roles = [p.get("role") for p in pr["printings"]]
    if roles.count("anchor") != 1:
        raise SystemExit("the project needs exactly one printing with \"role\": \"anchor\"")
    os.makedirs(pr.work, exist_ok=True)
    return pr
