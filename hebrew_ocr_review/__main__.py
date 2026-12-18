"""python -m hebrew_ocr_review <command> <project.json>

  run      everything: page pictures, areas, lines and OCR, the text, the review package
  areas    page pictures and the areas to read (then open editor.html to change them, and run again)
  ocr      cut the areas into lines and read them (only new lines are read)
  text     choose every word (work/words.json, text.txt, doubts.tsv, doubts_to_check.txt)
  review   make the review package (review/review.html)
  apply    read the answers from the review page [file] and use them (then run "text" again)
  notes    mark the notes of the notes file again (text.txt, words.json, notes_found.tsv), without choosing the
           words again (then "review" to show them)
"""
import json
import os
import sys

from . import areas, merge, ocr, review
from .pages import make_pages
from .project import load


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] not in ("run", "areas", "ocr", "text", "review", "apply", "notes"):
        print(__doc__)
        return 2
    cmd, pr = argv[0], load(argv[1])
    sys.stdout.reconfigure(encoding="utf-8")
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    if cmd == "apply":
        review.apply(pr, argv[2] if len(argv) > 2 else None, log)
        return 0
    if cmd == "notes":
        merge.notes_again(pr, log)
        return 0
    pages = make_pages(pr, log)
    json.dump({p["id"]: p["printing"] for p in pages}, open(os.path.join(pr.work, "pages_index.json"), "w"))
    if cmd in ("run", "areas"):
        areas.run(pr, pages, log)
    if cmd in ("run", "ocr"):
        regions = json.load(open(os.path.join(pr.folder, "regions.json"), encoding="utf8"))["pages"]
        lines = ocr.make_lines(pr, regions, pages)
        log(f"{len(lines)} lines; {sum(l['big'] for l in lines)} of larger letters, not read")
        ocr.run_engines(pr, lines, log)
    if cmd in ("run", "text"):
        merge.run(pr, pages, log)
    if cmd in ("run", "review"):
        review.package(pr, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
