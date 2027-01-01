"""python -m hebrew_ocr_review <command> <project.json>

  run      everything: page pictures, areas, lines and OCR, the text, the review package
  areas    page pictures and the areas to read (then open editor.html to change them, and run again)
  ocr      cut the areas into lines and read them (only what changed is done again; a line picture already read
           by an engine is never read again)
  text     choose every word (work/words.json, text.txt, doubts.tsv, doubts_to_check.txt)
  review   make the review package (review/review.html)
  apply    read the answers from the review page [file] and use them (then run "text" again)
  volunteer  <out_dir>: a clean, smaller copy of the review package for volunteers on a public website
           (with --boxes: only the page pictures and boxes.json, for settling the areas first)
  volunteer-take  <regions_edited.json> [--out file]: take volunteers' areas back into the project
  footnotes  read the printer's footnotes the layout rules found (after "areas"), with the full OCR vote, as a
           project of their own in <folder>/footnotes; their notes into footnotes.json
  notes    mark the notes of the notes file again (text.txt, words.json, notes_found.tsv), without choosing the
           words again (then "review" to show them)
  readers  <folder of Kraken models> [--lines 40] [--put]: which of your readers suit this print: all read the
           same few lines and are judged by each other (choose.py); --put adds the best to the project file
  recheck  [second_reading.json]: what may be missing, doubled or out of place in the finished text (recheck.py); the
           second reading is {line id: text}, every row read again by one more reader
"""
import json
import os
import sys

from . import areas, merge, ocr, review
from .pages import make_pages
from .project import load


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2 or argv[0] not in ("run", "areas", "ocr", "text", "review", "apply", "notes", "volunteer", "volunteer-take",
                                                 "footnotes", "readers", "recheck"):
        print(__doc__)
        return 2
    cmd, pr = argv[0], load(argv[1])
    if cmd == "volunteer-take":
        from . import volunteer
        if len(argv) < 3:
            print(__doc__)
            return 2
        out = argv[argv.index("--out") + 1] if "--out" in argv else None
        try:
            volunteer.take_in(pr, argv[2], out)
        except volunteer.VolunteerError as e:
            print("REFUSED:", e)
            return 1
        return 0
    sys.stdout.reconfigure(encoding="utf-8")
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    if cmd == "apply":
        review.apply(pr, argv[2] if len(argv) > 2 else None, log)
        return 0
    if cmd == "recheck":                                       # a finished text: what is missing, doubled, out of place
        from . import recheck
        words = json.load(open(os.path.join(pr["work"], "words.json"), encoding="utf-8"))["words"]
        again = json.load(open(argv[2], encoding="utf-8")) if len(argv) > 2 else None
        for name, places in recheck.check(words, again).items():
            log(f"{name}: {len(places)}")
            for x in places[:200]:
                log("   ", x if isinstance(x, str) else "  ".join(map(str, x)) if isinstance(x, (tuple, list)) else words[x]["word"])
        return 0
    if cmd == "readers":
        if len(argv) < 3 or not os.path.isdir(argv[2]):
            print(__doc__)
            return 2
        from . import choose
        n = int(argv[argv.index("--lines") + 1]) if "--lines" in argv else 40
        choose.run(pr, argv[2], n, "--put" in argv, log)
        return 0
    if cmd == "volunteer":
        if len(argv) < 3:
            print(__doc__)
            return 2
        from . import volunteer
        try:
            (volunteer.make_boxes if "--boxes" in argv else volunteer.make)(pr, argv[2], log=log)
        except volunteer.VolunteerError as e:
            print("REFUSED:", e)
            return 1
        return 0
    if cmd == "footnotes":
        from . import footnotes
        path = footnotes.project(pr)
        main(["run", path])
        footnotes.split(pr, load(path), log)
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
        st = {}
        lines = ocr.make_lines(pr, regions, pages, st)
        log(f"{len(lines)} lines; {sum(l['big'] for l in lines)} of larger letters, not read")
        log(f"  pages as they were: {st['pages_same']}, pages with a change: {st['pages_redone']}; lines kept "
            f"{st['kept']}, cut at a new edge {st['cropped']}, made wider {st['widened']}, new {st['new']}, "
            f"dropped {st['dropped']}; mended (two lines cut as one, a line in pieces, a line cut by its area's edge) "
            f"{st.get('mended', 0)}")
        ocr.run_engines(pr, lines, log)
    if cmd in ("run", "text"):
        merge.run(pr, pages, log)
    if cmd in ("run", "review"):
        review.package(pr, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
