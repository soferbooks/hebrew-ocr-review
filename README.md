# hebrew-ocr-review

Read a Hebrew text, such as a commentary printed in a page's margins, from page pictures. Several OCR engines read
it, and so can several printings of it. The program chooses every word by a vote that learns each reader's strong
and weak points, and by how well each reading fits its sentence. A person then checks only the words still in doubt,
on a review page that also works offline and on a phone.

## What it does

1. **Page pictures.** A PDF's pages are rendered, or a folder of photos is straightened.
2. **Areas.** It finds the areas to read on each page. It can look under the text's own heading in a PDF's text layer,
   or match lines against another printing of the same text, or you draw the areas yourself. Every area is cut into
   its columns, so two columns side by side are never read as one line. You can change any box in `editor.html`, and
   your boxes are used from then on.
   Undo and Redo (Ctrl+Z, Ctrl+Y) take back or redo any change: a move, a resize, a box added or deleted, "This page
   has none", and putting back the program's boxes. With a mouse, drag a box to move it, or by an edge or corner to
   resize it, and "Draw a new box" by dragging on the page. On a phone the buttons are in a bar fixed to the bottom of
   the screen (rarely used ones under "More", the help under "?"). A tap chooses a box; the chosen box shows big
   handles to resize it and its own red × to delete it, and one finger on it moves it. "Add box" puts a new box in the
   middle of what is on the screen, to be dragged into place. One finger anywhere else scrolls, two fingers zoom.
   An area file (`"mode": "file"`) may also give a region a shape, `{"box": [l, t, r, b], "poly": [[x, y], ...]}` in page
   pixels: everything outside the shape is made white before lines are found and read.
3. **Lines and OCR.** Each area is cut into lines, and every engine reads every line. Only new lines are read again.
   Where a print is set so tight that the letters of one line reach the next, the lines are cut at the distance at
   which the rows of ink repeat.
4. **The text.** One printing gives the order of the text (the "anchor"). The other printings are found in it word by
   word. One printing is the text (the "base"), and the others correct it and fill its gaps. A printing can also be set
   to vote only, without its pictures ever being shown.
   - Each reader is checked against the places where nearly all of them agree. That shows how far its own confidence
     can be trusted, which letters it mixes up, and how often it leaves a word out.
   - Where the vote is not sure, a language model scores how well each reading fits its sentence.
   - Where all the base printing's readers agree on a different form of the same word, that reading is kept as
     another version of the text, not as a fault.
5. **Notes in smaller letters.** A gloss or an editor's addition printed in smaller letters inside the text (a הג"ה,
   a bracketed source reference) stays in the text at its place but is marked as a note. The program measures every
   word's letters against its page's and lists the runs of smaller letters in `notes_found.tsv`, for a person (or a
   program of your own) to check. The notes themselves are given in a notes file: each note is one or more parts,
   each from a word to a word, given by a point in each on the base printing's page, so a note keeps its place when
   the text is made again. In `text.txt` a note is between `<small>` and `</small>` (the form Sefaria uses for the
   Rema's הגה); a note printed in pieces (a gloss beside the text that goes on in the next column) is given whole at
   its first part. The review page shows notes smaller and in blue.
6. **Review.** `review/review.html` shows each word in doubt with close-ups from each printing, the program's
   choices, and the text around it. Keys: 1-4 choose, Enter accept, T type, Delete no word. The page can download
   itself as a zip to work offline. Your answers come back with `apply` and are used on the next run, and each
   answered line is saved as a training pair (`learning/line_pairs`: a line picture and its text).

## Install

```
pip install -e .            # numpy, pillow, opencv, pypdfium2, rapidfuzz
pip install -e .[test] && pytest
```

Each OCR engine runs in its own Python, so their libraries never clash. The project file says which Python runs
which engine.

## The engines and models (none is included here)

| Engine | What you need | Licence |
|---|---|---|
| Tesseract 5 | [tesseract-ocr](https://github.com/tesseract-ocr/tesseract) and a Hebrew model, e.g. `heb` from [tessdata_best](https://github.com/tesseract-ocr/tessdata_best); `pip install pytesseract` in its Python | Apache-2.0 |
| Tesseract, Rashi script | Dicta's **DictaRashi** model: get it [from Dicta](https://github.com/Dicta-Israel-Center-for-Text-Analysis/dicta_ocr), under Dicta's own terms (CC BY-NC 4.0; Dicta gives a free licence for commercial use on request). It is not included or redistributed here. | Dicta's terms |
| Kraken | [Kraken](https://github.com/mittagessen/kraken) 7 (`pip install kraken`) and a recognition model that reads Hebrew. We use "PP-OCRv6 (medium) multilingual handwritten and printed text recognition model" by Benjamin Kiessling (ALMAnaCH, Inria Paris): `medium.safetensors` from [Zenodo record 21788410](https://zenodo.org/records/21788410); 44 languages in 10 scripts, Hebrew among them. | Kraken and that model: Apache-2.0 |
| Paddle | [paddleocr-hebrew](https://github.com/RivoksLab/paddleocr-hebrew) (`pip install paddleocr-hebrew`) and its line recognizer models | Apache-2.0 (fine-tuned from PaddleOCR, Apache-2.0) |
| The sentence | A BERT-like masked language model, run with `torch` and `transformers`. For rabbinic Hebrew, Dicta's [BEREL 3.0](https://huggingface.co/dicta-il/BEREL_3.0) works well. | BEREL: Apache-2.0 |

An optional word list (`"word_list"`: a JSON file of `{word: count}`) lets a real word win a tie against a non-word.

## A project file

Everything about one book is in its project file, not in the code. See `examples/project.json`:

- `printings`: each one has `pdf` + `pages`, or `images` (a folder). Each also has:
  - `engines`
  - `areas`: `heading`, `match`, `file` or `manual` (`file`: boxes found by a program of your own for a layout this
    one does not find, in reading order; with `"columns": false` they are used as they are)
  - `role`: `anchor`, `base`, `fill` or `vote`
  - optionally `text_layer` (the PDF's own text is one more reader)
  - optionally `show_pictures: false` (its pictures never go into the review package)
  - optionally `only_votes: true` on the anchor (it gives the order only; where the base has nothing, the words come
    from the fill printings, and a place where the anchor's readers clearly read another word goes to the review)
- `engines`: the Python and model of each engine family (`tess`, `kraken`, `paddle`).
- `context`: the Python and model folder of the language model. Leave it out to decide by the vote alone.
- `notes`: `{"file": "notes.json"}`, the notes in smaller letters (above):
  `{"notes": [{"kind": "gloss", "parts": [{"from": [page id, x, y], "to": [page id, x, y]}, ...]}]}`;
  optionally `"smaller"` (default 0.88): below what share of the page's usual letter height a line is listed in
  `notes_found.tsv`.
- `decide`: how sure the program must be before it decides without the sentence (`sure`), and below what a word is
  listed for review (`flag`, and `flag_sentence` where the sentence decided).

## Running it

```
python -m hebrew_ocr_review run    project.json   # everything
python -m hebrew_ocr_review areas  project.json   # then open editor.html, change boxes, Save, and run again
python -m hebrew_ocr_review ocr    project.json
python -m hebrew_ocr_review text   project.json   # -> text.txt, doubts.tsv, doubts_to_check.txt, work/words.json
python -m hebrew_ocr_review review project.json   # -> review/review.html
python -m hebrew_ocr_review apply  project.json [answers.json]   # then "text" again
python -m hebrew_ocr_review notes  project.json   # after changing the notes file: text.txt and words.json again
```

On a website, the same review page can send its answers to an address instead of downloading them
(`window.REVIEW_API`).

## Licence

GPL-3.0-or-later (`LICENSE`). The engines and models keep their own licences (above).
