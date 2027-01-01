# hebrew-ocr-review

Read a Hebrew text, such as a commentary printed in a page's margins, from page pictures. Several OCR engines read
it, and so can several printings of it. The program chooses every word by a vote that learns each reader's strong
and weak points, and by how well each reading fits its sentence. A person then checks only the words still in doubt,
on a review page that also works offline and on a phone.

## What it does

1. **Page pictures.** A PDF's pages are rendered, or a folder of photos is read in. A page that leans, or lies curved
   under the camera, is made straight before anything else (`"straighten": false` in a printing turns it off); a page
   that is straight already is left as it is. On 14 leaning pages of small type, with the same boxes, 13 were read as
   well or better: words found beside the same neighbour in another copy went from 644 to 710.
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
3. **Lines and OCR.** Each area is cut into lines, and every engine reads every line. After a change only what changed
   is done again:
   - A page whose picture and boxes are as they were is not even opened; a box as it was keeps its lines.
   - A box made **smaller** keeps the lines it had whose middle is still inside it and drops the rest; nothing is read.
     Only a line whose letters the new side edge cuts through is read again, as the cut line.
   - A box **moved** or made **larger** keeps its lines and reads only what is new: a line in the new strip, or a line
     made wider by it.
   - A box **deleted**: its lines drop. A box **added**: only its lines are read.
   - Lines the cutting left wrong are mended (and only they are read again): two lines cut as one (a line much taller
     than the page's usual line - a paragraph's short last line touching the full line under it, where the reader
     read only one: cut where either half of the line is white); a line in pieces (two lines of one area on one row,
     as when a box made wider added a line's last letters as a line of their own: one line); a line cut by its
     area's top or bottom edge (half a line, read as nonsense: made whole, as far as its own letters go); a line
     left unread as "larger letters" that is a usual line with a bold heading word or brackets reaching higher (up
     to twice the usual height: read), or a heading over a usual line, or two lines touching with no white row
     between them (cut at the rows of least ink, each read).
   - A line that is only the commentary's own heading ("תוספות שאנץ", "(המשך)" after it: the page's running head;
     `heading` in `layout_rules`) is no text, in any printing. A chapter number closing a bracket ("(ישעיה יח)")
     is a word, not a cross-reference mark, also when a reader joined it to the next word ("יח)וקץ"). Words only the
     base printing has, on lines cut from touching lines, are left out as scraps of the next line's letters - unless
     they are three words or more (a line of its own the anchor lacks), or a word most of the base's readers read
     alike: both kept. A word only the base has that is the anchor's word beside it, or a letter off, is one word read
     twice and left out. A bracketed word joined to the next ("[אבגד]הוז") is two words. An answer taking out one of
     two copies of a word, where the other copy is gone, puts back the word the answer beside it kept.
   - A word set letter-spaced to fill a justified line ("ש ע ר") is read as one-letter words: two or more one-letter
     words in a row are joined into one word in every reader before the vote, so it is not doubled or split.
   - Every reading is kept in `work/ocr_cache` by the line's picture (its pixels), the engine and the model's contents.
     A line with the same picture is never read again by the same engine and model, whichever run, box or page it
     comes from (a box deleted and drawn again, a page made again the same). A change to the program keeps the cache;
     a new model, or a change to how an engine reads (`READS` in `engines.py`), reads again. To read everything again
     after updating an engine's library, add any setting to it in the project file, e.g. `"version": 2`.
   - The text, the notes and the review package are then made again from the cache. On Ruach Chaim (166 pages, about
     12,000 lines, two printings, three engines), with one box made smaller, one moved, one added and one deleted, the
     `ocr` step read 31 lines with each engine and took 39 seconds; the text, the notes and the review package
     took about 1 minute 50 more (the review package's pictures are most of it). With nothing changed, `ocr` takes
     2 seconds.
   The `ocr` step says how many lines were kept, cut, made wider, new and dropped, and for each engine how many lines
   it read and how many came from the cache (also `work/ocr/last_reads.json`).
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
   - However sure the vote or the sentence, a word is put in doubt for a person when a printing that read the place
     has none of its readers reading the chosen word while two of them agree on another (or one reads it with a
     look-alike letter), and when a letter or two only one printing has stands as a word of its own.
   With `layout_rules`, the printer's footnotes at a page's foot ("א)" ...) are kept out of the commentary's areas
   and read as their own text: `footnotes.json` (each note's page, mark, text, and where its mark stands in the text
   above); the marks are taken out of the commentary's words. A footnote is a line starting with a mark like "א)"
   under a text; a row at the foot with no mark is the text above it, never a note. Notes are looked for in the
   page's lower third, and higher up under a printed rule (a column ending at the middle of the page, its notes
   under it); a note's lines go on down within the column's own width (a justified line's last word set far apart,
   a full line under a short first one, are in it). Each block of notes records the
   text it stands under (the commentary, the main text, or another text such as the ראב"ד); those under the
   commentary and the main text are read with the full OCR vote by `python -m hebrew_ocr_review footnotes
   project.json` (a project of their own in `footnotes/`).
   A word is also put in doubt when the printings disagree and the vote went against a printing's own confident
   reading (letters lost, a real word, or two printings agreeing on it), when one printing has words the other read
   past on the same lines, and when a number like "כ'" read in one printing only has readers that differ.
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
   itself as a zip to work offline. "Full screen & zoom" shows the whole page with its areas, to zoom into (mouse
   wheel, the buttons, or two fingers on a phone or tablet) and move around by dragging. Beside the choices is a box
   for **a note on this word** (under them on a phone; a comment, not the word: saved with the answer as `"comment"`,
   or as an entry with `"answer": null` when the word has no answer), and under the whole page one for **a note on
   this page**. An answer typed in Latin letters is
   taken as a comment too, never as a word (`apply` keeps it as the word's `"comment"`; all are listed in
   `word_comments.txt`). An answer of several words ("כל בשר") stays several words, but a word it shares with the
   word beside it is not written twice. Each page has a box for a note ("a line is missing here", "wrong area"); the notes are saved with the answers, and `apply` keeps them
   (`page_comments`, a list of `{page, text, when}`, in `review_decisions.json` - and in the POST to a website's
   `REVIEW_API` beside `answers` and `regions` - and listed in `page_comments.txt`). Your answers come back with `apply` and are used on the next run, and each
   answered line is saved as a training pair (`learning/line_pairs`: a line picture and its text).

## Checks on the finished text (`recheck.py`)

The number of doubtful words does not show what is **missing**. These checks need no other copy of the work:

- **Every row is read a second time** by another reader, and the two are compared both ways. A word only the second
  reading has was lost; a run of words only ours has is a slip, or two rows mixed.
- **Rows too tall or too wide** for their words: the box holds two rows, or runs into the next column.
- **Comment letters that do not run on** (א] ב] ג]): a misread letter between two right ones is mended, and a jump
  points to a lost comment.
- **Catchwords and running heads** left in the text, and rules or ornaments read as letters.

They only list places; nothing is changed.

## Extra checks on the words in doubt (`decide.py`)

- **Mixed choices**: the readings are aligned character by character, and the choices also offer the words made of
  their pieces (readers say "ר" and "[ד]": "[ר]" and "ד" are offered too), at most four.
- **The library's phrases** (`"phrase_library": [folders of Sefaria-export texts]`): a reading found five times or more
  beside its neighbours, where no other reading is ever found, is taken.
- **Note letters run in order**: a doubtful bracketed letter is the one after the note letter before it.
- **The good readers agree** (`"settle_when_agree": ["tess:X", "kraken", "kraken:own"]`, three or more readers known to
  read this print well): a doubt that is only a poorer reader against all of them is settled; so is one where all but one
  of them and another printing agree. Check a sample by eye before you turn it on for a print.
- **Learned fixes** (`"fix_table": "learned_fixes.json"`): what people corrected, per reader, counted into what the vote
  knows of each reader. Make the table: `python -m hebrew_ocr_review.decide <answers folder> <out.json> <project.json> ...`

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

**The text's own patterns** (`patterns.py`; `"word_forms"`: a JSON file of `{form: count}`, made once from the texts
listed in `"word_forms_from"` - folders of the same kind of text, e.g. the Mishnah, Rashi and Tosafos - and counted
with the book's own sure words; `"word_forms_least"`, default 3). Before a person is asked, each word in doubt is
looked at again: a reading that opens a reference in brackets ("(דף", "(שם", "(ויקרא", a masechta), a number after a
reference or closing a bracket ("נג:)"), or a word or abbreviation found that often in the forms is a word; any other
reading is no word, and so is a rare form a letter away from a very common one ("שס" beside "שם"). Where the words
after close a bracket nothing before opened, only readings that open one fit. When one word is left, read by two
readers or more, it is decided ("settled by the text's own patterns"); a word only one printing has is still left to a
person (whether it is there at all is the question). A person is offered only the words among the readings, and
"other" to type one.

## A project file

Everything about one book is in its project file, not in the code. See `examples/project.json`:

- `printings`: each one has `pdf` + `pages`, or `images` (a folder). Each also has:
  - `engines`
  - `areas`: `parts`, `heading`, `match`, `file` or `manual` (`parts`: you show one page, see below; `file`: boxes found by a program of your own for a layout this
    one does not find, in reading order; with `"columns": false` they are used as they are). Optionally
    `"snap_lines": true`: "snap boxes to whole lines". A box drawn a little short is grown at its top and bottom to
    take in whole lines (at most one line up and two down), and its sides move out where they cut the ends of its
    lines. It stops at a printed rule or ornament, a heading or larger letters, a blank, a catchword, a line that runs
    out of its column, the page's edge, and any box in `"snap_stops"` (a file `{page id: [[l, t, r, b], ...]}`, e.g.
    another text's blocks). Boxes that then overlap are parted at the white gap between their lines, so no line is read
    twice. Boxes you drew yourself are only parted. (`snap.py`)
  - optionally `"layout_rules": {"style": "vilna", "heading": ["שאנץ"], "stops": ["עיןמשפט", ...]}` (in a printing,
    or at the top of the project for all): the rules of a page of the Vilna kind (`rules.py`, `layout.py`). The page's
    lines, columns and blocks are found once (its gutters, the long ones each side of the middle, its printed rules and
    headings), and the program's boxes are made again from them: the middle block is always the main text, never read;
    a commentary is one area in each column, found by its heading and running until another text's heading; it may go
    on across the foot and up the other side (read in that order); columns side by side are read each on its own;
    every box is whole lines. Boxes drawn by hand are kept as drawn but checked. A box that breaks a rule is listed in
    `work/layout_flags.json` and shown dashed blue (with the rule's number) in `overview.html`.
  - `role`: `anchor`, `base`, `fill` or `vote`
  - optionally `text_layer` (the PDF's own text is one more reader)
  - optionally `show_pictures: false` (its pictures never go into the review package)
  - optionally `only_votes: true` on the anchor (it gives the order only; where the base has nothing, the words come
    from the fill printings, and a place where the anchor's readers clearly read another word goes to the review)
- `engines`: the Python and model of each engine family (`tess`, `kraken`, `paddle`). A second Kraken model is named under
  `kraken` / `models` (`{"mine": "file.safetensors"}`) and used as the engine `kraken:mine`.
- `context`: the Python and model folder of the language model. Leave it out to decide by the vote alone.
- `reference`: `{"file": "known.txt", "weight": 2.5}`, a known text of the same work (e.g. another edition's
  transcription) as one more vote. It is placed word by word on the text (by runs of three words found once in each,
  and word by word between them); where one of the readers' readings is its word, that reading counts `weight` times
  as much. It never gives a word no reader read, and a stretch it lacks gets nothing from it.
- `keep_marks`: `true` keeps the lettered marks "(א)", "(ב)" in the text (written so), for a work whose marks are its
  structure (glosses lettered on the page, as Hagahos HaBach). Without it they are taken as the page's
  cross-references and left out.
- `notes`: `{"file": "notes.json"}`, the notes in smaller letters (above):
  `{"notes": [{"kind": "gloss", "parts": [{"from": [page id, x, y], "to": [page id, x, y]}, ...]}]}`;
  optionally `"smaller"` (default 0.88): below what share of the page's usual letter height a line is listed in
  `notes_found.tsv`.
- `decide`: how sure the program must be before it decides without the sentence (`sure`), and below what a word is
  listed for review (`flag`, and `flag_sentence` where the sentence decided).

**A known text and the areas** (`knowntext.py`; used by `volunteer --boxes`, for a project with a `"reference"`). The words
the readers chose are placed on the known text, and then: (1) a box with at least 12 placed words, 80% of them the known
text's own, is *confirmed*, and a page whose boxes are all confirmed needs no person (`known_confirmed`); (2) where two
neighbouring words of the reading are 12 or more words apart in the known text and the readers read hardly any word between
them, the page is flagged (`known_missing`: how many words, and a box suggested from the lines around the gap - none of the
known text's words goes into a volunteer package); (3) a page with no box, whose neighbours before and after follow each
other in the known text, is empty of this text and is not offered (`known_empty`). The detail is in
`work/known_text_check.json`. `"known_text_check": false` in the project turns it off.

## Running it

```
python -m hebrew_ocr_review run    project.json   # everything
python -m hebrew_ocr_review areas  project.json   # then open editor.html, change boxes, Save, and run again
python -m hebrew_ocr_review ocr    project.json
python -m hebrew_ocr_review text   project.json   # -> text.txt, doubts.tsv, doubts_to_check.txt, work/words.json
python -m hebrew_ocr_review review project.json   # -> review/review.html
python -m hebrew_ocr_review apply  project.json [answers.json]   # then "text" again
python -m hebrew_ocr_review notes  project.json   # after changing the notes file: text.txt and words.json again
python -m hebrew_ocr_review recheck project.json [second_reading.json]   # what is missing, doubled or out of place
```

On a website, the same review page can send its answers to an address instead of downloading them
(`window.REVIEW_API`).

## Finding one part of the page in any book (`"mode": "parts"`)

Show it once, and it finds the same part on the other pages. It needs `pip install -e ".[parts]"`.

1. In the project file write `"areas": {"mode": "parts"}` and run `areas`. Every page is cut into its blocks of text.
2. Open `work/parts/parts.html`. Click the part you want on one page, and save the file into the project's folder.
   (Or draw its box in `editor.html`.)
3. Run `areas` again. The part is found by its letters, their size, the space between rows, its place on the page and
   the little heading over it (the book's headings are learnt from the book, and looked for on every page).
4. `parts.html` now shows the pages it is least sure of. Put them right, save, and run `areas` again: every page you
   put right teaches it.

How well it does, on 18 volumes of old prints, about 35 pages of each. What it learnt from other sefarim was learnt
without the volume tried; its settings were chosen on these same volumes, so a new one may do a little worse. One page
was shown, and then the pages it asked about were put right:

| Pages | Pages shown | The part's letters found | Of what it took, strange letters |
|---|---|---|---|
| Plain ones, with one to three texts (5 volumes) | 1 | 100% | under 1% |
| Several commentaries with borders between them (6 volumes) | 1 | 60-100% | 2-25% |
| The same | 6 | 90-100% | 2-4% |
| Crowded ones: a Gemara's margins, the Rambam's or the Mishnah's page (7 volumes) | 1 | 15-86%, on average 54% | 8-35% |
| The same | 6 | 25-93%, on average 70% | 8-36%, on average 20% |

### Crowded pages: by the words too

On a crowded page several texts are set in the same letters, and only their words tell them apart. If you have the
other texts of the page (the Gemara, Rashi, Tosafos, the Rambam ...), put each as a `.txt` file in one folder:

`"areas": {"mode": "parts", "known_texts": "texts", "reader": "kraken:old-prints"}`

`reader` is one of the project's `engines` (`tess:heb` if left out). Some of the lines are read once, roughly. A block
in a known text's words is ruled out, a block of two texts is parted where the words change, and your part gets straight
outlines with steps where its column turns narrower or wider.

The finished tool on 24-30 pages of each of the seven crowded volumes, begun from one page and put right twice where it
asked:

| The seven crowded volumes, on average | Pages shown | Found | Strange letters |
|---|---|---|---|
| By the looks | 6-7 | 84% | 15% |
| By the words too | 5-7 | 92% | 8% |

By volume, with the words, it found 60-100%, and 2-15% was strange. One page is not enough here, with the words or
without: in some volumes it then found almost nothing. In two volumes the right answers were themselves made partly by
program. A volume whose neighbours you do not have as text goes by the looks alone.

So on crowded pages look at every page. It does best where the part has a little heading of its own on each page. Weak
points: two texts side by side in the same letters can come out as one block, which only drawing the box in
`editor.html` parts; and a volume put together from two different scans wants examples from each.

## Taught readers, and choosing between them

Twelve Kraken readers we taught for old Hebrew printings are on the
[releases page](https://github.com/soferbooks/hebrew-ocr-review/releases/tag/readers-1), each with what it was taught for:
worn old prints, the Rashi letters of the Vilna Shas, the smallest notes in its margins, square letters, and single sefarim.
They need Kraken 7. In a project file a reader is `kraken:<name>`, its file under `engines` / `kraken` / `models`.

To see which of them suit your print, put them in a folder, run `ocr` once, and then

```
python -m hebrew_ocr_review readers project.json FOLDER          (--put adds the best, three at most, to the project file)
```

Every reader reads the same 40 lines of your book, and the program puts them in order by how near each is to what the
readers together make of the lines, and how sure it is. Nobody has to type anything. On lines of 15 books that no reader
was taught, whose words we knew, the best reader was the first or second it named every time; its first choice had 0.6 wrong
letters in 100, the truly best reader 0.5, and the model they were all taught from 3.4. It chooses for a whole printing,
not line by line, and it can only choose among the readers you give it. Without a guess, start with `old-prints`.

## Teaching it a print (`training/`)

Three programs of their own, run by hand; each says at its top how to use it. They need `torch`.

- **`train_reader.py`** teaches a Kraken reader your print from pictures of lines and what they say. Lines are kept aside
  and never taught, and the reader is saved only when it reads those better than before.
- **`boxes_net.py`** learns from pages whose boxes a person checked which part of a page is the commentary, and marks the
  other pages. Look at its marks before using them: it can leave rows out where several works run on side by side.
- **`letters_net.py`** tells Rashi letters from square ones in the picture of a line, with a small model already taught on
  the Vilna Shas (`letters_net.pt`). It finds lines of another commentary that got into a text. It does not choose
  a reader for each line by itself.

## Licence

GPL-3.0-or-later (`LICENSE`). The engines and models keep their own licences (above).
