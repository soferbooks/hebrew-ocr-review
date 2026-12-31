"""Run one OCR engine over line pictures, in the Python that has that engine installed:

    python engines.py <engine> <list.json> <out.json> <settings as JSON>

list.json: [[key, picture path], ...]; out.json: {key: text}, added to (keys already in it are skipped).  The
program gives it only pictures not in its cache (ocr.py), keyed by the picture's mark.  Beside it, out.conf.json: {line id: [[word, confidence 0-1,
(Tesseract) [x0, y0, x1, y1] in the line picture], ...]}: the engine's own confidence in each word (Tesseract's word
confidence; Kraken's letters' confidences, the lowest in the word); Paddle gives none.

engines (settings from the project file's "engines"):
  tess:<model>[:sharp]  Tesseract 5, one line (--psm 13); settings: tessdata, tesseract; ':sharp' reads the picture
                        after an unsharp mask
  kraken[:<name>]       a Kraken recognition model; settings: model (a .safetensors / .mlmodel file); a second
                        model beside it: kraken:<name>, its file in settings models: {name: file}
  paddle                the paddleocr-hebrew line recognizer; settings: model (its folder)
This file uses only the standard library at the top, so any of the engines' Pythons can run it.
"""
import json
import os
import sys
import tempfile

# The version of how each engine family reads a line here.  Raise it only when a change below would read the same
# picture differently (another config, another preprocessing): the cache of readings is kept by it, so any other
# change to the program keeps every reading.
SLIVER = 6             # (dots: a line picture lower or narrower than this has nothing to read)
READS = {'tess': 1, 'kraken': 1, 'paddle': 1}


def batches(sizes, most=64, room=20000):
    """Lines in order, cut into runs of up to ``most``: fewer together the longer they are (a reader's memory grows with
    the square of a line's length for its height: a line across the whole page takes that of ten in a column)."""
    out, now, longest = [], [], 0
    for k, (w, h) in enumerate(sizes):
        n = max(longest, w / max(1, h))
        if now and (len(now) >= most or (len(now) + 1) * n * n > room):
            out.append(now)
            now, n = [], w / max(1, h)
        now.append(k)
        longest = n
    return out + [now] if now else out


def main():
    eng, lst, out, cfg = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
    items = json.load(open(lst, encoding='utf8'))
    done = json.load(open(out, encoding='utf8')) if os.path.exists(out) else {}
    cout = out[:-5] + '.conf.json'
    confs = json.load(open(cout, encoding='utf8')) if os.path.exists(cout) else {}
    has_conf = eng != 'paddle'
    todo = [(i, p) for i, p in items if i not in done or (has_conf and i not in confs)]
    if not todo:
        print(eng, 'nothing new')
        return
    from PIL import Image, ImageFilter
    # a sliver of a few dots holds no letter; made tall enough to read, it would be wider than any memory holds
    slivers = [i for i, p in todo if min(Image.open(p).size) < SLIVER]
    if slivers:
        for i in slivers:
            done[i] = ''
            if has_conf:
                confs[i] = []
        todo = [(i, p) for i, p in todo if i not in set(slivers)]
    if eng.startswith('tess:'):
        os.environ['OMP_THREAD_LIMIT'] = '1'
        import pytesseract
        from concurrent.futures import ThreadPoolExecutor
        pytesseract.pytesseract.tesseract_cmd = cfg.get('tesseract', 'tesseract')
        parts = eng.split(':')
        model, sharp = parts[1], 'sharp' in parts[2:]
        os.environ['TESSDATA_PREFIX'] = cfg['tessdata']

        def words(d, page=None):
            return [(t, max(0.0, float(c)) / 100, [l, tp, l + w, tp + h])
                    for t, c, l, tp, w, h, n in zip(d['text'], d['conf'], d['left'], d['top'], d['width'], d['height'],
                                                    d['page_num'])
                    if t.strip() and page in (None, n)]

        def read(im):
            return pytesseract.image_to_data(im, lang=model, config='--oem 1 --psm 13',
                                             output_type=pytesseract.Output.DICT)

        def go(part):
            """Several lines in one start of Tesseract (loading its model takes longer than reading a line)."""
            with tempfile.TemporaryDirectory() as tmp:
                names = []
                for k, (_, p) in enumerate(part):
                    if sharp:
                        im = Image.open(p).filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=2))
                        p = os.path.join(tmp, f'{k}.png')
                        im.save(p)
                    names.append(os.path.abspath(p))
                lst = os.path.join(tmp, 'lines.txt')
                with open(lst, 'w', encoding='utf8') as fh:
                    fh.write('\n'.join(names) + '\n')
                try:
                    d = read(lst)
                except pytesseract.TesseractError:
                    d = None
                if d and sum(v == 1 for v in d['level']) == len(part):
                    return [words(d, k + 1) for k in range(len(part))]
                return [words(read(Image.open(p))) for p in names]      # (a picture it can't open: one by one, to say which)
        threads = cfg.get('threads', os.cpu_count() or 4)
        each = max(1, min(50, -(-len(todo) // threads)))
        with ThreadPoolExecutor(threads) as ex:
            wres = [ws for part in ex.map(go, [todo[k:k + each] for k in range(0, len(todo), each)]) for ws in part]
        res = [' '.join(w[0] for w in ws) for ws in wres]
    elif eng.split(':')[0] == 'kraken':
        import gc

        import torch
        from kraken.tasks import RecognitionTaskModel
        from kraken.configs import RecognitionInferenceConfig
        from kraken.containers import Segmentation, BBoxLine
        torch.set_num_threads(6)
        model = RecognitionTaskModel.load_model(cfg['model'])
        gpu = torch.cuda.is_available()
        setup = lambda gpu: model.resolve_config(RecognitionInferenceConfig(   # noqa: E731
            bidi_reordering='R', num_line_workers=0, accelerator='gpu' if gpu else 'auto', device=1 if gpu else 'auto'))
        weights, cfg = cfg['model'], setup(gpu)

        def read(im, seg):
            """One line; when the graphics card is full its memory is emptied and the line read again, then on the
            processor: one long line, or another program on the card, must not cost the whole reading."""
            nonlocal model
            for again in range(3 if gpu else 1):
                try:
                    if again < 2:
                        return list(model.predict(im=im, segmentation=seg, config=cfg))
                    slow = RecognitionTaskModel.load_model(weights)
                    return list(slow.predict(im=im, segmentation=seg, config=slow.resolve_config(
                        RecognitionInferenceConfig(bidi_reordering='R', num_line_workers=0, accelerator='cpu', device=1))))
                except torch.cuda.OutOfMemoryError:
                    pass
                model = None
                gc.collect()
                torch.cuda.empty_cache()
                model = RecognitionTaskModel.load_model(weights)
            raise RuntimeError('a line could not be read')
        res, wres = [], []
        for i, p in todo:
            im = Image.open(p).convert('RGB')
            seg = Segmentation(type='bbox', text_direction='horizontal-tb', imagename='x', script_detection=False,
                               lines=[BBoxLine(id='l', bbox=(0, 0, im.width, im.height))])
            recs = read(im, seg)
            res.append(' '.join(r.prediction for r in recs))
            ws = []
            for r in recs:
                cur, cc = '', []
                for ch, c in zip(r.prediction, list(r.confidences) + [1.0] * len(r.prediction)):
                    if ch.isspace():
                        if cur:
                            ws.append((cur, min(cc)))
                        cur, cc = '', []
                    else:
                        cur += ch
                        cc.append(float(c))
                if cur:
                    ws.append((cur, min(cc)))
            wres.append(ws)
    elif eng == 'paddle':
        import gc

        import cv2
        from paddleocr_hebrew import HebrewOCR
        o, res = HebrewOCR.line(cfg['model']), []
        for part in batches([Image.open(p).size for _, p in todo]):
            crops = [cv2.cvtColor(cv2.imread(todo[k][1], 0), cv2.COLOR_GRAY2BGR) for k in part]
            try:
                got = o.rec.rec_crops(crops, mode='cascade')
            except Exception:                       # (out of memory: begun afresh below, when the failure is let go of)
                got = None
            if got is None:
                o = None
                gc.collect()
                o, got = HebrewOCR.line(cfg['model']), []
                for c in crops:
                    got += o.rec.rec_crops([c], mode='cascade')
            res += got
    else:
        raise SystemExit('unknown engine ' + eng)
    for (i, _), t in zip(todo, res):
        done[i] = t
    json.dump(done, open(out, 'w', encoding='utf8'), ensure_ascii=False)
    if has_conf:
        for (i, _), ws in zip(todo, wres):
            confs[i] = [[w[0], round(w[1], 3)] + ([w[2]] if len(w) > 2 else []) for w in ws]
        json.dump(confs, open(cout, 'w', encoding='utf8'), ensure_ascii=False)
    print(eng, len(todo), 'lines read')


if __name__ == '__main__':
    main()
