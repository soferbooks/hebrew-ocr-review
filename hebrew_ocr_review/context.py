"""How well each reading of a doubtful word fits its sentence, by a masked language model (BERT-like; for rabbinic
Hebrew Dicta's BEREL works well).  Runs in the Python that has torch and transformers:

    python context.py <model folder> <in.json> <out.json>

in.json: [{"id", "left": [words], "right": [words], "cands": [words]}]; out.json: {id: {candidate: score}}: the
candidate's pseudo-log-likelihood (each of its word-pieces hidden in turn, the log of the chance the model gives the
right piece, summed: Salazar et al., 2020), divided by the square root of the number of pieces so a longer word is
not punished much for its length.
"""
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, BertForMaskedLM


def main(model_dir, inp, out):
    items = json.loads(Path(inp).read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = BertForMaskedLM.from_pretrained(str(model_dir)).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev)
    jobs = []            # (item id, candidate, input ids, position to hide)
    npieces = {}
    for it in items:
        for c in it["cands"]:
            left = tok(" ".join(it["left"]), add_special_tokens=False)["input_ids"] if it["left"] else []
            mid = tok(c, add_special_tokens=False)["input_ids"]
            right = tok(" ".join(it["right"]), add_special_tokens=False)["input_ids"] if it["right"] else []
            left, right = left[-200:], right[:200]
            ids = [tok.cls_token_id] + left + mid + [tok.sep_token_id] if not right else \
                [tok.cls_token_id] + left + mid + right + [tok.sep_token_id]
            start = 1 + len(left)
            npieces[(it["id"], c)] = max(1, len(mid))
            for k in range(len(mid)):
                jobs.append((it["id"], c, ids, start + k))
    scores = {}
    B = 64
    with torch.no_grad():
        for b in range(0, len(jobs), B):
            batch = jobs[b:b + B]
            L = max(len(j[2]) for j in batch)
            ids = torch.full((len(batch), L), tok.pad_token_id)
            att = torch.zeros((len(batch), L), dtype=torch.long)
            truth = []
            for r, (_, _, x, p) in enumerate(batch):
                ids[r, :len(x)] = torch.tensor(x)
                att[r, :len(x)] = 1
                truth.append(x[p])
                ids[r, p] = tok.mask_token_id
            # (the word-guessing layer only at the hidden place: the whole vocabulary at every place is too big)
            hid = getattr(model, model.base_model_prefix)(input_ids=ids.to(dev), attention_mask=att.to(dev))[0]
            at = hid[torch.arange(len(batch)), torch.tensor([j[3] for j in batch])]
            lp = torch.log_softmax(model.cls(at).float(), -1)
            for r, (iid, c, x, p) in enumerate(batch):
                scores[(iid, c)] = scores.get((iid, c), 0.0) + float(lp[r, truth[r]])
    res = {}
    for (iid, c), s in scores.items():
        res.setdefault(iid, {})[c] = s / math.sqrt(npieces[(iid, c)])
    for it in items:                      # (a candidate with no pieces, e.g. empty: very unlikely)
        for c in it["cands"]:
            res.setdefault(it["id"], {}).setdefault(c, -50.0)
    Path(out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(len(items), "places,", len(jobs), "pieces scored on", dev)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
