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
    pieces = {}

    def cut(text):
        if text not in pieces:
            pieces[text] = tok(text, add_special_tokens=False)["input_ids"] if text else []
        return pieces[text]
    asks = {}            # {(the sentence with one piece hidden, its place): {the right piece: [(item id, candidate)]}}
    npieces, scores, n = {}, {}, 0
    for it in items:
        left, right = cut(" ".join(it["left"]))[-200:], cut(" ".join(it["right"]))[:200]
        for c in it["cands"]:
            mid = cut(c)
            ids = [tok.cls_token_id] + left + mid + right + [tok.sep_token_id]
            npieces[(it["id"], c)] = max(1, len(mid))
            for k, piece in enumerate(mid):
                p = 1 + len(left) + k
                # (readings that differ only in the hidden piece ask the model the same question: asked once)
                asks.setdefault((tuple(ids[:p] + [tok.mask_token_id] + ids[p + 1:]), p), {}) \
                    .setdefault(piece, []).append((it["id"], c))
                n += 1
    jobs = sorted(asks, key=lambda j: len(j[0]))        # (like lengths together: little padding to work through)
    B = 64
    with torch.inference_mode():
        for b in range(0, len(jobs), B):
            batch = jobs[b:b + B]
            L = max(len(x) for x, _ in batch)
            ids = torch.tensor([list(x) + [tok.pad_token_id] * (L - len(x)) for x, _ in batch])
            att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x, _ in batch])
            # (the word-guessing layer only at the hidden place: the whole vocabulary at every place is too big)
            hid = getattr(model, model.base_model_prefix)(input_ids=ids.to(dev), attention_mask=att.to(dev))[0]
            at = hid[torch.arange(len(batch)), torch.tensor([p for _, p in batch])]
            lp = torch.log_softmax(model.cls(at).float(), -1)
            want = [(r, piece, who) for r, j in enumerate(batch) for piece, who in asks[j].items()]
            got = lp[torch.tensor([w[0] for w in want]), torch.tensor([w[1] for w in want])].tolist()
            for (_, _, who), v in zip(want, got):
                for w in who:
                    scores[w] = scores.get(w, 0.0) + v
    res = {}
    for (iid, c), s in scores.items():
        res.setdefault(iid, {})[c] = s / math.sqrt(npieces[(iid, c)])
    for it in items:                      # (a candidate with no pieces, e.g. empty: very unlikely)
        for c in it["cands"]:
            res.setdefault(it["id"], {}).setdefault(c, -50.0)
    Path(out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(len(items), "places,", n, "pieces,", len(jobs), "questions scored on", dev)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
