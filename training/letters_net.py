"""Rashi letters or square ones?  A small net that tells the two apart in the picture of a line, to find lines of another
commentary that got into a text (or to send each line to the reader that suits it: that choice is not made for you here).

  python letters_net.py score LINES_FOLDER [--model letters_net.pt] > scores.json      {line: 0 square ... 1 Rashi letters}
  python letters_net.py teach RASHI_FOLDER SQUARE_FOLDER --out my_net.pt               (folders of line pictures, .png)

letters_net.pt was taught on lines of the Vilna Shas (Rashi letters: Hagahos HaBach; square: Shitah Mekubetzes).  On lines
it had not seen it called 97-98 of 100 Rashi lines Rashi, and about 1 in 100 square lines too.  Very short lines, and lines
that mix the two, are less sure: look at the lines beside them.  Needs torch, numpy and pillow; no graphics card to score."""
import argparse, json, random, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
H, WD = 40, 200; Image.MAX_IMAGE_PIXELS = None


def picture(f):
    """the line's ink, cut close and made 40 dots high; None when there is hardly anything on it"""
    im = Image.open(f).convert("L"); k = max(1, im.height // 40); im = im.reduce(k) if k > 1 else im
    a = np.asarray(im, dtype=np.float32); lo, hi = np.percentile(a, 3), np.percentile(a, 80); a = np.clip((a - lo) / max(hi - lo, 20), 0, 1) < .5
    r = np.where(a.sum(1) > .03 * a.shape[1])[0]; c = np.where(a.sum(0) > 0)[0]
    if len(r) < 8 or len(c) < 20: return None
    a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]; w = max(24, int(a.shape[1] * H / a.shape[0]))
    return np.asarray(Image.fromarray((a * 255).astype("uint8")).resize((min(w, 3000), H)), dtype=np.uint8)


def window(p, x=None):
    if p.shape[1] < WD: q = np.zeros((H, WD), np.uint8); q[:, :p.shape[1]] = p; return q
    x = random.randrange(p.shape[1] - WD + 1) if x is None else x; return p[:, x:x + WD]


def net():
    c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(c(1, 24), c(24, 48), c(48, 96), nn.AdaptiveAvgPool2d((2, 1)), nn.Flatten(), nn.Dropout(.3), nn.Linear(192, 1))


def teach(rashi, square, steps=1500, dev="cpu"):
    N = net().to(dev).train(); o = torch.optim.AdamW(N.parameters(), 2e-3); y = torch.tensor([1.] * 48 + [0.] * 48).to(dev)
    for _ in range(steps):
        x = torch.from_numpy(np.stack([window(random.choice(rashi)) for _ in range(48)] + [window(random.choice(square)) for _ in range(48)])).to(dev).float()[:, None] / 255
        x = (x * (.7 + .6 * torch.rand(96, 1, 1, 1).to(dev))).clamp(0, 1); l = nn.functional.binary_cross_entropy_with_logits(N(x)[:, 0], y); o.zero_grad(); l.backward(); o.step()
    return N.eval()


@torch.no_grad()
def score(N, pictures, dev="cpu"):
    b, ix = [], []
    for i, p in enumerate(pictures):
        for x in (range(0, max(1, min(p.shape[1], 1400) - WD + 1), WD) if p.shape[1] > WD else [0]): b.append(window(p, x)); ix.append(i)
    if not b: return []
    v = torch.cat([torch.sigmoid(N(torch.from_numpy(np.stack(b[i:i + 1024])).to(dev).float()[:, None] / 255)[:, 0]) for i in range(0, len(b), 1024)]).cpu().numpy()
    s, c = np.zeros(len(pictures)), np.zeros(len(pictures)); np.add.at(s, ix, v); np.add.at(c, ix, 1); return (s / c).tolist()


def folder(d):
    f = sorted(Path(d).glob("*.png"))
    with ThreadPoolExecutor(4) as ex: return {x.stem: p for x, p in zip(f, ex.map(picture, f)) if p is not None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("score"); a.add_argument("lines"); a.add_argument("--model", default=str(Path(__file__).with_name("letters_net.pt")))
    a = sub.add_parser("teach"); a.add_argument("rashi"); a.add_argument("square"); a.add_argument("--out", required=True); a.add_argument("--steps", type=int, default=1500)
    a = ap.parse_args(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.do == "score":
        N = net(); N.load_state_dict(torch.load(a.model, map_location="cpu", weights_only=True)); N.to(dev).eval(); P = folder(a.lines)
        json.dump({k: round(v, 3) for k, v in zip(P, score(N, list(P.values()), dev))}, sys.stdout, ensure_ascii=False, indent=0)
    else:
        random.seed(1); torch.manual_seed(1); R, Q = list(folder(a.rashi).values()), list(folder(a.square).values())      # (a tenth of each is kept aside to test)
        random.shuffle(R); random.shuffle(Q); r, q = max(1, len(R) // 10), max(1, len(Q) // 10); N = teach(R[r:], Q[q:], a.steps, dev)
        print("not taught: Rashi lines called Rashi %.1f%%, square lines called Rashi %.1f%%" % (100 * np.mean(np.array(score(N, R[:r], dev)) > .5), 100 * np.mean(np.array(score(N, Q[:q], dev)) > .5)))
        torch.save(N.cpu().state_dict(), a.out)
