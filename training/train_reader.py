"""Teach a Kraken line reader (its PP-OCRv6 recogniser, Apache-2.0) your own print: goes on from a model you have.
Needs kraken 7, torch and a graphics card (8 GB is enough with --px 4000).

  python train_reader.py OUT.safetensors --load medium.safetensors --data lines.json [more.json::0.2 ...] --epochs 8 --lr 1e-4

A data file is a list of {"png": a picture of one line, "text": what it says}; "more.json::0.2" takes a fifth of it (mixing
in some older lessons keeps the reader from forgetting other prints).  One line in --hold is kept aside, never taught: after
each half round the model is written only if it reads those better than before, so a round that does not help costs nothing.
A stopped run goes on from where it was."""
import argparse, json, math, os, queue, random, threading, time
import numpy as np, torch
import scipy.ndimage as ndi
from PIL import Image, ImageFilter
import torch.nn.functional as F
from kraken.tasks import RecognitionTaskModel
from kraken.lib import functional_im_transforms as F_t
from concurrent.futures import ThreadPoolExecutor
H, PAD = 96, 16
QUOTES = str.maketrans({"״": '"', "“": '"', "”": '"', "׳": "'", "’": "'", "‘": "'"})


def distance(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1):
            q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]


def label(t):
    t = " ".join("".join(c for c in t.translate(QUOTES) if "א" <= c <= "ת" or c in " \"'.:,()[]-").split())
    return F_t.text_reorder(t, "R")


def picture(p, aug, rnd):
    im = Image.open(p).convert("L")
    if not aug:
        return im
    g = np.asarray(im); h, w = g.shape
    paper = int(np.percentile(g[::3, ::3], 90))
    t, b = rnd.randint(-3, 6), rnd.randint(-3, 6)                        # (less or more of the rows above and below)
    g = np.pad(g[max(0, -t):h - max(0, -b)], ((max(0, t), max(0, b)), (rnd.randint(0, 14), rnd.randint(0, 14))), constant_values=paper)
    if rnd.random() < .35:                                               # thinner or thicker letters
        g = (ndi.grey_erosion if rnd.random() < .5 else ndi.grey_dilation)(g, rnd.choice([(2, 2), (1, 2), (2, 1)]))
    im = Image.fromarray(g); w, h = im.size
    if rnd.random() < .5:                                                # a small slope, a slant, a stretch
        a, s, k = rnd.uniform(-.006, .006), rnd.uniform(-.06, .06), rnd.uniform(.9, 1.1)
        im = im.transform((int(w * k), h), Image.AFFINE, (1 / k, s, -s * h / 2, a, 1, -a * w / 2), Image.BILINEAR, fillcolor=paper)
    w, h = im.size
    if rnd.random() < .35:                                               # a poorer picture
        k = rnd.uniform(.45, .85)
        im = im.resize((max(8, int(w * k)), max(8, int(h * k))), Image.BOX).resize((w, h), Image.BILINEAR)
    if rnd.random() < .3:
        im = im.filter(ImageFilter.GaussianBlur(rnd.uniform(.4, 1.3)))
    f = np.asarray(im).astype(np.float32)
    if rnd.random() < .5:
        f = (f - 128) * rnd.uniform(.55, 1.2) + 128 + rnd.uniform(-35, 25)
    if rnd.random() < .4:
        f = f + np.random.default_rng(rnd.randint(0, 1 << 30)).normal(0, rnd.uniform(2, 14), f.shape)
    if rnd.random() < .2:                                                # black and white, as many scans are
        lo, hi = np.percentile(f, 2), np.percentile(f, 90)
        f = np.where(f < lo + rnd.uniform(.4, .6) * (hi - lo), 0, 255)
    return Image.fromarray(np.clip(f, 0, 255).astype(np.uint8))


def tensor(g, tf):
    return tf(g.convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("--data", nargs="+", required=True), ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4), ap.add_argument("--load", required=True)
    ap.add_argument("--seen", default="")          # lessons the loaded reader was taught already: not used to judge the rounds
    ap.add_argument("--px", type=int, default=16000), ap.add_argument("--min-ratio", type=float, default=.8), ap.add_argument("--hold", type=int, default=50)   # (one line in so many judges the rounds)
    a = ap.parse_args()
    rnd = random.Random(3)
    items, val = [], []
    for d in a.data:
        f, _, share = d.partition("::")
        x = [i for i in json.load(open(f, encoding="utf8")) if i.get("ratio", 1) >= a.min_ratio]
        rnd.shuffle(x)
        x = x[:int(len(x) * float(share))] if share else x
        n = min(300, len(x) // a.hold)
        val += x[:n]; items += x[n:]
    if a.seen:
        old = {i["png"] for i in json.load(open(a.seen, encoding="utf8"))}; first = {i["png"] for i in json.load(open(a.data[0], encoding="utf8"))}
        val = [i for i in val if i["png"] in first and i["png"] not in old]
    print(len(items), "lines to learn from,", len(val), "held aside", flush=True)
    task = RecognitionTaskModel.load_model(a.load); net = task.net
    from kraken.lib.dataset import ImageInputTransforms
    tf = ImageInputTransforms(1, H, 0, 3, (PAD, 0), True)
    codec = net.codec; missing = set("".join(label(i["text"]) for i in items[:20000])) - set(codec.c2l)
    print("letters the model lacks:", missing, flush=True)
    dev = "cuda"; net.to(dev)
    params = [p for p in net.nn.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=.01)
    for i in items + val:
        i["w"] = None
    ex = ThreadPoolExecutor(4)

    def width(i):
        with Image.open(i["png"]) as im:
            return int(im.width * H / im.height) + 2 * PAD
    for i, w in zip(items + val, ex.map(width, items + val)):
        i["w"] = w
    items = [i for i in items if i["w"] < 3400]

    def batches(x, shuffle):
        x = sorted(x, key=lambda i: i["w"] * (rnd.uniform(.9, 1.1) if shuffle else 1))
        out, cur = [], []
        for i in x:
            if cur and (len(cur) + 1) * max(i["w"], cur[-1]["w"]) > a.px:
                out.append(cur); cur = []
            cur.append(i)
        out.append(cur)
        if shuffle:
            rnd.shuffle(out)
        return out

    def load(b, aug):
        ts = [tensor(picture(i["png"], aug, random.Random(rnd.random())), tf) for i in b]
        lens = torch.tensor([t.shape[2] for t in ts]); m = int(math.ceil(lens.max().item() / 64) * 64)
        return torch.stack([F.pad(t, (0, m - t.shape[2])) for t in ts]), lens, [label(i["text"]) for i in b]

    def feed(bs, aug):
        q = []
        it = iter(bs)
        for b in it:
            q.append(ex.submit(load, b, aug))
            if len(q) >= 12:
                yield q.pop(0).result()
        for f in q:
            yield f.result()

    from kraken.configs import RecognitionInferenceConfig
    dec = RecognitionInferenceConfig().decoder

    def check():
        net.eval(); e = n = 0
        with torch.inference_mode():
            for x, lens, ts in feed(batches(val, False), False):
                with torch.autocast("cuda", dtype=torch.float16):
                    lo, ol = net.nn(x.to(dev), lens.to(dev))
                pr = lo.float().squeeze(2).softmax(1)
                for locs, t in zip(dec(pr, ol), ts):
                    s = "".join(c[0] for c in codec.decode(locs))
                    k = lambda z: "".join(c for c in z if "א" <= c <= "ת" or c == " ")
                    e += distance(k(s), k(t)); n += len(k(t))
        return 100 * e / n

    def train_mode():
        net.train()
        for m in net.modules():                                          # (the running averages stay as they were)
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
    best = check(); print("before: %.2f%% wrong letters" % best, flush=True)
    per = len(batches(items, False)); total = int(per * a.epochs); step = 0; t0 = time.time(); run = []
    scaler = torch.amp.GradScaler("cuda"); warm = min(500, total // 10)
    ck = a.out + ".ckpt"                                                  # (every 200 steps: a crash costs that much and no more)
    if os.path.exists(ck):
        c = torch.load(ck, map_location=dev, weights_only=True)
        net.nn.load_state_dict(c["net"]); opt.load_state_dict(c["opt"]); scaler.load_state_dict(c["scaler"])
        step, best = c["step"], (99. if a.seen and not os.path.exists(a.out) else c["best"])
        print("goes on from step", step, flush=True)
    train_mode()
    while step < total:
        for x, lens, ts in feed(batches(items, True), True):
            lr = a.lr * min((step + 1) / warm, .5 * (1 + math.cos(math.pi * step / total)) + .01)
            for g in opt.param_groups:
                g["lr"] = lr
            enc = [codec.encode(t) for t in ts]
            with torch.autocast("cuda", dtype=torch.float16):
                lo, ol, _ = net.nn.forward_train(x.to(dev), lens.to(dev))
            lp = lo.float().squeeze(2).log_softmax(1).permute(2, 0, 1)
            loss = F.ctc_loss(lp, torch.cat(enc).long().to(dev), ol, torch.tensor([len(e) for e in enc], device=dev), blank=0, zero_infinity=True)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
            run.append(loss.item()); step += 1
            if step % 200 == 0:
                print(f"step {step}/{total} loss {np.mean(run[-200:]):.4f} {time.time() - t0:.0f}s", flush=True)
                torch.save({"net": net.nn.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step, "best": best}, ck + ".new")
                os.replace(ck + ".new", ck)
            if step % max(1, per // 2) == 0 or step == total:
                c = check(); print(f"  step {step}: {c:.2f}% wrong letters (best {best:.2f})", flush=True)
                if c < best:
                    best = c; save(net, a.out)
                train_mode()
            if step >= total:
                break
    if os.path.exists(ck):
        os.remove(ck)


def save(net, out):
    from kraken.models import write_safetensors
    net.eval(); write_safetensors([net], out)


if __name__ == "__main__":
    main()
