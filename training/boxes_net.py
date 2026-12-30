"""Teach a net which part of a page is the commentary you want, from pages whose boxes a person has checked, then let it
mark the other pages.  Needs torch and a graphics card, numpy, scipy, pillow.

  python boxes_net.py pages DATA PROJECT_FOLDER [PROJECT_FOLDER ...]     page pictures and checked boxes -> DATA/*.npy
  python boxes_net.py teach DATA [--rounds 30] [--aside NAME]            -> DATA/net.pt, DATA/maps.npy
  python boxes_net.py marks DATA PROJECT_FOLDER                          -> PROJECT_FOLDER/net_areas.json {page: [box]}

A project folder is one of hebrew-ocr-review's: work/pages/*.png and regions.json.  Only pages marked "edited" or
"checked" teach; the others are only marked.  NAME (a project folder's name) is never taught, so the score is on pages the net has not
seen; without it one page in ten is kept aside.  Look at the marks before using them: on a print it was not taught, or at
the foot of a page where several works run on side by side, it can be wrong, and it can leave rows out."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as nd
S = 6                                                    # (the net sees the page at a sixth of its size)


def make_pages(data, projects):
    X, Y, N, T = [], [], [], []
    for d in map(Path, projects):
        R = json.loads((d / "regions.json").read_text(encoding="utf8"))["pages"]
        for f in sorted((d / "work/pages").glob("*.png")):
            im = Image.open(f).convert("L"); w, h = im.width // S, im.height // S; y = np.zeros((h, w), np.uint8); r = R.get(f.stem) or {}
            for q in r.get("regions", []): b = [int(v) // S for v in q["box"]]; y[max(0, b[1]):b[3], max(0, b[0]):b[2]] = 1
            X.append(np.asarray(im.resize((w, h), Image.BOX))); Y.append(y); N.append(f"{d.name}|{f.stem}"); T.append(bool(r.get("edited") or r.get("checked")))
    if not X: sys.exit("no page pictures found")
    H, W = (-(-max(x.shape[i] for x in X) // 32) * 32 for i in (0, 1)); A = np.full((len(X), H, W), 200, np.uint8); B = np.zeros((len(X), H, W), np.uint8)
    for i, (x, y) in enumerate(zip(X, Y)): A[i, :x.shape[0], :x.shape[1]] = x; B[i, :y.shape[0], :y.shape[1]] = y
    data.mkdir(parents=True, exist_ok=True); np.save(data / "x.npy", A); np.save(data / "y.npy", B); np.save(data / "n.npy", np.array(N)); np.save(data / "t.npy", np.array(T)); print(len(N), "pages,", sum(T), "of them checked")


def teach(data, EP, aside):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(1); np.random.seed(1); dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, Y, N, T = (np.load(data / f"{k}.npy", mmap_mode="r" if k in "xy" else None) for k in "xynt"); held = np.array([n.split("|")[0] == aside if aside else i % 10 == 0 for i, n in enumerate(N)])
    tr, te = np.where(~held & T)[0], np.where(held & T)[0]
    if len(tr) < 4 or not len(te): sys.exit("too few checked pages")
    def block(a, b): return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True), nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))
    class UNet(nn.Module):
        def __init__(s, C=(16, 32, 64, 128, 192, 192)):
            super().__init__(); s.d = nn.ModuleList(block(a, b) for a, b in zip((3,) + C, C)); s.u = nn.ModuleList(block(C[i] + C[i - 1], C[i - 1]) for i in range(len(C) - 1, 0, -1)); s.o = nn.Conv2d(C[0], 1, 1)
        def forward(s, x):
            k = []
            for i, d in enumerate(s.d):
                x = d(F.max_pool2d(x, 2) if i else x); k.append(x)
            for u, q in zip(s.u, k[-2::-1]): x = u(torch.cat([F.interpolate(x, size=q.shape[-2:], mode="nearest"), q], 1))
            return s.o(x)[:, 0]
    H, W = X.shape[1:]; gy, gx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij"); place = torch.stack([gy, gx]).to(dev)   # (where on the page a dot is)
    def inp(a): a = torch.from_numpy(a).to(dev).float() / 255; m = a.flatten(1).median(1)[0][:, None, None]; return torch.cat([((a - m) * 3)[:, None], place[None].expand(len(a), -1, -1, -1)], 1)
    def shift(a, y):
        dy, dx = np.random.randint(-24, 25), np.random.randint(-24, 25); return np.roll(a, (dy, dx), (0, 1)), np.roll(y, (dy, dx), (0, 1))
    def loss(net, x, y):
        k = (y != 255).float(); L = F.binary_cross_entropy_with_logits(net(x).float(), (y == 1).float(), pos_weight=torch.tensor(3., device=dev), reduction="none"); return (L * k).sum() / k.sum()
    def fits():
        """The largest batch that a real step has room for (a step of 6 once asked for 24 GB on the 8 GB card); without cudnn if none does."""
        for cud in (True, False):
            torch.backends.cudnn.enabled = cud
            for b in (4, 3, 2, 1):
                ok = False
                try:
                    n = UNet().to(dev)
                    for _ in range(2):
                        with torch.autocast(dev): L = loss(n, inp(np.array(X[tr[:b]])), torch.from_numpy(np.array(Y[tr[:b]])).to(dev))
                        L.backward()
                    ok = True
                except RuntimeError as e: print("batch", b, "cudnn", cud, str(e)[:75], flush=True)
                n = L = None; torch.cuda.empty_cache()
                if ok: print("batch", b, "cudnn", cud, "most memory", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB", flush=True); return b
        sys.exit("no room")
    B = min(fits(), len(tr)); net = UNet().to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3); steps = EP * (len(tr) // B); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps); sc = torch.amp.GradScaler(dev)
    def run(ids):
        net.eval(); out = []
        with torch.no_grad(), torch.autocast(dev):
            for i in range(0, len(ids), B): out.append((torch.sigmoid(net(inp(np.array(X[ids[i:i + B]]))).float()) * 255).byte().cpu().numpy())
        return np.concatenate(out)
    def score(ids):
        P = run(ids) > 127; y = Y[ids]; a, b = (P & (y == 1)).sum(), (y == 1).sum(); c, d = (P & (y == 0)).sum(), P[y != 255].sum(); return f"found {a / b:.4f}  of what it marks, wrong {c / d:.4f}"
    t = time.time()
    for e in range(EP):
        net.train(); tot = 0; o = np.random.permutation(tr)
        for i in range(len(tr) // B):
            q = [shift(X[j], Y[j]) for j in o[i * B:(i + 1) * B]]; x = inp(np.stack([a for a, _ in q])); x[:, 0] = x[:, 0] * (.7 + .6 * torch.rand(len(q), 1, 1, device=dev)); y = torch.from_numpy(np.stack([b for _, b in q])).to(dev)
            with torch.autocast(dev): L = loss(net, x, y)
            opt.zero_grad(); sc.scale(L).backward(); sc.step(opt); sc.update(); sch.step(); tot += L.item()
        if e % 3 == 2 or e == EP - 1: print(e + 1, round(tot / (len(tr) // B), 4), "never taught:", score(te), f"{time.time() - t:.0f}s", flush=True)
    torch.save(net.state_dict(), data / "net.pt"); np.save(data / "maps.npy", run(np.arange(len(N))))


def boxes(p, ink):
    """p: the net's map 0-255, ink: dark dots.  -> [[x0,y0,x1,y1]] in dots"""
    g = p > 127; g = nd.binary_closing(np.pad(g, 12), np.ones((11, 1)))[12:-12, 12:-12]; g = nd.binary_closing(np.pad(g, 12), np.ones((1, 9)))[12:-12, 12:-12]; g = nd.binary_opening(g, np.ones((5, 20)))
    z, n = nd.label(g); out = []
    for q, sl in enumerate(nd.find_objects(z), 1):
        m = z[sl] == q; y0, x0 = sl[0].start, sl[1].start; H, W = m.shape
        if H < 6 or (ink[sl] & m).sum() < 40: continue
        # each row's stretches (longest first; the holes smaller than a gutter closed), then rows alike joined
        E = []
        for r in range(H):
            zz, k = nd.label(m[r]); s = [(a.start, a.stop) for (a,) in nd.find_objects(zz) if a.stop - a.start >= 12]; E.append(s)
        op = []
        for r in range(H):
            new = []
            for a, b in E[r]:
                hit = next((o for o in op if o[3] == r - 1 and abs(np.median(o[4][-8:]) - a) <= 9 and abs(np.median(o[5][-8:]) - b) <= 9), None)
                if hit: hit[3] = r; hit[4].append(a); hit[5].append(b)
                else: new.append([a, b, r, r, [a], [b]])
            op += new
        for o in op:
            a, b = int(np.percentile(o[4], 10)), int(np.percentile(o[5], 90))
            if o[3] - o[2] >= 5: out.append([x0 + a, y0 + o[2], x0 + b, y0 + o[3] + 1])
    # (a ragged piece mostly inside a bigger one goes; pieces of one column one above the other join)
    out.sort(key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])); keep = []
    for b in out:
        A = (b[2] - b[0]) * (b[3] - b[1])
        if any(max(0, min(b[2], k[2]) - max(b[0], k[0])) * max(0, min(b[3], k[3]) - max(b[1], k[1])) > .6 * A for k in keep): continue
        keep.append(b)
    ch = True
    while ch:
        ch = False
        for i in range(len(keep)):
            for j in range(len(keep)):
                a, b = keep[i], keep[j]
                if i != j and -3 <= b[1] - a[3] <= 14 and abs(a[0] - b[0]) <= 9 and abs(a[2] - b[2]) <= 9:
                    keep[i] = [min(a[0], b[0]), a[1], max(a[2], b[2]), b[3]]; del keep[j]; ch = True; break
            if ch: break
    return sorted(keep, key=lambda b: (b[1], -b[2]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="do", required=True)
    a = sub.add_parser("pages"); a.add_argument("data", type=Path); a.add_argument("projects", nargs="+")
    a = sub.add_parser("teach"); a.add_argument("data", type=Path); a.add_argument("--rounds", type=int, default=30); a.add_argument("--aside", default="")
    a = sub.add_parser("marks"); a.add_argument("data", type=Path); a.add_argument("project", type=Path)
    a = ap.parse_args()
    if a.do == "pages": make_pages(a.data, a.projects)
    elif a.do == "teach": teach(a.data, a.rounds, a.aside)
    else:
        X, P, out = np.load(a.data / "x.npy", mmap_mode="r"), np.load(a.data / "maps.npy", mmap_mode="r"), {}
        for i, k in enumerate(np.load(a.data / "n.npy")):
            d, p = str(k).split("|")
            if d == a.project.name: x = np.array(X[i]); out[p] = [[int(v * S) for v in b] for b in boxes(np.array(P[i]), x < np.median(x) - 45)]
        (a.project / "net_areas.json").write_text(json.dumps(out), encoding="utf8"); print(len(out), "pages,", sum(map(len, out.values())), "boxes")
