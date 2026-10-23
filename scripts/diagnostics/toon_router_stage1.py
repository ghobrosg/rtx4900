"""Stage 1 of the AMT + ToonCrafter router (RESEARCH_LOG.md section 68, pre-registered): fit on TRAIN triplets, evaluate on NEW test triplets.

For every triplet (ToonCrafter output at 512x320 = its resize + centre crop) compute the no-ground-truth signals of Stage 0 (wdis, occl, at) from the AMT headline model, and the labels from the ground truth:
y = 1 if ToonCrafter has lower DISTS than AMT. A logistic regression on the standardised signals (L2 penalty 1.0) is fitted on the training triplets; the decision threshold is 0.5 (fixed before the test).
On the test triplets the router picks, per triplet, ToonCrafter when p > 0.5 else AMT. Reported per difficulty level: AMT alone, ToonCrafter alone, router, oracle (upper bound, uses the ground truth),
the share of ToonCrafter picks, and paired bootstrap CIs of router minus AMT.

usage: python -I scripts/diagnostics/toon_router_stage1.py ATD12K_DATA --amt_dir models/AMT --amt CKPT --train_dirs DIR_A,DIR_B --test_dir DIR
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402
from toon_router_signals import auc, backwarp, png  # noqa: E402


def read(path):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(path)[..., :3], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt", required=True)
    p.add_argument("--train_dirs", required=True)
    p.add_argument("--test_dir", required=True)
    a = p.parse_args()
    import lpips
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.amt, map_location="cpu", weights_only=True))
    model.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dm = DISTS().to(dev).eval()
    tf = transforms.Compose([transforms.Resize(320, antialias=True), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    base = os.path.join(a.data, "datasets")

    def process(folder, split):
        names = sorted(n for n in os.listdir(folder) if all(os.path.exists(os.path.join(folder, n, f)) for f in ("gt.png", "pred7.png", "pred8.png")))
        out = []
        for n in names:
            fdir = os.path.join(base, "test_2k_540p" if split == "test" else "train_10k", n)
            ext = "png" if split == "test" else "jpg"
            i0, i1 = (load_rgb(os.path.join(fdir, f"frame{k}.{ext}"))[None].to(dev) for k in (1, 3))
            padder = InputPadder(i0.shape, 16)
            a0, a1 = padder.pad(i0, i1)
            with torch.no_grad():
                o = model(a0, a1, emb, scale_factor=1.0, eval=False)
                pr = padder.unpad(o["imgt_pred"]).clamp(0, 1)
                f0, f1 = o["flow0_pred"][0], o["flow1_pred"][0]
                diff = torch.stack([(backwarp(a0, f0[:, k]) - backwarp(a1, f1[:, k])).abs().mean(1) for k in range(f0.shape[1])]).mean(0)
                prc = tf(pr[0].cpu())[None].to(dev)
                t8 = read(os.path.join(folder, n, "pred8.png"))[None].to(dev)
                t7 = read(os.path.join(folder, n, "pred7.png"))[None].to(dev)
                gt = read(os.path.join(folder, n, "gt.png"))[None].to(dev)
                r = dict(name=n, wdis=float(diff.mean()), occl=float((diff > 0.1).float().mean()), at=float(lp(prc * 2 - 1, t8 * 2 - 1)))
                for lab, im in (("amt", prc), ("toon", t8)):
                    r[lab] = dict(psnr=float(psnr(im, gt, reduce=False)), lpips=float(lp(im * 2 - 1, gt * 2 - 1)), dists=float(dm(im, gt)), ef=float(edge_f(im, gt)[0]))
            if split == "test":
                r["level"] = json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"]
            out.append(r)
        return out

    train = []
    for d in a.train_dirs.split(","):
        train += process(d, "train")
    test = process(a.test_dir, "test")
    print(f"train triplets {len(train)}, test triplets {len(test)} (levels {dict(zip(*np.unique([r['level'] for r in test], return_counts=True)))})")
    feats = ("wdis", "occl", "at")
    X = np.array([[r[f] for f in feats] for r in train])
    y = np.array([int(r["toon"]["dists"] < r["amt"]["dists"]) for r in train])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    w = torch.zeros(len(feats), requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200)

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, torch.tensor(y, dtype=torch.float32)) + 1.0 / len(y) * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    wv, bv = w.detach().numpy(), float(b.detach())
    ptr = 1 / (1 + np.exp(-(((X - mu) / sd) @ wv + bv)))
    print(f"train: Toon better on {y.sum()} of {len(y)}; weights (wdis, occl, at) {np.round(wv, 3)}, bias {bv:.3f}; train AUC {auc(ptr, y):.3f}")
    Xs = np.array([[r[f] for f in feats] for r in test])
    pt = 1 / (1 + np.exp(-(((Xs - mu) / sd) @ wv + bv)))
    ys = np.array([int(r["toon"]["dists"] < r["amt"]["dists"]) for r in test])
    lv = np.array([r["level"] for r in test])
    print(f"test: Toon better on {ys.sum()} of {len(ys)}; test AUC of the router score {auc(pt, ys):.3f} (level 2: {auc(pt[lv == 2], ys[lv == 2]):.3f})")
    pick = pt > 0.5
    q = ("psnr", "lpips", "dists", "ef")
    M = {k: {m: np.array([r[k][m] for r in test]) for m in q} for k in ("amt", "toon")}
    M["router"] = {m: np.where(pick, M["toon"][m], M["amt"][m]) for m in q}
    orc = M["toon"]["dists"] < M["amt"]["dists"]
    M["oracle"] = {m: np.where(orc, M["toon"][m], M["amt"][m]) for m in q}
    print(f"\n{'method':8s}" + "".join(f" | L{l} PSNR / LPIPS / DISTS / EdgeF (n={int((lv == l).sum())})" for l in (0, 1, 2)) + " | picks Toon")
    for k in ("amt", "toon", "router", "oracle"):
        cells = [" / ".join(f"{M[k][m][lv == l].mean():{'5.2f' if m == 'psnr' else '.3f'}}" for m in q) for l in (0, 1, 2)]
        share = {"router": pick, "oracle": orc}.get(k)
        print(f"{k:8s} | " + " | ".join(cells) + (f" | " + ", ".join(f"L{l} {100 * share[lv == l].mean():.0f}%" for l in (0, 1, 2)) if share is not None else ""))
    rng = np.random.RandomState(0)
    print("\npaired differences (95% bootstrap CI), router minus AMT alone, and oracle minus AMT alone:")
    for k in ("router", "oracle"):
        for nm, mk in (("L0", lv == 0), ("L1", lv == 1), ("L2", lv == 2), ("all", np.ones(len(lv), bool))):
            out = []
            for m in q:
                d = (M[k][m] - M["amt"][m])[mk]
                bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)]
                out.append(f"{m} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
            print(f"  {k:6s} {nm:3s}: " + " | ".join(out))
    json.dump(dict(train=train, test=test, w=wv.tolist(), b=bv, mu=mu.tolist(), sd=sd.tolist()), open(os.path.join(HERE, "..", "..", "..", "diag_combine", "router_stage1.json"), "w"))


if __name__ == "__main__":
    main()
