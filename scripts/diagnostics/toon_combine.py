"""Combine the regression model (AMT-S fine-tune) with the generative model (ToonCrafter, section 52 outputs) and measure what a combination could give (RESEARCH_LOG.md section 67).

Everything is scored on the 512x320 centre region of the 100 ToonCrafter triplets (ToonCrafter's own resize + crop is applied to the AMT predictions). Methods:
  amt, amt_gan   AMT-S headline / adversarial 0.03 fine-tune alone      toon   ToonCrafter frame 8 alone
  oracle         per triplet the better of amt and toon by DISTS against the ground truth (UPPER BOUND, uses the ground truth; not a method)
  gated          toon where the motion proxy is at least tau else amt; tau by 2-fold cross-validation on the 100 triplets (maximise mean DISTS gain)
  freq4, freq8   low-pass (Gaussian sigma 4 / 8 px) of amt + high-pass of toon                  avg  pixel average of amt and toon
Per difficulty level (stratified sample, no overall mean) PSNR, LPIPS(Alex), DISTS, EdgeF; paired bootstrap CIs against amt.

usage: python -I scripts/diagnostics/toon_combine.py ATD12K_DATA TOON_OUT_DIR --amt_dir models/AMT --amt CKPT --amt_gan CKPT --proxy ../overnight/atd_difficulty.csv
"""
import argparse
import csv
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


def png(path):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(path)[..., :3], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0


def blur(x, sigma):
    k = int(6 * sigma) | 1
    return torch.from_numpy(cv2.GaussianBlur(x.permute(1, 2, 0).numpy(), (k, k), sigma)).permute(2, 0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("toon")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt", required=True)
    p.add_argument("--amt_gan", required=True)
    p.add_argument("--proxy", required=True)
    a = p.parse_args()
    import lpips
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    base = os.path.join(a.data, "datasets")
    names = sorted(n for n in os.listdir(a.toon) if os.path.exists(os.path.join(a.toon, n, "pred8.png")))
    level = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names])
    prox_all = {r[1]: float(r[2]) for r in csv.reader(open(a.proxy)) if r[0] == "test"}
    prox = np.array([prox_all[n] for n in names])
    print(f"{len(names)} triplets, levels {dict(zip(*np.unique(level, return_counts=True)))}")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dm = DISTS().to(dev).eval()
    tf = transforms.Compose([transforms.Resize(320, antialias=True), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    P = {"toon": [png(os.path.join(a.toon, n, "pred8.png")) for n in names]}
    GT = [png(os.path.join(a.toon, n, "gt.png")) for n in names]
    for key, ck in (("amt", a.amt), ("amt_gan", a.amt_gan)):
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        model.eval()
        P[key] = []
        for n in names:
            i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
            padder = InputPadder(i0.shape, 16)
            a0, a1 = padder.pad(i0, i1)
            with torch.no_grad():
                pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0].cpu()
            P[key].append(tf(pr))

    def score(pr, gt):
        pr, gt = pr[None].to(dev), gt[None].to(dev)
        with torch.no_grad():
            return dict(psnr=psnr(pr, gt, reduce=False).item(), lpips=lp(pr * 2 - 1, gt * 2 - 1).item(), dists=dm(pr, gt).item(), ef=edge_f(pr, gt)[0])

    for base_key in ("amt", "amt_gan"):
        for s in (4, 8):
            P[f"freq{s}_{base_key}"] = [(blur(x, s) + (t - blur(t, s))).clamp(0, 1) for x, t in zip(P[base_key], P["toon"])]
        P[f"avg_{base_key}"] = [0.5 * (x + t) for x, t in zip(P[base_key], P["toon"])]
    R = {m: [score(P[m][i], GT[i]) for i in range(len(names))] for m in P}
    q = ("psnr", "lpips", "dists", "ef")
    for base_key in ("amt", "amt_gan"):
        d_amt = np.array([r["dists"] for r in R[base_key]])
        d_toon = np.array([r["dists"] for r in R["toon"]])
        P[f"oracle_{base_key}"] = [P["toon"][i] if d_toon[i] < d_amt[i] else P[base_key][i] for i in range(len(names))]
        R[f"oracle_{base_key}"] = [R["toon"][i] if d_toon[i] < d_amt[i] else R[base_key][i] for i in range(len(names))]
        print(f"oracle({base_key}) picks ToonCrafter for {int((d_toon < d_amt).sum())} of {len(names)} triplets")
        # proxy-gated router, tau by 2-fold cross-validation on DISTS gain
        rng = np.random.RandomState(0)
        folds = rng.permutation(len(names)) % 2
        pick = np.zeros(len(names), bool)
        for f in (0, 1):
            tr, te = folds != f, folds == f
            best, bt = -1e9, np.inf
            for tau in np.concatenate([np.percentile(prox[tr], np.arange(0, 100, 5)), [np.inf]]):
                g = (d_amt[tr] - d_toon[tr])[prox[tr] >= tau].sum()
                if g > best:
                    best, bt = g, tau
            pick[te] = prox[te] >= bt
        R[f"gated_{base_key}"] = [R["toon"][i] if pick[i] else R[base_key][i] for i in range(len(names))]
        print(f"gated({base_key}) uses ToonCrafter for {int(pick.sum())} triplets (2-fold cross-validated threshold)")
    methods = ["amt", "amt_gan", "toon", "oracle_amt", "gated_amt", "freq4_amt", "freq8_amt", "avg_amt", "oracle_amt_gan", "gated_amt_gan", "freq4_amt_gan", "freq8_amt_gan", "avg_amt_gan"]
    print(f"\n{'method':18s}" + "".join(f" | L{l} PSNR / LPIPS / DISTS / EdgeF (n={int((level == l).sum())})" for l in (0, 1, 2)))
    for m in methods:
        cells = []
        for l in (0, 1, 2):
            k = level == l
            cells.append(" / ".join(f"{np.mean(np.array([r[x] for r in R[m]])[k]):{'5.2f' if x == 'psnr' else '.3f'}}" for x in q))
        print(f"{m:18s} | " + " | ".join(cells))
    rng = np.random.RandomState(0)
    print("\npaired differences against amt (95% bootstrap CI), per level (L2 = hardest):")
    for m in methods:
        if m in ("amt", "amt_gan") or m.endswith("amt_gan"):
            continue
        for l in (0, 1, 2):
            k = level == l
            out = []
            for x in q:
                d = (np.array([r[x] for r in R[m]]) - np.array([r[x] for r in R["amt"]]))[k]
                bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)]
                out.append(f"{x} {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
            print(f"  {m:12s} L{l}: " + " | ".join(out))
    out_dir = os.path.join(HERE, "..", "..", "..", "diag_combine")
    os.makedirs(out_dir, exist_ok=True)
    json.dump(dict(names=names, level=level.tolist(), results={m: R[m] for m in R}), open(os.path.join(out_dir, "per_triplet.json"), "w"))
    # visual: the three triplets with the largest ToonCrafter-over-AMT DISTS gain, and the hard ones of section 62/66 if present
    d_gain = np.array([R["amt"][i]["dists"] - R["toon"][i]["dists"] for i in range(len(names))])
    for i in np.argsort(-d_gain)[:4]:
        tiles = []
        for lab, im in (("ground truth", GT[i]), ("amt", P["amt"][i]), ("amt_gan", P["amt_gan"][i]), ("toon", P["toon"][i]), ("freq4", P["freq4_amt"][i]), ("avg", P["avg_amt"][i])):
            t = cv2.cvtColor((im.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR).copy()
            cv2.putText(t, lab, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(t)
        cv2.imwrite(os.path.join(out_dir, f"{names[i]}.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
    print("montages for the four largest ToonCrafter DISTS gains written to", out_dir)


if __name__ == "__main__":
    main()
