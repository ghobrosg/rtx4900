"""Training-free probe: does sharpening AMT's blending mask reduce ghosting? (RESEARCH_LOG.md section 48)

AMT builds the middle frame as  mask * warp(frame0) + (1 - mask) * warp(frame1)  with a sigmoid mask (three flow/mask sets, averaged). When the motion is wrong the two warped
copies do not line up and the soft blend shows a double image. Here the mask is sharpened at inference, mask' = sigmoid(tau * logit(mask)), for tau in {1 (original), 2, 4, 8, inf (hard 0/1)};
nothing is trained. Metrics on the full ATD-12K test set: PSNR, LPIPS (Alex), Chamfer, edge F-score and the edge-count ratio EdgeN (above 1 means extra, often double, edges),
overall and per difficulty level, with paired bootstrap CIs against tau = 1. Needs the patched models/AMT (MASK_TAU in networks/blocks/multi_flow.py).

usage: python -I scripts/diagnostics/mask_probe.py ATD12K_DATA --amt_dir models/AMT --ft runs/AMT-S_atd/best.pth [--size S] [--taus 1,2,4,8,inf] --out OUT_DIR
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import boot, sample  # noqa: E402
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ft", required=True)
    p.add_argument("--size", default="S")
    p.add_argument("--taus", default="1,2,4,8,inf")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ft = torch.load(a.ft, map_location="cpu", weights_only=True)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    import networks.blocks.multi_flow as mf
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    base = os.path.join(a.data, "datasets")
    names = sample(sorted(os.listdir(os.path.join(base, "test_2k_540p"))), a.n)
    level = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    taus = [float(t) for t in a.taus.split(",")]
    os.makedirs(a.out, exist_ok=True)
    res = {}
    for wname, w in (("zero-shot", zs), ("fine-tuned", ft)):
        model.load_state_dict({k: w[k] for k in zs})
        model.eval()
        for tau in taus:
            mf.MASK_TAU = tau
            rows = {q: [] for q in ("psnr", "lpips", "cd", "ef", "en")}
            with torch.no_grad():
                for n in names:
                    i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
                    padder = InputPadder(i0.shape, 16)
                    a0, a1 = padder.pad(i0, i1)
                    pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                    rows["psnr"].append(psnr(pr, gt, reduce=False).item())
                    rows["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                    rows["cd"].append(chamfer(pr, gt))
                    f, c = edge_f(pr, gt)
                    rows["ef"].append(f)
                    rows["en"].append(c)
            res[(wname, tau)] = {q: np.array(v) for q, v in rows.items()}
            r = res[(wname, tau)]
            print(f"{wname:10s} tau {tau:>4}: PSNR {r['psnr'].mean():.3f} LPIPS {r['lpips'].mean():.4f} Chamfer {np.nanmean(r['cd']):.3f} EdgeF {r['ef'].mean():.4f} EdgeN {r['en'].mean():.3f} | "
                  f"PSNR by level " + " / ".join(f"{r['psnr'][level == l].mean():.2f}" for l in (0, 1, 2)), flush=True)
    mf.MASK_TAU = 1.0
    rng = np.random.RandomState(0)
    print("\npaired differences against tau = 1 (95% bootstrap CI):")
    for wname in ("zero-shot", "fine-tuned"):
        ref = res[(wname, 1.0)]
        for tau in taus:
            if tau == 1.0:
                continue
            r = res[(wname, tau)]
            out = []
            for q, fmt in (("psnr", "+.3f"), ("lpips", "+.4f"), ("cd", "+.3f"), ("ef", "+.4f")):
                d = r[q] - ref[q]
                d = d[~np.isnan(d)]
                lo, hi = boot(d, rng)
                out.append(f"{q} {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            lv2 = (r["psnr"] - ref["psnr"])[level == 2].mean()
            print(f"  {wname:10s} tau {tau:>4}: " + " | ".join(out) + f" | level-2 PSNR {lv2:+.3f}")
    with open(os.path.join(a.out, "mask_probe.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet", "level"] + [f"{wn}|tau{t}|{q}" for wn in ("zero-shot", "fine-tuned") for t in taus for q in ("psnr", "lpips", "cd", "ef", "en")])
        for i, n in enumerate(names):
            w.writerow([n, level[i]] + [res[(wn, t)][q][i] for wn in ("zero-shot", "fine-tuned") for t in taus for q in ("psnr", "lpips", "cd", "ef", "en")])


if __name__ == "__main__":
    main()
