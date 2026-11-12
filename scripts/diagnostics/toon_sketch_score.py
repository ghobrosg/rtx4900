"""Scoring of the ToonCrafter + sketch run (RESEARCH_LOG.md section 83). Runs in the project venv.

For the triplets written by `toon_sketch.py` (per triplet: gt.png and one PNG per arm, 512x320 = ToonCrafter's resize of the short side to 320 plus centre
crop), it adds our AMT-S crop-512 model (seed 0, scale 1; `--amt_ckpt`) passed through the same resize and crop, and reports PSNR, LPIPS (Alex) and DISTS per
arm and per difficulty level, paired bootstrap CIs (2,000 resamples) of every arm against AMT and against plain ToonCrafter (`none`), and the falling-Alice
triplet on its own. Only arms present for every listed triplet are scored, so it can be run while the generation is still going.
usage: python -I scripts/diagnostics/toon_sketch_score.py ATD12K_DATA --dir ../diag_e87/out --names ../diag_e87/names.json --amt_dir models/AMT --amt_ckpt runs/AMT-S_crop512/last.pth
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
from external_baselines import load_amt  # noqa: E402

ARMS = ("none", "a2s_rough", "rough", "wrong", "a2s_clean", "clean", "a2s_rough2", "rough_a2s")
ALICE = "Disney_v4_20_044383_s2"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--dir", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt_ckpt", required=True)
    a = p.parse_args()
    import lpips
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    names = json.load(open(a.names))
    base = os.path.join(a.data, "datasets")
    levels = {n: json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names}
    arms = [x for x in ARMS if all(os.path.exists(os.path.join(a.dir, n, f"{x}.png")) for n in names)]
    print(f"{len(names)} triplets; complete arms: {arms}", flush=True)
    amt = load_amt(os.path.abspath(a.amt_dir), "S", dev)
    amt.load_state_dict(torch.load(a.amt_ckpt, map_location="cpu", weights_only=True)); amt.eval()
    sys.path.insert(0, os.path.abspath(a.amt_dir))
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dd = DISTS().to(dev).eval()
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    rd = lambda pth: torch.from_numpy(cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float()[None].to(dev) / 255.0
    R = {k: {q: [] for q in ("psnr", "lpips", "dists")} for k in ["amt"] + arms}
    with torch.no_grad():
        for n in names:
            gt = rd(os.path.join(a.dir, n, "gt.png"))
            i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
            pd = InputPadder(i0.shape, 16)
            a0, a1 = pd.pad(i0, i1)
            outs = {"amt": tf(pd.unpad(amt(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0])[None]}
            outs["amt"] = (outs["amt"] * 255 + 0.5).floor() / 255  # same 8-bit quantisation as the saved ToonCrafter frames
            for x in arms:
                outs[x] = rd(os.path.join(a.dir, n, f"{x}.png"))
            for k, o in outs.items():
                R[k]["psnr"].append((10 * torch.log10(1.0 / ((o - gt) ** 2).mean().clamp(min=1e-10))).item())
                R[k]["lpips"].append(lp(o * 2 - 1, gt * 2 - 1).item())
                R[k]["dists"].append(dd(o, gt).item())
    G = {k: {q: np.array(v) for q, v in R[k].items()} for k in R}
    lv = np.array([levels[n] for n in names])
    ai = names.index(ALICE) if ALICE in names else None
    rng = np.random.RandomState(0)
    ci = lambda d: np.percentile([d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
    print(f"{'method':10s} " + " | ".join(f"L{l} PSNR / LPIPS / DISTS (n={int((lv == l).sum())})" for l in (0, 1, 2)) + " | Alice PSNR / LPIPS / DISTS")
    for k in G:
        g = G[k]
        print(f"{k:10s} " + " | ".join(f"{g['psnr'][lv == l].mean():.2f} / {g['lpips'][lv == l].mean():.4f} / {g['dists'][lv == l].mean():.4f}" for l in (0, 1, 2))
              + (f" | {g['psnr'][ai]:.2f} / {g['lpips'][ai]:.4f} / {g['dists'][ai]:.4f}" if ai is not None else ""))
    for ref in ("amt", "none"):
        if ref not in G:
            continue
        print(f"\npaired against {ref} (95% CI), per level:")
        for k in G:
            if k == ref:
                continue
            parts = []
            for l in (0, 1, 2):
                m = lv == l
                for q, fmt in (("psnr", "+.2f"), ("dists", "+.4f")):
                    d = (G[k][q] - G[ref][q])[m]
                    lo, hi = ci(d)
                    parts.append(f"L{l} {q} {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            print(f"  {k:10s} " + " | ".join(parts))
    np.savez(os.path.join(a.dir, "scores.npz"), names=np.array(names), levels=lv, **{f"{k}_{q}": G[k][q] for k in G for q in G[k]})


if __name__ == "__main__":
    main()
