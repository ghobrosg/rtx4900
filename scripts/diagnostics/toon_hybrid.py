"""AMT / ToonCrafter-with-sketch hybrid with a ground-truth-free switch (RESEARCH_LOG.md section 84). Runs in the project venv; uses existing ToonCrafter outputs.

Rule H1 (no free parameter): per triplet, output whichever of {AMT crop 512 (seed 0, scale 1), ToonCrafter + rough sketch} has Canny edges closer to the
rough sketch's lines (symmetric Chamfer distance, both at ToonCrafter's 512x320 crop). The rough sketch is the same one ToonCrafter was given (line map of
the true middle frame, amplitude 3, 30% strokes deleted, seed 100000 + the triplet's index in the sorted test list), so the switch uses no ground truth.
Reported per level with paired CIs against AMT and against ToonCrafter + rough, plus the ground-truth oracle switch (an upper bound).
usage: python -I scripts/diagnostics/toon_hybrid.py ATD12K_DATA --dir ../diag_e87/out --names ../diag_e87/names.json --amt_dir models/AMT --amt_ckpt runs/AMT-S_crop512/last.pth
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
from models.frame_interp.sketch import line_mask, roughen  # noqa: E402

ALICE = "Disney_v4_20_044383_s2"


def edges(img):
    return cv2.Canny(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), 100, 200) > 0


def chamfer_to(mask_a, mask_b):
    if not mask_a.any() or not mask_b.any():
        return float("inf")
    da = cv2.distanceTransform((~mask_a).astype(np.uint8), cv2.DIST_L2, 3)
    db = cv2.distanceTransform((~mask_b).astype(np.uint8), cv2.DIST_L2, 3)
    return float(db[mask_a].mean() + da[mask_b].mean())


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
    order = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    lv = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names])
    amt = load_amt(os.path.abspath(a.amt_dir), "S", dev)
    amt.load_state_dict(torch.load(a.amt_ckpt, map_location="cpu", weights_only=True)); amt.eval()
    sys.path.insert(0, os.path.abspath(a.amt_dir))
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dd = DISTS().to(dev).eval()
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    to8 = lambda t: (t.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    R = {k: {q: [] for q in ("psnr", "lpips", "dists")} for k in ("amt", "toon", "hybrid", "oracle")}
    picks, ch = [], []
    with torch.no_grad():
        for n in names:
            gt8 = cv2.cvtColor(cv2.imread(os.path.join(a.dir, n, "gt.png")), cv2.COLOR_BGR2RGB)
            toon8 = cv2.cvtColor(cv2.imread(os.path.join(a.dir, n, "rough.png")), cv2.COLOR_BGR2RGB)
            i0, f2, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png")) for k in (1, 2, 3))
            pd = InputPadder(i0[None].shape, 16)
            a0, a1 = pd.pad(i0[None].to(dev), i1[None].to(dev))
            amt8 = to8(tf(pd.unpad(amt(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0]))
            sk = roughen(line_mask(f2.permute(1, 2, 0).numpy()), np.random.RandomState(100000 + order.index(n)), 3.0, 0.3)
            sk = tf(torch.from_numpy(sk.astype(np.float32))[None])[0].numpy() > 0.5
            c_amt, c_toon = chamfer_to(edges(amt8), sk), chamfer_to(edges(toon8), sk)
            pick_toon = c_toon < c_amt
            picks.append(pick_toon); ch.append((c_amt, c_toon))
            T = lambda x: torch.from_numpy(x).permute(2, 0, 1).float()[None].to(dev) / 255.0
            g = T(gt8)
            vals = {}
            for k, im in (("amt", amt8), ("toon", toon8)):
                o = T(im)
                vals[k] = ((10 * torch.log10(1.0 / ((o - g) ** 2).mean().clamp(min=1e-10))).item(), lp(o * 2 - 1, g * 2 - 1).item(), dd(o, g).item())
            for k in ("amt", "toon"):
                for j, q in enumerate(("psnr", "lpips", "dists")):
                    R[k][q].append(vals[k][j])
            h = vals["toon"] if pick_toon else vals["amt"]
            o_ = vals["toon"] if vals["toon"][0] > vals["amt"][0] else vals["amt"]  # oracle by PSNR (uses the ground truth)
            for j, q in enumerate(("psnr", "lpips", "dists")):
                R["hybrid"][q].append(h[j]); R["oracle"][q].append(o_[j])
    G = {k: {q: np.array(v) for q, v in R[k].items()} for k in R}
    picks = np.array(picks)
    rng = np.random.RandomState(0)
    ci = lambda d: np.percentile([d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
    for l in (0, 1, 2):
        print(f"level {l}: H1 picks ToonCrafter in {picks[lv == l].mean():.0%} of {(lv == l).sum()} triplets")
    print(f"{'method':8s} " + " | ".join(f"L{l} PSNR / LPIPS / DISTS" for l in (0, 1, 2)))
    for k in G:
        print(f"{k:8s} " + " | ".join(f"{G[k]['psnr'][lv == l].mean():.2f} / {G[k]['lpips'][lv == l].mean():.4f} / {G[k]['dists'][lv == l].mean():.4f}" for l in (0, 1, 2)))
    for ref in ("amt", "toon"):
        print(f"\nhybrid and oracle minus {ref} (95% CI):")
        for k in ("hybrid", "oracle"):
            parts = []
            for l in (0, 1, 2):
                m = lv == l
                for q, fmt in (("psnr", "+.2f"), ("dists", "+.4f")):
                    d = (G[k][q] - G[ref][q])[m]
                    lo, hi = ci(d)
                    parts.append(f"L{l} {q} {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            print(f"  {k:7s} " + " | ".join(parts))
    if ALICE in names:
        i = names.index(ALICE)
        print(f"\nfalling Alice: H1 picks {'ToonCrafter' if picks[i] else 'AMT'} (Chamfer to sketch: AMT {ch[i][0]:.2f}, ToonCrafter {ch[i][1]:.2f})")
    np.savez(os.path.join(a.dir, "hybrid.npz"), names=np.array(names), levels=lv, picks=picks, chamfer=np.array(ch), **{f"{k}_{q}": G[k][q] for k in G for q in G[k]})


if __name__ == "__main__":
    main()
