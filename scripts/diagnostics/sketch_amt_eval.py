"""Test-set evaluation of the sketch-reading AMT-S (RESEARCH_LOG.md section 82). Inference only.

Arms: none (all-zero sketch), clean (line map of the true middle frame), rough (amplitude 3 px, 30% of the strokes deleted, seeded per triplet), wrong (control:
the line map of frame 0, no information about the middle drawing). Same sketch generator as training (`models/frame_interp/sketch.py`). Metrics per triplet,
levels, hard slice, the falling-Alice triplet (its outputs are written as PNG for a visual check), paired CIs against the none arm; also the crop-512 model
without any patch as a reference (`--ref_ckpt`).
usage: python -I scripts/diagnostics/sketch_amt_eval.py ATD12K_DATA --amt_dir models/AMT --ckpt runs/AMT-S_sketch/best.pth --ref_ckpt runs/AMT-S_crop512/last.pth --out DIR
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import boot  # noqa: E402
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402
from models.frame_interp.sketch import add_sketch_input, line_mask, roughen, sketch_tensor  # noqa: E402

ARMS = ("none", "clean", "rough", "wrong")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--ref_ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--alice", default="Disney_v4_20_044383_s2")
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    ref = load_amt(amt_dir, "S", dev)
    ref.load_state_dict(torch.load(a.ref_ckpt, map_location="cpu", weights_only=True)); ref.eval()
    model = load_amt(amt_dir, "S", dev)
    enc = add_sketch_input(model)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True)); model.to(dev).eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    base = os.path.join(a.data, "datasets")
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
    sc = np.array([sl[n] for n in tnames])
    hard = sc <= np.sort(sc)[len(tnames) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)
    T = {k: {q: [] for q in ("psnr", "lpips", "cd", "ef")} for k in ("ref",) + ARMS}

    def rec(k, pr, gt):
        T[k]["psnr"].append(psnr(pr, gt, reduce=False).item())
        T[k]["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
        T[k]["cd"].append(chamfer(pr, gt))
        T[k]["ef"].append(edge_f(pr, gt)[0])

    with torch.no_grad():
        for i, n in enumerate(tnames):
            i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
            pd = InputPadder(i0.shape, 16)
            a0, a1 = pd.pad(i0, i1)
            rec("ref", pd.unpad(ref(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1), gt)
            mm = line_mask(gt[0].permute(1, 2, 0).cpu().numpy())
            sk = {"none": torch.zeros(1, *mm.shape), "clean": sketch_tensor(mm), "rough": sketch_tensor(roughen(mm, np.random.RandomState(100000 + i), 3.0, 0.3)),
                  "wrong": sketch_tensor(line_mask(i0[0].permute(1, 2, 0).cpu().numpy()))}
            for arm in ARMS:
                enc.sketch = pd.pad(sk[arm][None].to(dev))
                pr = pd.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                rec(arm, pr, gt)
                if n == a.alice:
                    cv2.imwrite(os.path.join(a.out, f"alice_{arm}.png"), cv2.cvtColor((pr[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/2000", flush=True)
    G = {k: {q: np.array(v) for q, v in T[k].items()} for k in T}
    ai = tnames.index(a.alice)
    print(f"{'arm':6s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard | Alice")
    for k in G:
        g = G[k]
        print(f"{k:6s} {g['psnr'].mean():7.3f} {g['lpips'].mean():7.4f} {np.nanmean(g['cd']):8.3f} {g['ef'].mean():6.3f} | " + " / ".join(f"{g['psnr'][levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {g['psnr'][hard].mean():.2f} | {g['psnr'][ai]:.2f}")
    rng = np.random.RandomState(0)
    for k in ("ref", "clean", "rough", "wrong"):
        out = []
        for nm, mk in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L1", levels == 1), ("L2", levels == 2), ("hard", hard)):
            d = (G[k]["psnr"] - G["none"]["psnr"])[mk]
            lo, hi = boot(d, rng)
            out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  {k} - none PSNR: " + " | ".join(out) + f" | LPIPS {np.mean(G[k]['lpips'] - G['none']['lpips']):+.4f} Chamfer {np.nanmean(G[k]['cd'] - G['none']['cd']):+.2f}", flush=True)
    np.savez(os.path.join(a.out, "sketch_amt.npz"), tnames=np.array(tnames), levels=levels, hard=hard, **{f"{k}_{q}": G[k][q] for k in G for q in G[k]})


if __name__ == "__main__":
    main()
