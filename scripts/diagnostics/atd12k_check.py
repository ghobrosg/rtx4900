"""Zero-shot evaluation on the ATD-12K test set (RESEARCH_LOG.md section 24). No training.

usage: python -I scripts/diagnostics/atd12k_check.py ATD12K_DATA_DIR [--runs runs] [--n 2000] [--out OUT_DIR]
  ATD12K_DATA_DIR contains datasets/test_2k_540p/<triplet>/frame{1,2,3}.png and datasets/test_2k_annotations/<triplet>/<triplet>.json
  (extracted from the authors' atd_12k.zip).

Methods (target = frame2): frame average; training-free warp blends with vanilla TSKH432-M flow (scale 0) and vanilla spring540-M flow (scale 1);
the image-only A; B_flow20_aug (spring flow, scale 1); the control; Model C. Metrics: PSNR / SSIM / LPIPS on the full 960x540 frame and PSNR on the
annotated motion region of interest (given in 1920x1080 coordinates, halved here). Breakdowns by difficulty level and by motion type; paired
bootstrap CIs over triplets. Per-triplet values are written to OUT_DIR/atd12k_per_triplet.csv.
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
sys.path.insert(0, os.path.join(HERE, "..", "..", "inference"))
sys.path.insert(0, HERE)
from animerun_check import boot, raft_variants, sample  # noqa: E402
from models.frame_interp.metrics import psnr, ssim  # noqa: E402
from models.frame_interp.searaft import estimate_flow, load_searaft  # noqa: E402
from models.frame_interp.splatting import midpoint_images  # noqa: E402


def load_rgb(path):
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., :3].astype(np.float32) / 255.0
    return torch.from_numpy(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def chamfer(pred, gt):
    """Symmetric Chamfer distance (px, sum of the two directed mean distances) between the Canny edge maps of prediction and target (1x3xHxW in [0,1])."""
    def edges(t):
        a = (t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        return cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 100, 200) > 0
    ep, eg = edges(pred), edges(gt)
    if not ep.any() or not eg.any():
        return float("nan")
    dp = cv2.distanceTransform((~ep).astype(np.uint8), cv2.DIST_L2, 3)  # distance to the nearest predicted edge pixel
    dg = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 3)  # distance to the nearest target edge pixel
    return float(dg[ep].mean() + dp[eg].mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--runs", default="runs")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--out", default="atd12k_out")
    p.add_argument("--extra_gen", nargs="*", default=[], metavar="NAME=CKPT",
                   help="additional generator checkpoints (path relative to --runs); Model C type checkpoints bring their own SEA-RAFT")
    p.add_argument("--skip_spring", action="store_true",
                   help="skip the spring540-M warp blend and B_flow20_aug (slow, already evaluated in section 24)")
    a = p.parse_args()
    import lpips
    from common import Interpolator
    dev = torch.device("cuda")
    base = os.path.join(a.data, "datasets")
    names = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    names = sample(names, a.n)
    ann = {n: json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json"))) for n in names}
    print(f"{len(names)} triplets\n")

    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    variants = raft_variants(a.runs)
    wanted = ("TSKH432-M original, s0",) if a.skip_spring else ("TSKH432-M original, s0", "spring540-M, s1 (our pipeline)")
    rafts = {n: load_searaft(dev, cfg=variants[n]["cfg"], hf_id=variants[n]["hf"], scale=variants[n]["scale"]) for n in wanted}
    gens = {"A": "A/best.pth", "B_flow20_aug (spring flow)": "B_flow20_aug/best.pth", "Control (TSKH432-M frozen)": "C_control_tskh432/best.pth",
            "Model C (TSKH432-M tuned)": "C_tskh432/best.pth"}
    if a.skip_spring:
        del gens["B_flow20_aug (spring flow)"]
    for spec in a.extra_gen:
        nm, pth = spec.split("=", 1)
        gens[nm] = pth
    interps = {n: Interpolator(os.path.join(a.runs, pth), dev) for n, pth in gens.items()}
    blends = [("Warp blend TSKH432-M", wanted[0])] + ([] if a.skip_spring else [("Warp blend spring540-M", wanted[1])])
    methods = ["Average", *[b[0] for b in blends], *gens]
    rows = {m: {"psnr": [], "ssim": [], "lpips": [], "roi": [], "cd": []} for m in methods}
    for idx, n in enumerate(names):
        i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        r = ann[n]["motion_RoI"]
        x0, y0 = int(r["x"] / 2), int(r["y"] / 2)
        x1, y1 = min(gt.shape[-1], x0 + max(int(r["width"] / 2), 8)), min(gt.shape[-2], y0 + max(int(r["height"] / 2), 8))
        preds = {"Average": 0.5 * (i0 + i1)}
        with torch.no_grad():
            for nm, key in blends:
                f01, f10 = estimate_flow(rafts[key], i0, i1), estimate_flow(rafts[key], i1, i0)
                w0, w1 = midpoint_images(i0, i1, f01, f10)
                preds[nm] = (0.5 * (w0 + w1)).clamp(0, 1)
            for nm, it in interps.items():
                preds[nm] = it(i0, i1)
            for nm, pr in preds.items():
                rows[nm]["psnr"].append(psnr(pr, gt, reduce=False).item())
                rows[nm]["ssim"].append(ssim(pr, gt, reduce=False).item())
                rows[nm]["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                rows[nm]["roi"].append(psnr(pr[..., y0:y1, x0:x1], gt[..., y0:y1, x0:x1], reduce=False).item())
                rows[nm]["cd"].append(chamfer(pr, gt))
        if (idx + 1) % 200 == 0:
            print(f"  {idx + 1}/{len(names)}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "atd12k_per_triplet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet", "level", "motion_type", "behavior"] + [f"{m}|{q}" for m in methods for q in ("psnr", "ssim", "lpips", "roi", "cd")])
        for i, n in enumerate(names):
            w.writerow([n, ann[n]["level"], ann[n]["general_motion_type"], ann[n]["behavior"]] + [rows[m][q][i] for m in methods for q in ("psnr", "ssim", "lpips", "roi", "cd")])

    level = np.array([ann[n]["level"] for n in names])
    mtype = np.array([ann[n]["general_motion_type"] for n in names])
    print(f"\nlevels present: {dict(zip(*np.unique(level, return_counts=True)))}; motion types: {dict(zip(*np.unique(mtype, return_counts=True)))}")
    print(f"\n{'method':30s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} {'RoI PSNR':>9s} {'Chamfer':>8s} | PSNR by level " + " / ".join(f"L{l}" for l in np.unique(level)))
    for m in methods:
        pm = np.array(rows[m]["psnr"])
        print(f"{m:30s} {pm.mean():7.3f} {np.mean(rows[m]['ssim']):7.4f} {np.mean(rows[m]['lpips']):7.4f} {np.mean(rows[m]['roi']):9.3f} {np.nanmean(rows[m]['cd']):8.3f} | "
              + " / ".join(f"{pm[level == l].mean():.2f}" for l in np.unique(level)))
    rng = np.random.RandomState(0)
    pairs = [("Model C (TSKH432-M tuned)", "Warp blend TSKH432-M"), ("Model C (TSKH432-M tuned)", "Warp blend spring540-M"),
             ("Model C (TSKH432-M tuned)", "A"), ("Model C (TSKH432-M tuned)", "Control (TSKH432-M frozen)"),
             ("B_flow20_aug (spring flow)", "Model C (TSKH432-M tuned)"), ("B_flow20_aug (spring flow)", "A")]
    for nm in a.extra_gen:  # pairs for the animation-trained models, named NAME=ckpt on the command line
        nm = nm.split("=", 1)[0]
        pairs += [(nm, "Warp blend TSKH432-M"), (nm, "A"), (nm, "Control (TSKH432-M frozen)"), (nm, "Model C (TSKH432-M tuned)")]
    if "A_atd" in rows and "B_atd_frozen" in rows:
        pairs += [("B_atd_frozen", "A_atd"), ("A_atd", "A")]
    pairs = [(x, y) for x, y in dict.fromkeys(pairs) if x in rows and y in rows]
    print("\npaired differences (first minus second; PSNR dB / LPIPS; 95% bootstrap CI over triplets; win = first better):")
    for x, y in pairs:
        dp = np.array(rows[x]["psnr"]) - np.array(rows[y]["psnr"])
        dl = np.array(rows[x]["lpips"]) - np.array(rows[y]["lpips"])
        lo, hi = boot(dp, rng)
        llo, lhi = boot(dl, rng)
        by = " / ".join(f"L{l} {dp[level == l].mean():+.2f}" for l in np.unique(level))
        print(f"  {x} - {y}: PSNR {dp.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] win {100 * (dp > 0).mean():.0f}% | LPIPS {dl.mean():+.4f} [{llo:+.4f}, {lhi:+.4f}] | by level: {by}")


if __name__ == "__main__":
    main()
