"""Run published interpolation models on the ATD-12K test set with OUR protocol (RESEARCH_LOG.md section 29). No training.

usage: python -I scripts/diagnostics/external_baselines.py ATD12K_DATA_DIR --amt_dir ../external/AMT [--models S,L,G] [--n 2000] [--out OUT_DIR]
                                                           [--ours OUR_PER_TRIPLET_CSV]

AMT (github.com/MCG-NKU/AMT, CC BY-NC 4.0, weights lalala125/AMT on Hugging Face; trained on Vimeo-90K): input frame1 and frame3, target frame2, time 1/2,
frames padded to a multiple of 16 exactly as in the AMT demo. Metrics as in atd12k_check.py: PSNR / SSIM / LPIPS (AlexNet) on the full 960x540 frame, PSNR on
the annotated motion region, edge Chamfer distance. Per-triplet values go to OUT_DIR/external_per_triplet.csv. With --ours (the per-triplet CSV written by
atd12k_check.py for the same triplets) the paired differences between each external model and each of our models are printed, with bootstrap CIs.
The third-party code is imported from --amt_dir at run time; it is not part of this repository.
"""
import argparse
import csv
import json
import os
import sys
import typing

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import chamfer, load_rgb  # noqa: E402
from animerun_check import boot, sample  # noqa: E402
from models.frame_interp.metrics import psnr, ssim  # noqa: E402


def edge_f(pred, gt, tol=2):
    """Edge F-score at a `tol` px tolerance between the Canny edge maps of prediction and target, and the ratio of predicted to target edge pixels (a count-matched
    companion to the Chamfer distance, which can be lowered by deleting edges). Inputs 1x3xHxW in [0, 1]."""
    def edges(t):
        a = (t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        return cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 100, 200) > 0
    ep, eg = edges(pred), edges(gt)
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    dg, dp = cv2.dilate(eg.astype(np.uint8), k) > 0, cv2.dilate(ep.astype(np.uint8), k) > 0
    prec, rec = (ep & dg).sum() / max(ep.sum(), 1), (eg & dp).sum() / max(eg.sum(), 1)
    return float(2 * prec * rec / (prec + rec + 1e-9)), float(ep.sum() / max(eg.sum(), 1))


def load_amt(amt_dir, size, dev):
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    sys.path.insert(0, amt_dir)
    from utils.build_utils import build_from_cfg  # AMT's own package
    cfg = OmegaConf.load(os.path.join(amt_dir, "cfgs", f"AMT-{size}.yaml")).network
    model = build_from_cfg(cfg)
    # the released checkpoints pickle a typing.OrderedDict; allow exactly that type and keep the safe loader (weights_only) for everything else
    with torch.serialization.safe_globals([typing.OrderedDict]):
        ckpt = torch.load(hf_hub_download("lalala125/AMT", f"amt-{size.lower()}.pth"), map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(dev).eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--models", default="S,L,G")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--out", default="external_out")
    p.add_argument("--ours", default=None)
    p.add_argument("--ft", nargs="*", default=[], metavar="NAME=SIZE:CKPT", help="fine-tuned AMT state dicts (scripts/finetune_amt.py), e.g. AMT-S_atd=S:runs/AMT-S_atd/best.pth")
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    sizes = a.models.split(",")
    base = os.path.join(a.data, "datasets")
    names = sample(sorted(os.listdir(os.path.join(base, "test_2k_540p"))), a.n)
    ann = {n: json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json"))) for n in names}
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    models = {f"AMT-{s}": load_amt(amt_dir, s, dev) for s in sizes if s}
    for spec in a.ft:
        nm, rest = spec.split("=", 1)
        size, pth = rest.split(":", 1)
        m = load_amt(amt_dir, size, dev)
        m.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
        models[nm] = m.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    embt = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    rows = {m: {"psnr": [], "ssim": [], "lpips": [], "roi": [], "cd": [], "ef": [], "ecount": []} for m in models}
    print(f"{len(names)} triplets, models {list(models)}", flush=True)
    for idx, n in enumerate(names):
        i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        r = ann[n]["motion_RoI"]
        x0, y0 = int(r["x"] / 2), int(r["y"] / 2)
        x1, y1 = min(gt.shape[-1], x0 + max(int(r["width"] / 2), 8)), min(gt.shape[-2], y0 + max(int(r["height"] / 2), 8))
        padder = InputPadder(i0.shape, 16)
        a0, a1 = padder.pad(i0, i1)
        with torch.no_grad():
            for m, model in models.items():
                pr = padder.unpad(model(a0, a1, embt, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                rows[m]["psnr"].append(psnr(pr, gt, reduce=False).item())
                rows[m]["ssim"].append(ssim(pr, gt, reduce=False).item())
                rows[m]["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                rows[m]["roi"].append(psnr(pr[..., y0:y1, x0:x1], gt[..., y0:y1, x0:x1], reduce=False).item())
                rows[m]["cd"].append(chamfer(pr, gt))
                ef, ec = edge_f(pr, gt)
                rows[m]["ef"].append(ef)
                rows[m]["ecount"].append(ec)
        if (idx + 1) % 200 == 0:
            print(f"  {idx + 1}/{len(names)}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "external_per_triplet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet", "level", "motion_type"] + [f"{m}|{q}" for m in models for q in ("psnr", "ssim", "lpips", "roi", "cd", "ef", "ecount")])
        for i, n in enumerate(names):
            w.writerow([n, ann[n]["level"], ann[n]["general_motion_type"]] + [rows[m][q][i] for m in models for q in ("psnr", "ssim", "lpips", "roi", "cd", "ef", "ecount")])
    level = np.array([ann[n]["level"] for n in names])
    print(f"\n{'method':12s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} {'RoI PSNR':>9s} {'Chamfer':>8s} {'EdgeF':>6s} {'EdgeN':>6s} | PSNR by level " + " / ".join(f"L{l}" for l in np.unique(level)))
    for m in models:
        pm = np.array(rows[m]["psnr"])
        print(f"{m:12s} {pm.mean():7.3f} {np.mean(rows[m]['ssim']):7.4f} {np.mean(rows[m]['lpips']):7.4f} {np.mean(rows[m]['roi']):9.3f} {np.nanmean(rows[m]['cd']):8.3f} {np.mean(rows[m]['ef']):6.3f} {np.mean(rows[m]['ecount']):6.3f} | "
              + " / ".join(f"{pm[level == l].mean():.2f}" for l in np.unique(level)))
    ref = "AMT-S_base"
    if ref in rows:  # paired differences of every other arm against the reference arm (loss study, RESEARCH_LOG.md section 43)
        rng0 = np.random.RandomState(0)
        print(f"\npaired differences against {ref} (arm minus reference; 95% bootstrap CI over triplets):")
        for m in rows:
            if m == ref:
                continue
            out = []
            for q, fmt in (("psnr", "+.3f"), ("lpips", "+.4f"), ("cd", "+.3f"), ("ef", "+.4f")):
                d = np.array(rows[m][q]) - np.array(rows[ref][q])
                d = d[~np.isnan(d)]
                lo, hi = boot(d, rng0)
                out.append(f"{q} {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            print(f"  {m}: " + " | ".join(out) + f" | EdgeN {np.mean(rows[m]['ecount']):.3f}")
    if a.ours:
        ours = {r["triplet"]: r for r in csv.DictReader(open(a.ours))}
        keys = [k[:-5] for k in next(iter(ours.values())) if k.endswith("|psnr")]
        keys = [k for k in keys if k in ("A", "Control (TSKH432-M frozen)", "Model C (TSKH432-M tuned)", "A_atd", "B_atd_frozen", "Warp blend TSKH432-M")]
        rng = np.random.RandomState(0)
        print("\npaired differences, external minus ours (PSNR dB / LPIPS; 95% bootstrap CI over triplets):")
        for m in models:
            for k in keys:
                dp = np.array([rows[m]["psnr"][i] - float(ours[n][f"{k}|psnr"]) for i, n in enumerate(names)])
                dl = np.array([rows[m]["lpips"][i] - float(ours[n][f"{k}|lpips"]) for i, n in enumerate(names)])
                lo, hi = boot(dp, rng)
                llo, lhi = boot(dl, rng)
                print(f"  {m} - {k}: PSNR {dp.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | LPIPS {dl.mean():+.4f} [{llo:+.4f}, {lhi:+.4f}]")


if __name__ == "__main__":
    main()
