"""Evaluate AMT models with an extra perceptual metric (DISTS) on two datasets (RESEARCH_LOG.md section 60). No training.

Datasets: `atd` = the 2,000 ATD-12K test triplets (960x540); `sakuga` = the held-out-video TEST triplets built from the Sakuga mirror (scripts/sakuga_build_triplets.py, split by source video, never used for
training any model evaluated here; 480p web video, three consecutive distinct drawings). Metrics per triplet: PSNR, LPIPS (AlexNet), DISTS (a different perceptual metric that none of our models was trained with),
Chamfer and edge F-score (fixed Canny thresholds), edge-count ratio. Paired bootstrap CIs of every model against the published model of the same size.

usage: python -I scripts/diagnostics/eval_models.py --dataset atd|sakuga --data ../atd12k_data --sakuga ../sakuga_triplets --amt_dir models/AMT --size S --models "published,plain=runs/..,ours=runs/.." --out OUT_DIR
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
from animerun_check import boot  # noqa: E402
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["atd", "sakuga"], required=True)
    p.add_argument("--data", default="../atd12k_data")
    p.add_argument("--sakuga", default="../sakuga_triplets")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--size", default="S")
    p.add_argument("--models", required=True, help="comma list: 'published' or NAME=checkpoint")
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import lpips
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dd = DISTS().to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    if a.dataset == "atd":
        base = os.path.join(a.data, "datasets", "test_2k_540p")
        names = sorted(os.listdir(base))[: a.n]
        paths = {n: [os.path.join(base, n, f"frame{k}.png") for k in (1, 2, 3)] for n in names}
    else:
        rows = [r for r in csv.DictReader(open(os.path.join(a.sakuga, "manifest.csv"))) if r["split"] == "test"]
        names = [r["triplet"] for r in rows][: a.n]
        paths = {n: [os.path.join(a.sakuga, "triplets", n, f"frame{k}.jpg") for k in (1, 2, 3)] for n in names}
    specs = [(s.split("=", 1)[0], s.split("=", 1)[1]) if "=" in s else (s, None) for s in a.models.split(",")]
    os.makedirs(a.out, exist_ok=True)
    R = {}
    print(f"{a.dataset}: {len(names)} triplets, AMT-{a.size}", flush=True)
    for name, ck in specs:
        model.load_state_dict(zs if ck is None else torch.load(ck, map_location="cpu", weights_only=True))
        model.eval()
        r = {q: [] for q in ("psnr", "lpips", "dists", "cd", "ef", "en")}
        with torch.no_grad():
            for n in names:
                i0, gt, i1 = (load_rgb(pth)[None].to(dev) for pth in paths[n])
                padder = InputPadder(i0.shape, 16)
                a0, a1 = padder.pad(i0, i1)
                pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                r["psnr"].append(psnr(pr, gt, reduce=False).item())
                r["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                r["dists"].append(dd(pr, gt).item())
                r["cd"].append(chamfer(pr, gt))
                f, c = edge_f(pr, gt)
                r["ef"].append(f)
                r["en"].append(c)
        R[name] = {q: np.array(v) for q, v in r.items()}
        print(f"{name:22s} PSNR {R[name]['psnr'].mean():7.3f} LPIPS {R[name]['lpips'].mean():.4f} DISTS {R[name]['dists'].mean():.4f} Chamfer {np.nanmean(R[name]['cd']):7.3f} EdgeF {R[name]['ef'].mean():.4f} EdgeN {R[name]['en'].mean():.3f}", flush=True)
    with open(os.path.join(a.out, f"eval_{a.dataset}_{a.size}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet"] + [f"{m}|{q}" for m in R for q in ("psnr", "lpips", "dists", "cd", "ef", "en")])
        for i, n in enumerate(names):
            w.writerow([n] + [R[m][q][i] for m in R for q in ("psnr", "lpips", "dists", "cd", "ef", "en")])
    if "published" in R:
        rng = np.random.RandomState(0)
        print("\npaired differences against the published model (95% bootstrap CI):")
        for m in R:
            if m == "published":
                continue
            out = []
            for q, fmt in (("psnr", "+.3f"), ("lpips", "+.4f"), ("dists", "+.4f"), ("cd", "+.2f"), ("ef", "+.4f")):
                d = R[m][q] - R["published"][q]
                lo, hi = boot(d[~np.isnan(d)], rng)
                out.append(f"{q} {np.nanmean(d):{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            print(f"  {m:20s} " + " | ".join(out))


if __name__ == "__main__":
    main()
