"""Stray-edge diagnostic and weight interpolation (RESEARCH_LOG.md section 75). No training.

Stray edge rate = share of the predicted Canny edge pixels that lie more than R px (default 3) from every target edge pixel (1 - edge precision at tolerance R);
the stray-mark counterpart to the Chamfer distance, which a model can lower without adding marks. Reported for all triplets and for the hard slice (the 200 test triplets with the lowest PSNR of B_atd_frozen).
Models: 'published', NAME=checkpoint, and NAME=interp|A|B|alpha (weights (1 - alpha) * A + alpha * B of two fine-tuned checkpoints of the same size).
usage: python -I scripts/diagnostics/stray_edges.py ATD12K_DATA --amt_dir models/AMT --split val|test --models "published,head=runs/..,adv=runs/..,mix50=interp|runs/..|runs/..|0.5" --out OUT_DIR
"""
import argparse
import csv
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
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402


def edges(t):
    a = (t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    return cv2.Canny(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), 100, 200) > 0


def stray(pred, gt, radius):
    ep, eg = edges(pred), edges(gt)
    if not ep.any():
        return float("nan")
    dg = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 3)
    return float((dg[ep] > radius).mean())


def interp(spec):
    _, pa, pb, al = spec.split("|")
    sa, sb = (torch.load(p, map_location="cpu", weights_only=True) for p in (pa, pb))
    al = float(al)
    return {k: ((1 - al) * sa[k].float() + al * sb[k].float()).to(sa[k].dtype) if sa[k].is_floating_point() else sa[k] for k in sa}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--models", required=True, help="comma list; interp spec is NAME=interp|CKPT_A|CKPT_B|ALPHA")
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--radius", type=float, default=3.0)
    p.add_argument("--size", default="S")
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    base = os.path.join(a.data, "datasets")
    if a.split == "val":
        _, names = split_atd(a.data, 500)
        ds = Atd12k(a.data, names, False)
        trip = [(ds[i]["i0"][None], ds[i]["gt"][None], ds[i]["i1"][None]) for i in range(len(names))]
        hard = np.zeros(len(names), bool)
    else:
        names = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
        trip = [tuple(load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None] for k in (1, 2, 3)) for n in names]
        trip = [(t[0], t[1], t[2]) for t in trip]
        sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
        sc = np.array([sl[n] for n in names])
        hard = sc <= np.sort(sc)[len(names) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)
    R = {}
    print(f"{a.split}: {len(names)} triplets, hard {hard.sum()}, AMT-{a.size}, radius {a.radius}", flush=True)
    specs = [(s.split("=", 1)[0], s.split("=", 1)[1]) if "=" in s else (s, None) for s in a.models.split(",")]
    for name, ck in specs:
        model.load_state_dict(zs if ck is None else (interp(ck) if ck.startswith("interp|") else torch.load(ck, map_location="cpu", weights_only=True)))
        model.eval()
        r = {q: [] for q in ("psnr", "lpips", "cd", "ef", "en", "stray")}
        with torch.no_grad():
            for t in trip:
                i0, gt, i1 = (x.to(dev) for x in t)
                padder = InputPadder(i0.shape, 16)
                a0, a1 = padder.pad(i0, i1)
                pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                r["psnr"].append(psnr(pr, gt, reduce=False).item())
                r["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                r["cd"].append(chamfer(pr, gt))
                f, c = edge_f(pr, gt)
                r["ef"].append(f)
                r["en"].append(c)
                r["stray"].append(stray(pr, gt, a.radius))
        R[name] = {q: np.array(v) for q, v in r.items()}
        s = R[name]
        line = f"{name:18s} PSNR {s['psnr'].mean():7.3f} LPIPS {s['lpips'].mean():.4f} Chamfer {np.nanmean(s['cd']):6.2f} EdgeF {s['ef'].mean():.4f} EdgeN {s['en'].mean():.3f} STRAY {np.nanmean(s['stray']):.4f}"
        if hard.any():
            line += f" | hard: PSNR {s['psnr'][hard].mean():.3f} Chamfer {np.nanmean(s['cd'][hard]):.2f} STRAY {np.nanmean(s['stray'][hard]):.4f}"
        print(line, flush=True)
    with open(os.path.join(a.out, f"stray_{a.split}_{a.size}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet"] + [f"{m}|{q}" for m in R for q in ("psnr", "lpips", "cd", "ef", "en", "stray")])
        for i, n in enumerate(names):
            w.writerow([n] + [R[m][q][i] for m in R for q in ("psnr", "lpips", "cd", "ef", "en", "stray")])
    ref = "head" if "head" in R else None
    if ref:
        rng = np.random.RandomState(0)
        print("\npaired differences against 'head' (95% bootstrap CI):")
        for m in R:
            if m == ref:
                continue
            out = []
            for q, fmt in (("psnr", "+.3f"), ("cd", "+.2f"), ("ef", "+.4f"), ("stray", "+.4f")):
                d = R[m][q] - R[ref][q]
                d = d[~np.isnan(d)]
                lo, hi = boot(d, rng)
                out.append(f"{q} {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            print(f"  {m:16s} " + " | ".join(out))


if __name__ == "__main__":
    main()
