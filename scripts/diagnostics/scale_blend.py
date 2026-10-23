"""Spatially adaptive input scale (RESEARCH_LOG.md section 70): per-pixel blend of AMT at scale 1 and scale 0.5 by a motion mask, versus scale 1, scale 0.5 and the per-triplet policy of section 59.

Mask m = clip((G_sigma8 * |flow|  - t0) / w, 0, 1), |flow| = mean over AMT's flow hypotheses of the length of the flow from the middle frame to frame 1 (scale 1, padded size, unpadded afterwards).
out = (1 - m) * AMT(scale 1) + m * AMT(scale 0.5). t0 in {4, 8, 12, 16, 24}, w in {8, 16}, chosen on 500 validation triplets (PSNR subject to Chamfer within +0.3 of scale 1), applied unchanged to test.
usage: python -I scripts/diagnostics/scale_blend.py ATD12K_DATA --amt_dir models/AMT --ckpts head=runs/..../last.pth,gan003=runs/.../last.pth --proxy ../overnight/atd_difficulty.csv --out OUT_DIR
"""
import argparse
import csv
import itertools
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
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402

TAUS = [0, 2, 4, 6, 8, 10, 12, 15, 20, 30, 1e9]
GRID = list(itertools.product([4, 8, 12, 16, 24], [8, 16]))
CD_SLACK = 0.3


def gauss(x, sigma):
    k = int(6 * sigma) | 1
    return torch.from_numpy(cv2.GaussianBlur(x.cpu().numpy(), (k, k), sigma)).to(x.device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpts", required=True)
    p.add_argument("--proxy", required=True)
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--size", default="S", choices=["S", "L", "G"])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    proxy = {(r[0], r[1]): float(r[2]) for r in csv.reader(open(a.proxy)) if r[0] in ("train", "test")}
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    val = [(va_ds[i]["i0"], va_ds[i]["gt"], va_ds[i]["i1"], proxy[("train", n)]) for i, n in enumerate(va_names)]
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))[: a.n_test]
    levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
    sc = np.array([sl[n] for n in tnames])
    hard = sc <= np.sort(sc)[len(tnames) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)

    def triplet_outputs(i0, i1):
        with torch.no_grad():
            p1 = InputPadder(i0.shape, 16)
            a0, a1 = p1.pad(i0, i1)
            o = model(a0, a1, emb, scale_factor=1.0, eval=False)
            pr1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
            mag = o["flow0_pred"][0].norm(dim=2).mean(1)  # (b, h, w): mean over the flow hypotheses of the flow length
            mag = p1.unpad(mag[:, None])[0, 0]
            p5 = InputPadder(i0.shape, 32)
            b0, b1 = p5.pad(i0, i1)
            pr5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
        return pr1, pr5, gauss(mag, 8)

    def metrics(pr, gt):
        with torch.no_grad():
            return dict(psnr=psnr(pr, gt, reduce=False).item(), lpips=lp(pr * 2 - 1, gt * 2 - 1).item(), cd=chamfer(pr, gt), ef=edge_f(pr, gt)[0])

    def mask(mag, t0, w):
        return ((mag - t0) / w).clamp(0, 1)[None, None]

    for spec in a.ckpts.split(","):
        name, path = spec.split("=", 1)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        V = {k: [] for k in ["s1", "s05"] + [f"g{t}_{w}" for t, w in GRID]}
        for i0, gt, i1, _ in val:
            i0, gt, i1 = (t[None].to(dev) for t in (i0, gt, i1))
            pr1, pr5, mag = triplet_outputs(i0, i1)
            V["s1"].append(metrics(pr1, gt))
            V["s05"].append(metrics(pr5, gt))
            for t, w in GRID:
                m = mask(mag, t, w)
                V[f"g{t}_{w}"].append(metrics((1 - m) * pr1 + m * pr5, gt))
        vp = np.array([v[3] for v in val])
        g = lambda k, q: np.array([r[q] for r in V[k]])
        cd1 = np.nanmean(g("s1", "cd"))
        feas = [(t, w) for t, w in GRID if np.nanmean(g(f"g{t}_{w}", "cd")) <= cd1 + CD_SLACK]
        best = max(feas, key=lambda tw: g(f"g{tw[0]}_{tw[1]}", "psnr").mean()) if feas else None
        taus_ok = [t for t in TAUS if np.nanmean(np.where(vp >= t, g("s05", "cd"), g("s1", "cd"))) <= cd1 + CD_SLACK]
        tau_c = max(taus_ok, key=lambda t: np.where(vp >= t, g("s05", "psnr"), g("s1", "psnr")).mean()) if taus_ok else 1e9
        unc = max(GRID, key=lambda tw: g(f"g{tw[0]}_{tw[1]}", "psnr").mean())
        vb = g(f"g{best[0]}_{best[1]}", "psnr").mean() if best else float("nan")
        print(f"\n=== {name}: validation PSNR scale 1 {g('s1', 'psnr').mean():.3f}, scale 0.5 {g('s05', 'psnr').mean():.3f}; chosen blend (t0, w) = {best}, validation PSNR {vb:.3f} (unconstrained best {unc}); policy tau (constrained) = {tau_c:g}", flush=True)
        T = {k: [] for k in ("s1", "s05", "policy", "blend")}
        shares = []
        for n in tnames:
            i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
            pr1, pr5, mag = triplet_outputs(i0, i1)
            T["s1"].append(metrics(pr1, gt))
            T["s05"].append(metrics(pr5, gt))
            T["policy"].append(T["s05"][-1] if proxy[("test", n)] >= tau_c else T["s1"][-1])
            m = mask(mag, *best) if best else torch.zeros(1, 1, *pr1.shape[-2:], device=dev)
            shares.append(float(m.mean()))
            T["blend"].append(metrics((1 - m) * pr1 + m * pr5, gt))
        G = lambda k, q: np.array([r[q] for r in T[k]])
        print(f"mean mask share on test: {np.mean(shares):.3f}")
        print(f"{'setting':10s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard")
        for k in T:
            print(f"{k:10s} {G(k, 'psnr').mean():7.3f} {G(k, 'lpips').mean():7.4f} {np.nanmean(G(k, 'cd')):8.3f} {G(k, 'ef').mean():6.3f} | " + " / ".join(f"{G(k, 'psnr')[levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {G(k, 'psnr')[hard].mean():.2f}")
        rng = np.random.RandomState(0)
        for new, ref in (("blend", "s1"), ("blend", "policy"), ("policy", "s1")):
            out = []
            for nm, mk in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L1", levels == 1), ("L2", levels == 2), ("hard", hard)):
                d = (G(new, "psnr") - G(ref, "psnr"))[mk]
                lo, hi = boot(d, rng)
                out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
            print(f"  {new} - {ref} PSNR: " + " | ".join(out) + f" | Chamfer {np.nanmean(G(new, 'cd') - G(ref, 'cd')):+.2f} LPIPS {np.mean(G(new, 'lpips') - G(ref, 'lpips')):+.4f}", flush=True)
        np.savez(os.path.join(a.out, f"scale_blend_{name}.npz"), tnames=np.array(tnames), levels=levels, hard=hard, **{f"{k}_{q}": G(k, q) for k in T for q in ("psnr", "lpips", "cd", "ef")})


if __name__ == "__main__":
    main()
