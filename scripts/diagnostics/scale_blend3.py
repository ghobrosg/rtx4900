"""E1 of RESEARCH_LOG.md section 73: a third (quarter-size) scale in the motion-map blend. Baseline = the two-scale blend of section 70 (t0 = 12, w = 8).
out = (1 - m1) * s1 + m1 * ((1 - m2) * s0.5 + m2 * s0.25); m1 = clip((mag - 12) / 8), m2 = clip((mag - t1) / w2) with mag the blurred mean flow length of AMT at scale 1.
(t1, w2) in {24, 32, 48} x {8, 16} chosen on 500 validation triplets (PSNR subject to Chamfer within +0.3 of the two-scale blend), applied unchanged to the 2,000 test triplets.
usage: python -I scripts/diagnostics/scale_blend3.py ATD12K_DATA --amt_dir models/AMT --ckpt CKPT --out DIR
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

GRID = list(itertools.product([24, 32, 48], [8, 16]))
T0, W0, CD_SLACK = 12.0, 8.0, 0.3


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    val = [(va_ds[i]["i0"], va_ds[i]["gt"], va_ds[i]["i1"]) for i in range(len(va_names))]
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
    sc = np.array([sl[n] for n in tnames])
    hard = sc <= np.sort(sc)[len(tnames) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)

    def run(i0, i1):
        with torch.no_grad():
            p1 = InputPadder(i0.shape, 16)
            a0, a1 = p1.pad(i0, i1)
            o = model(a0, a1, emb, scale_factor=1.0, eval=False)
            s1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
            mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
            p5 = InputPadder(i0.shape, 32)
            b0, b1 = p5.pad(i0, i1)
            s5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
            p25 = InputPadder(i0.shape, 64)
            c0, c1 = p25.pad(i0, i1)
            s25 = p25.unpad(model(c0, c1, emb, scale_factor=0.25, eval=True)["imgt_pred"]).clamp(0, 1)
        k = int(6 * 8) | 1
        mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev)
        return s1, s5, s25, mag

    def mix(s1, s5, s25, mag, t1=None, w2=None):
        m1 = ((mag - T0) / W0).clamp(0, 1)[None, None]
        low = s5 if t1 is None else (1 - ((mag - t1) / w2).clamp(0, 1)[None, None]) * s5 + ((mag - t1) / w2).clamp(0, 1)[None, None] * s25
        return (1 - m1) * s1 + m1 * low

    def met(pr, gt):
        with torch.no_grad():
            return dict(psnr=psnr(pr, gt, reduce=False).item(), lpips=lp(pr * 2 - 1, gt * 2 - 1).item(), cd=chamfer(pr, gt), ef=edge_f(pr, gt)[0])

    V = {k: [] for k in ["s1", "base"] + [f"g{t}_{w}" for t, w in GRID]}
    for i0, gt, i1 in val:
        i0, gt, i1 = (t[None].to(dev) for t in (i0, gt, i1))
        s1, s5, s25, mag = run(i0, i1)
        V["s1"].append(met(s1, gt))
        V["base"].append(met(mix(s1, s5, s25, mag), gt))
        for t, w in GRID:
            V[f"g{t}_{w}"].append(met(mix(s1, s5, s25, mag, t, w), gt))
    g = lambda k, q: np.array([r[q] for r in V[k]])
    cdb = np.nanmean(g("base", "cd"))
    feas = [(t, w) for t, w in GRID if np.nanmean(g(f"g{t}_{w}", "cd")) <= cdb + CD_SLACK]
    best = max(feas, key=lambda tw: g(f"g{tw[0]}_{tw[1]}", "psnr").mean()) if feas else None
    print(f"validation PSNR: scale 1 {g('s1', 'psnr').mean():.3f}, two-scale blend {g('base', 'psnr').mean():.3f}; third-scale grid " + ", ".join(f"({t},{w}) {g(f'g{t}_{w}', 'psnr').mean():.3f}" for t, w in GRID) + f"; chosen {best}", flush=True)
    T = {k: [] for k in ("s1", "base", "three")}
    for n in tnames:
        i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        s1, s5, s25, mag = run(i0, i1)
        T["s1"].append(met(s1, gt))
        T["base"].append(met(mix(s1, s5, s25, mag), gt))
        T["three"].append(met(mix(s1, s5, s25, mag, *best) if best else mix(s1, s5, s25, mag), gt))
    G = lambda k, q: np.array([r[q] for r in T[k]])
    print(f"{'setting':8s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard")
    for k in T:
        print(f"{k:8s} {G(k, 'psnr').mean():7.3f} {G(k, 'lpips').mean():7.4f} {np.nanmean(G(k, 'cd')):8.3f} {G(k, 'ef').mean():6.3f} | " + " / ".join(f"{G(k, 'psnr')[levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {G(k, 'psnr')[hard].mean():.2f}")
    rng = np.random.RandomState(0)
    for new, ref in (("three", "base"), ("three", "s1")):
        out = []
        for nm, mk in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L1", levels == 1), ("L2", levels == 2), ("hard", hard)):
            d = (G(new, "psnr") - G(ref, "psnr"))[mk]
            lo, hi = boot(d, rng)
            out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  {new} - {ref} PSNR: " + " | ".join(out) + f" | Chamfer {np.nanmean(G(new, 'cd') - G(ref, 'cd')):+.2f} LPIPS {np.mean(G(new, 'lpips') - G(ref, 'lpips')):+.4f}", flush=True)
    np.savez(os.path.join(a.out, "scale_blend3.npz"), tnames=np.array(tnames), levels=levels, hard=hard, **{f"{k}_{q}": G(k, q) for k in T for q in ("psnr", "lpips", "cd", "ef")})


if __name__ == "__main__":
    main()
