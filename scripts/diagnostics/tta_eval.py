"""E4 of RESEARCH_LOG.md section 74: test-time augmentation for the midpoint model. Inference only, no parameters to tune.
Variants: original pair, horizontally flipped pair (prediction flipped back), time-reversed pair (frames swapped; the midpoint is symmetric), both. The four predictions are averaged.
Reported on the 2,000 ATD-12K test triplets for AMT-S (headline fine-tune): scale 1 and the two-scale motion-map blend of section 70 (t0 = 12, w = 8), each with and without the averaging; per level and on the hard slice, paired CIs.
usage: python -I scripts/diagnostics/tta_eval.py ATD12K_DATA --amt_dir models/AMT --ckpt CKPT --out DIR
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--size", default="S")
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.eval()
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

    def one(i0, i1, scale, want_mag=False):
        div = int(round(16 / scale))
        pd = InputPadder(i0.shape, div)
        a0, a1 = pd.pad(i0, i1)
        o = model(a0, a1, emb, scale_factor=scale, eval=not want_mag)
        pr = pd.unpad(o["imgt_pred"]).clamp(0, 1)
        if not want_mag:
            return pr
        mag = pd.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
        return pr, mag

    def variants(i0, i1, scale, want_mag=False):
        outs, mag = [], None
        for hf in (False, True):
            for rev in (False, True):
                x0, x1 = (i0.flip(-1), i1.flip(-1)) if hf else (i0, i1)
                if rev:
                    x0, x1 = x1, x0
                if want_mag and not hf and not rev:
                    pr, mag = one(x0, x1, scale, True)
                else:
                    pr = one(x0, x1, scale)
                outs.append(pr.flip(-1) if hf else pr)
        return outs, mag

    def blend(s1, s5, mag):
        k = int(6 * 8) | 1
        m = ((torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev) - 12.0) / 8.0).clamp(0, 1)[None, None]
        return (1 - m) * s1 + m * s5

    def met(pr, gt):
        with torch.no_grad():
            return dict(psnr=psnr(pr, gt, reduce=False).item(), lpips=lp(pr * 2 - 1, gt * 2 - 1).item(), cd=chamfer(pr, gt), ef=edge_f(pr, gt)[0])

    T = {k: [] for k in ("s1", "tta_s1", "blend", "tta_blend")}
    with torch.no_grad():
        for n in tnames:
            i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
            v1, mag = variants(i0, i1, 1.0, True)
            v5, _ = variants(i0, i1, 0.5)
            s1, s5 = v1[0], v5[0]
            t1, t5 = torch.stack(v1).mean(0), torch.stack(v5).mean(0)
            T["s1"].append(met(s1, gt))
            T["tta_s1"].append(met(t1, gt))
            T["blend"].append(met(blend(s1, s5, mag), gt))
            T["tta_blend"].append(met(blend(t1, t5, mag), gt))
    G = lambda k, q: np.array([r[q] for r in T[k]])
    print(f"{'setting':10s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard")
    for k in T:
        print(f"{k:10s} {G(k, 'psnr').mean():7.3f} {G(k, 'lpips').mean():7.4f} {np.nanmean(G(k, 'cd')):8.3f} {G(k, 'ef').mean():6.3f} | " + " / ".join(f"{G(k, 'psnr')[levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {G(k, 'psnr')[hard].mean():.2f}")
    rng = np.random.RandomState(0)
    for new, ref in (("tta_s1", "s1"), ("tta_blend", "blend")):
        out = []
        for nm, mk in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L2", levels == 2), ("hard", hard)):
            d = (G(new, "psnr") - G(ref, "psnr"))[mk]
            lo, hi = boot(d, rng)
            out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        dl, dc, de = G(new, "lpips") - G(ref, "lpips"), G(new, "cd") - G(ref, "cd"), G(new, "ef") - G(ref, "ef")
        print(f"  {new} - {ref} PSNR: " + " | ".join(out) + f" | LPIPS {dl.mean():+.4f} Chamfer {np.nanmean(dc):+.2f} EdgeF {de.mean():+.4f}", flush=True)
    np.savez(os.path.join(a.out, "tta.npz"), tnames=np.array(tnames), levels=levels, hard=hard, **{f"{k}_{q}": G(k, q) for k in T for q in ("psnr", "lpips", "cd", "ef")})


if __name__ == "__main__":
    main()
