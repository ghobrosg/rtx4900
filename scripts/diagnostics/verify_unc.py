"""Checks on the --unc cache for the first 64 train triplets (RESEARCH_LOG.md section 8).

usage: python scripts/diagnostics/verify_unc.py VIMEO_ROOT CACHE OUT.png

Checks: format and finiteness; whether uncertainty is higher at motion boundaries (flow-gradient magnitude is
a proxy, NOT ground truth); that estimate_flow and estimate_flow_unc return the same flow; and that recomputed
uncertainty matches the cache. Writes a figure: I0 | flow | uncertainty | flow-gradient. Needs a CUDA GPU.
"""
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, ROOT)
from models.frame_interp.searaft import estimate_flow, estimate_flow_unc, load_searaft
from models.frame_interp.vimeo90k import flow_path, load_rgb, unc_path


def grad_mag(f):  # f: 2xHxW
    gx = np.abs(np.diff(f, axis=2, prepend=f[:, :, :1])).sum(0)
    gy = np.abs(np.diff(f, axis=1, prepend=f[:, :1])).sum(0)
    return gx + gy


def main():
    vimeo, cache, out = sys.argv[1], sys.argv[2], sys.argv[3]
    ids = [l.strip() for l in open(os.path.join(vimeo, "tri_trainlist.txt")) if l.strip()][:64]
    U = np.stack([np.load(unc_path(cache, t)) for t in ids])
    Fl = np.stack([np.load(flow_path(cache, t)) for t in ids])
    u = U.astype(np.float32)
    print("unc shape", U.shape, "dtype", U.dtype, "finite", bool(np.isfinite(U).all()))
    print(f"unc: min {u.min():.2f}  p1 {np.percentile(u, 1):.2f}  median {np.median(u):.2f}  p99 {np.percentile(u, 99):.2f}  max {u.max():.2f}")
    print(f"float16 inf: {int(np.isinf(U).sum())}, exact zeros: {float((U == 0).mean()):.4f}")

    diffs, corrs = [], []
    for k in range(len(ids)):
        g, lb = grad_mag(Fl[k, :2].astype(np.float32)), u[k, 0]
        diffs.append(lb[g >= np.percentile(g, 95)].mean() - lb[g <= np.percentile(g, 50)].mean())
        corrs.append(np.corrcoef(g.ravel(), lb.ravel())[0, 1])
    print(f"mean unc at top-5% flow-gradient pixels minus bottom-50%: {np.mean(diffs):+.3f}")
    print(f"frames with higher unc at boundaries: {sum(d > 0 for d in diffs)}/{len(diffs)};  mean Pearson r = {np.mean(corrs):.3f}")

    dev = torch.device("cuda")
    m = load_searaft(dev)
    chunk = ids[:8]
    ld = lambda k: torch.stack([load_rgb(os.path.join(vimeo, "sequences", t, f"im{k}.png")) for t in chunk]).to(dev)
    i0, i1 = ld(1), ld(3)
    with torch.no_grad():
        f_old = estimate_flow(m, i0, i1)
        f_new, lb = estimate_flow_unc(m, i0, i1)
    cached = torch.from_numpy(Fl[:8, :2].astype(np.float32)).to(dev)
    print("max |estimate_flow - estimate_flow_unc flow|:", (f_old - f_new).abs().max().item())
    print("max |estimate_flow - cached flow| (fp16 rounding expected):", (f_old - cached).abs().max().item())
    print("max |recomputed unc - cached unc|:", (lb[:, 0].cpu() - torch.from_numpy(u[:8, 0])).abs().max().item())

    sys.path.insert(0, os.path.join(ROOT, "models", "SEA-RAFT", "core"))
    from utils.flow_viz import flow_to_image
    k = 0
    img = (load_rgb(os.path.join(vimeo, "sequences", ids[k], "im1.png")).permute(1, 2, 0).numpy() * 255).astype(np.uint8)[:, :, ::-1]
    fv = flow_to_image(Fl[k, :2].astype(np.float32).transpose(1, 2, 0), convert_to_bgr=True)
    lbk = u[k, 0]
    ub = np.clip((lbk - np.percentile(lbk, 1)) / (np.percentile(lbk, 99) - np.percentile(lbk, 1) + 1e-8), 0, 1)
    gk = grad_mag(Fl[k, :2].astype(np.float32))
    gv = np.clip(gk / (np.percentile(gk, 99) + 1e-8), 0, 1)
    jet = lambda x: cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_JET)
    cv2.imwrite(out, np.concatenate([img, fv, jet(ub), jet(gv)], 1))
    print("figure:", out)


if __name__ == "__main__":
    main()
