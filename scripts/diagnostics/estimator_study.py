"""Estimator study across the 12 released SEA-RAFT checkpoints (RESEARCH_LOG.md section 23). No training.

usage: python -I scripts/diagnostics/estimator_study.py VIMEO_ROOT SINTEL_ROOT ANIMERUN_TEST_DIR [--ckpts all|name,...] [--out out.json]
                                                          [--n_sintel 200] [--n_vimeo 500] [--n_anim 150]

For every checkpoint it measures
  * Sintel EPE (n_sintel evenly spaced pairs per pass, clean and final, native size, input scale 0);
  * interpolation quality of the training-free warp blend (both frames splatted to the midpoint with that checkpoint's flows, averaged):
    PSNR / SSIM on Vimeo validation triplets at input scales 0 and 1, and on AnimeRun test triplets (colour and contour) at scale 0, plus
    the ground-truth EPE on AnimeRun;
  * label-free proxies on each target set: mean predicted uncertainty (the project's map), forward-backward error and photometric warp error.
Then it prints Spearman rank correlations across the checkpoints between predictors and the interpolation PSNR of the same domain.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import frames_of, load_img, prefix, read_flo as read_flo_anim, sample  # noqa: E402
from models.frame_interp.metrics import psnr, ssim  # noqa: E402
from models.frame_interp.searaft import estimate_flow_unc, load_searaft  # noqa: E402
from models.frame_interp.splatting import backwarp, midpoint_images  # noqa: E402
from models.frame_interp.vimeo90k import Vimeo, split_ids  # noqa: E402
from sintel_flow_check import load_pair as sintel_load, pairs as sintel_pairs  # noqa: E402

RECIPES = ["Tartan480x640", "Tartan-C368x496", "Tartan-C-T432x960", "Tartan-C-T-TSKH432x960",
           "Tartan-C-T-TSKH-kitti432x960", "Tartan-C-T-TSKH-spring540x960"]
ALL = [f"{r}-{s}" for r in RECIPES for s in ("S", "M")]


@torch.no_grad()
def flows_unc(raft, i0, i1):
    f01, u01 = estimate_flow_unc(raft, i0, i1)
    f10, _ = estimate_flow_unc(raft, i1, i0)
    return f01, f10, u01


@torch.no_grad()
def warp_blend_and_proxies(raft, i0, i1, gt):
    f01, f10, u01 = flows_unc(raft, i0, i1)
    w0, w1 = midpoint_images(i0, i1, f01, f10)
    pred = (0.5 * (w0 + w1)).clamp(0, 1)
    out = dict(psnr=psnr(pred, gt, reduce=False).item(), ssim=ssim(pred, gt, reduce=False).item(),
               unc=u01.mean().item(), fb=(f01 + backwarp(f10, f01)).norm(dim=1).mean().item(),
               phot=(i0 - backwarp(i1, f01)).abs().mean().item())
    return out, f01


def mean_dict(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vimeo_root")
    p.add_argument("sintel_root")
    p.add_argument("anim_root")
    p.add_argument("--ckpts", default="all")
    p.add_argument("--n_sintel", type=int, default=200)
    p.add_argument("--n_vimeo", type=int, default=500)
    p.add_argument("--n_anim", type=int, default=150)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    dev = torch.device("cuda")
    names = ALL if a.ckpts == "all" else a.ckpts.split(",")

    _, va = split_ids(a.vimeo_root, 2000)
    va = [va[i] for i in np.linspace(0, len(va) - 1, a.n_vimeo).round().astype(int)]
    vds = Vimeo(a.vimeo_root, None, va, False, flows=False)
    s_pairs, _ = sintel_pairs(a.sintel_root, a.n_sintel)
    a_trip = sample([(s, k) for s in sorted(os.listdir(os.path.join(a.anim_root, "Flow"))) for k in frames_of(a.anim_root, s)[:-2]], a.n_anim)

    res = {}
    for name in names:
        size = name[-1]
        raft = load_searaft(dev, cfg=f"config/eval/sintel-{size}.json", hf_id=f"MemorySlices/{name}", scale=0)
        r = {}
        # Sintel EPE
        epe = {}
        for ps in ("clean", "final"):
            vals = []
            for seq, nm in s_pairs:
                i0, i1, gt = sintel_load(a.sintel_root, ps, seq, nm, 1.0)
                f, _ = estimate_flow_unc(raft, i0[None].to(dev), i1[None].to(dev))
                vals.append((f[0].cpu() - gt).norm(dim=0).mean().item())
            epe[ps] = float(np.mean(vals))
        r["sintel_epe"] = (epe["clean"] + epe["final"]) / 2
        # Vimeo, scales 0 and 1
        for sc in (0, 1):
            raft.args.scale = sc
            rows = []
            for i in range(len(vds)):
                b = vds[i]
                rows.append(warp_blend_and_proxies(raft, b["i0"][None].to(dev), b["i1"][None].to(dev), b["gt"][None].to(dev))[0])
            r[f"vimeo_s{sc}"] = mean_dict(rows)
        raft.args.scale = 0
        # AnimeRun colour and contour, scale 0, with ground-truth EPE
        for md in ("colour", "contour"):
            rows, epes = [], []
            for s, k in a_trip:
                i0, gt, i1 = (load_img(a.anim_root, s, md, j)[None].to(dev) for j in (k, k + 1, k + 2))
                row, _ = warp_blend_and_proxies(raft, i0, i1, gt)
                rows.append(row)
                # ground-truth EPE of the flow between the first two frames of the triplet (frames k -> k+1)
                f01, _, _ = flows_unc(raft, i0, gt)
                g = torch.from_numpy(read_flo_anim(os.path.join(a.anim_root, "Flow", s, "forward", f"{prefix(s)}{k:04d}.flo"))).permute(2, 0, 1)
                epes.append((f01[0].cpu() - g).norm(dim=0).mean().item())
            r[f"anim_{md}"] = dict(mean_dict(rows), epe=float(np.mean(epes)))
        res[name] = r
        del raft
        torch.cuda.empty_cache()
        print(f"{name:32s} Sintel EPE {r['sintel_epe']:.3f} | Vimeo s0 {r['vimeo_s0']['psnr']:.2f} s1 {r['vimeo_s1']['psnr']:.2f} dB | "
              f"AnimeRun colour {r['anim_colour']['psnr']:.2f} dB (EPE {r['anim_colour']['epe']:.2f}) contour {r['anim_contour']['psnr']:.2f} dB", flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)

    print("\n=== Spearman rank correlation across the %d checkpoints (n is small: a rho of 0.7 has a 95%% interval of roughly 0.2-0.9)" % len(res))
    keys = list(res)

    def col(path):
        out = []
        for k in keys:
            v = res[k]
            for part in path:
                v = v[part]
            out.append(v)
        return out

    targets = {"Vimeo s0 PSNR": ("vimeo_s0", "psnr"), "Vimeo s1 PSNR": ("vimeo_s1", "psnr"),
               "AnimeRun colour PSNR": ("anim_colour", "psnr"), "AnimeRun contour PSNR": ("anim_contour", "psnr")}
    preds = {
        "Vimeo s0 PSNR": {"Sintel EPE": ("sintel_epe",), "uncertainty": ("vimeo_s0", "unc"), "fwd-bwd error": ("vimeo_s0", "fb"), "photometric error": ("vimeo_s0", "phot")},
        "Vimeo s1 PSNR": {"Sintel EPE": ("sintel_epe",), "uncertainty": ("vimeo_s1", "unc"), "fwd-bwd error": ("vimeo_s1", "fb"), "photometric error": ("vimeo_s1", "phot")},
        "AnimeRun colour PSNR": {"Sintel EPE": ("sintel_epe",), "AnimeRun GT EPE": ("anim_colour", "epe"), "uncertainty": ("anim_colour", "unc"),
                                  "fwd-bwd error": ("anim_colour", "fb"), "photometric error": ("anim_colour", "phot")},
        "AnimeRun contour PSNR": {"Sintel EPE": ("sintel_epe",), "AnimeRun GT EPE": ("anim_contour", "epe"), "uncertainty": ("anim_contour", "unc"),
                                   "fwd-bwd error": ("anim_contour", "fb"), "photometric error": ("anim_contour", "phot")},
    }
    corr = {}
    for t, tpath in targets.items():
        y = col(tpath)
        print(f"\n{t}:")
        for pn, ppath in preds[t].items():
            rho = spearmanr(col(ppath), y).correlation
            corr[f"{t} | {pn}"] = float(rho)
            print(f"  {pn:20s} rho = {rho:+.3f}   (a predictor of 'worse flow' should give a negative rho)")
    if a.out:
        json.dump(dict(results=res, spearman=corr), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
