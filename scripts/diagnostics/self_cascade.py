"""Test-time extra pyramid level for AMT-S ("self-cascade", RESEARCH_LOG.md section 76). Inference only.

The same model is run on a half-size copy of the (32-padded) input pair up to its 1/4-level flow; that flow lies on exactly the full-size pass's 1/8 grid and in the
same units (AMT stores flows in pixels of their own grid and doubles them at each upsampling), so it is mixed into the full-size pass after the coarsest
decoder and its first refinement (update4): flow = (1 - lam) * own + lam * half-size flow (section 76 amendment); the rest of the forward pass is unchanged
(replica of networks/AMT-S.py, as in flow_inject_e73.py). lam in {0, 0.25, 0.5, 0.75, 1.0} chosen on 500 validation triplets (PSNR); test on 2,000 triplets,
lam 0 (scale 1, same padding) against the chosen lam, per level and hard slice, paired CIs.
usage: python -I scripts/diagnostics/self_cascade.py ATD12K_DATA --amt_dir models/AMT --ckpt CKPT --out DIR --tag NAME
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import boot  # noqa: E402
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402

LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="cascade")
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    from networks.blocks.multi_flow import multi_flow_combine
    from networks.blocks.raft import BidirCorrBlock, coords_grid as model_coords
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
    sc = np.array([sl[n] for n in tnames])
    hard = sc <= np.sort(sc)[len(tnames) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)

    def prep(img0, img1):
        mean_ = torch.cat([img0, img1], 2).mean(1, keepdim=True).mean(2, keepdim=True).mean(3, keepdim=True)
        img0, img1 = img0 - mean_, img1 - mean_
        b, _, h, w = img0.shape
        coord = model_coords(b, h // 8, w // 8, img0.device)
        fmap0, fmap1 = model.feat_encoder([img0, img1])
        corr_fn = BidirCorrBlock(fmap0, fmap1, radius=model.radius, num_levels=model.corr_levels)
        return mean_, img0, img1, coord, corr_fn, model.encoder(img0), model.encoder(img1)

    def level(dec, upd, corr_fn, coord, ds, ft_, f0, f1, fl0, fl1):
        fl0, fl1, ft_ = dec(ft_, f0, f1, fl0, fl1)
        corr, flow = model._corr_scale_lookup(corr_fn, coord, fl0, fl1, emb, downsample=ds)
        dft, dfl = upd(ft_, flow, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        return fl0 + d0, fl1 + d1, ft_ + dft

    def coarse_flows(img0, img1):
        """Half-size pass up to the refined flows of decoder3 (decoders 4 / 3 / 2 / 1 output the 1/8 / 1/4 / 1/2 / 1 grids), i.e. the 1/4 grid of the half-size
        image = the full-size 1/8 grid, in pixels of that grid."""
        _, img0, img1, coord, corr_fn, (f0_1, f0_2, f0_3, f0_4), (f1_1, f1_2, f1_3, f1_4) = prep(img0, img1)
        fl0, fl1, ft_ = model.decoder4(f0_4, f1_4, emb)
        corr, flow = model._corr_scale_lookup(corr_fn, coord, fl0, fl1, emb, downsample=1)
        dft, dfl = model.update4(ft_, flow, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        fl0, fl1, ft_ = fl0 + d0, fl1 + d1, ft_ + dft
        fl0, fl1, ft_ = level(model.decoder3, model.update3, corr_fn, coord, 2, ft_, f0_3, f1_3, fl0, fl1)  # decoder3 outputs the 1/4 grid of the half-size image
        return fl0, fl1

    def full_forward(img0, img1, ext, lam):
        mean_, img0, img1, coord, corr_fn, (f0_1, f0_2, f0_3, f0_4), (f1_1, f1_2, f1_3, f1_4) = prep(img0, img1)
        fl0, fl1, ft_ = model.decoder4(f0_4, f1_4, emb)
        corr, flow = model._corr_scale_lookup(corr_fn, coord, fl0, fl1, emb, downsample=1)
        dft, dfl = model.update4(ft_, flow, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        fl0, fl1, ft_ = fl0 + d0, fl1 + d1, ft_ + dft
        if lam > 0:  # section 76 amendment: mix AFTER the first refinement (the raw decoder4 flow is about zero; mixing before it double-counts the motion)
            fl0 = (1 - lam) * fl0 + lam * ext[0]
            fl1 = (1 - lam) * fl1 + lam * ext[1]
        fl0, fl1, ft_ = level(model.decoder3, model.update3, corr_fn, coord, 2, ft_, f0_3, f1_3, fl0, fl1)
        fl0, fl1, ft_ = level(model.decoder2, model.update2, corr_fn, coord, 4, ft_, f0_2, f1_2, fl0, fl1)
        fl0, fl1, mask, img_res = model.decoder1(ft_, f0_1, f1_1, fl0, fl1)
        return torch.clamp(multi_flow_combine(model.comb_block, img0, img1, fl0, fl1, mask, img_res, mean_), 0, 1)

    def run(i0, i1, lams):
        with torch.no_grad():
            pd = InputPadder(i0.shape, 32)
            a0, a1 = pd.pad(i0, i1)
            h0, h1 = (F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False, antialias=True) for x in (a0, a1))
            ext = coarse_flows(h0, h1)
            assert ext[0].shape[-2:] == (a0.shape[-2] // 8, a0.shape[-1] // 8), (ext[0].shape, a0.shape)
            return {lam: pd.unpad(full_forward(a0, a1, ext, lam)) for lam in lams}

    def met(pr, gt):
        return dict(psnr=psnr(pr, gt, reduce=False).item(), lpips=lp(pr * 2 - 1, gt * 2 - 1).item(), cd=chamfer(pr, gt), ef=edge_f(pr, gt)[0])

    V = {l: [] for l in LAMS}
    for i in range(len(va_names)):
        s = va_ds[i]
        i0, gt, i1 = (s[k][None].to(dev) for k in ("i0", "gt", "i1"))
        out = run(i0, i1, LAMS)
        with torch.no_grad():
            for l in LAMS:
                V[l].append(met(out[l], gt))
    vp = {l: np.mean([r["psnr"] for r in V[l]]) for l in LAMS}
    vc = {l: np.nanmean([r["cd"] for r in V[l]]) for l in LAMS}
    best = max(LAMS, key=lambda l: vp[l])
    print("validation PSNR by lam:", {l: round(float(v), 3) for l, v in vp.items()}, "| Chamfer:", {l: round(float(v), 2) for l, v in vc.items()}, "-> chosen", best, flush=True)
    T = {"s1": [], "casc": []}
    for n in tnames:
        i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        out = run(i0, i1, sorted({0.0, best}))
        with torch.no_grad():
            T["s1"].append(met(out[0.0], gt))
            T["casc"].append(met(out[best], gt))
    G = lambda k, q: np.array([r[q] for r in T[k]])
    print(f"{'setting':6s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard")
    for k in T:
        print(f"{k:6s} {G(k, 'psnr').mean():7.3f} {G(k, 'lpips').mean():7.4f} {np.nanmean(G(k, 'cd')):8.3f} {G(k, 'ef').mean():6.3f} | " + " / ".join(f"{G(k, 'psnr')[levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {G(k, 'psnr')[hard].mean():.2f}")
    rng = np.random.RandomState(0)
    out = []
    for nm, mk in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L1", levels == 1), ("L2", levels == 2), ("hard", hard)):
        d = (G("casc", "psnr") - G("s1", "psnr"))[mk]
        lo, hi = boot(d, rng)
        out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    dcd = G("casc", "cd") - G("s1", "cd")
    lo, hi = boot(dcd[~np.isnan(dcd)], rng)
    print("  casc - s1 PSNR: " + " | ".join(out) + f" | Chamfer {np.nanmean(dcd):+.2f} [{lo:+.2f}, {hi:+.2f}] LPIPS {np.mean(G('casc', 'lpips') - G('s1', 'lpips')):+.4f}", flush=True)
    np.savez(os.path.join(a.out, f"cascade_{a.tag}.npz"), tnames=np.array(tnames), levels=levels, hard=hard, lam=best, **{f"{k}_{q}": G(k, q) for k in T for q in ("psnr", "lpips", "cd", "ef")})


if __name__ == "__main__":
    main()
