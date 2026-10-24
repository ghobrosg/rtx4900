"""[Section 74 variant of flow_inject_e73.py: E2b model + the two-scale motion-map blend of section 70. The injection pass (lam fixed, default 0.5) replaces the scale-1 pass; the half-size pass and the motion map come from the model's ordinary forward; (t0, w) chosen on validation as in section 70]
Stage 2 of E2 / E3 (RESEARCH_LOG.md section 73): start AMT-S from an external flow instead of its own coarse guess. Inference only.

The forward pass of AMT-S (networks/AMT-S.py) is replicated here up to the point where the output of the coarsest decoder (flows from the middle frame to frame 0 and to frame 1, on the 1/8 grid, in 1/8-pixel units) is mixed with the
external flow: flow = (1 - lam) * AMT + lam * external, before the first correlation lookup; the rest is unchanged. External flows come from `flow_cache_e73.py` (SEA-RAFT, E2) or `region_flow_e73.py` (colour regions, E3) in the same format:
(4, H/4, W/4) float16 [F01x, F01y, F10x, F10y] in full-resolution pixels. Middle-frame flows at t = 0.5: F_t0 = -0.25 F01 + 0.25 F10, F_t1 = 0.25 F01 - 0.25 F10 (Super SloMo approximation).
lam in {0, 0.25, 0.5, 1.0} chosen on 500 validation triplets (PSNR); reported on the 2,000 test triplets against AMT at scale 1, scale 0.5, and the two-scale blend of section 70; per level, hard slice, paired CIs.
usage: python -I scripts/diagnostics/flow_inject_e73.py ATD12K_DATA --amt_dir models/AMT --ckpt CKPT --flows DIR --out DIR2 --tag e2
"""
import argparse
import csv
import json
import os
import sys

import cv2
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

import itertools
GRID = list(itertools.product([4, 8, 12, 16, 24], [8, 16]))
CD_SLACK = 0.3


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--flows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="e2b_blend")
    p.add_argument("--lam", type=float, default=0.5)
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

    def external(split, idx, padder, shape):
        f = torch.from_numpy(np.load(os.path.join(a.flows, split, f"{idx}.npy")).astype(np.float32))[None].to(dev)
        f = F.interpolate(f, size=shape, mode="bilinear", align_corners=False)  # back to full resolution; values stay in full-resolution pixels
        f = padder.pad(f)
        f01, f10 = f[:, :2], f[:, 2:]
        ft0 = -0.25 * f01 + 0.25 * f10
        ft1 = 0.25 * f01 - 0.25 * f10
        hp, wp = f.shape[-2:]
        down = lambda x: F.adaptive_avg_pool2d(x, (hp // 8, wp // 8)) / 8.0
        return down(ft0), down(ft1)

    def amt_forward(img0, img1, ext, lam):
        """AMT-S forward (scale 1, eval) with the external flow mixed in after the coarsest decoder."""
        mean_ = torch.cat([img0, img1], 2).mean(1, keepdim=True).mean(2, keepdim=True).mean(3, keepdim=True)
        img0 = img0 - mean_
        img1 = img1 - mean_
        b, _, h, w = img0.shape
        coord = model_coords(b, h // 8, w // 8, img0.device)
        fmap0, fmap1 = model.feat_encoder([img0, img1])
        corr_fn = BidirCorrBlock(fmap0, fmap1, radius=model.radius, num_levels=model.corr_levels)
        f0_1, f0_2, f0_3, f0_4 = model.encoder(img0)
        f1_1, f1_2, f1_3, f1_4 = model.encoder(img1)
        up_flow0_4, up_flow1_4, ft_3_ = model.decoder4(f0_4, f1_4, emb)
        if lam > 0:
            up_flow0_4 = (1 - lam) * up_flow0_4 + lam * ext[0]
            up_flow1_4 = (1 - lam) * up_flow1_4 + lam * ext[1]
        corr_4, flow_4 = model._corr_scale_lookup(corr_fn, coord, up_flow0_4, up_flow1_4, emb, downsample=1)
        delta_ft_3_, delta_flow_4 = model.update4(ft_3_, flow_4, corr_4)
        d0, d1 = torch.chunk(delta_flow_4, 2, 1)
        up_flow0_4, up_flow1_4, ft_3_ = up_flow0_4 + d0, up_flow1_4 + d1, ft_3_ + delta_ft_3_
        up_flow0_3, up_flow1_3, ft_2_ = model.decoder3(ft_3_, f0_3, f1_3, up_flow0_4, up_flow1_4)
        corr_3, flow_3 = model._corr_scale_lookup(corr_fn, coord, up_flow0_3, up_flow1_3, emb, downsample=2)
        delta_ft_2_, delta_flow_3 = model.update3(ft_2_, flow_3, corr_3)
        d0, d1 = torch.chunk(delta_flow_3, 2, 1)
        up_flow0_3, up_flow1_3, ft_2_ = up_flow0_3 + d0, up_flow1_3 + d1, ft_2_ + delta_ft_2_
        up_flow0_2, up_flow1_2, ft_1_ = model.decoder2(ft_2_, f0_2, f1_2, up_flow0_3, up_flow1_3)
        corr_2, flow_2 = model._corr_scale_lookup(corr_fn, coord, up_flow0_2, up_flow1_2, emb, downsample=4)
        delta_ft_1_, delta_flow_2 = model.update2(ft_1_, flow_2, corr_2)
        d0, d1 = torch.chunk(delta_flow_2, 2, 1)
        up_flow0_2, up_flow1_2, ft_1_ = up_flow0_2 + d0, up_flow1_2 + d1, ft_1_ + delta_ft_1_
        up_flow0_1, up_flow1_1, mask, img_res = model.decoder1(ft_1_, f0_1, f1_1, up_flow0_2, up_flow1_2)
        return torch.clamp(multi_flow_combine(model.comb_block, img0, img1, up_flow0_1, up_flow1_1, mask, img_res, mean_), 0, 1)

    from networks.blocks.raft import BidirCorrBlock, coords_grid as model_coords  # noqa: E402

    def met(pr, gt):
        with torch.no_grad():
            return dict(psnr=psnr(pr, gt, reduce=False).item(), lpips=lp(pr * 2 - 1, gt * 2 - 1).item(), cd=chamfer(pr, gt), ef=edge_f(pr, gt)[0])

    def run(i0, i1, split, idx):
        with torch.no_grad():
            p1 = InputPadder(i0.shape, 16)
            a0, a1 = p1.pad(i0, i1)
            ext = external(split, idx, p1, i0.shape[-2:])
            inj = p1.unpad(amt_forward(a0, a1, ext, a.lam))
            o = model(a0, a1, emb, scale_factor=1.0, eval=False)
            plain = p1.unpad(o["imgt_pred"]).clamp(0, 1)
            mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
            p5 = InputPadder(i0.shape, 32)
            b0, b1 = p5.pad(i0, i1)
            s5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
        k = int(6 * 8) | 1
        mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev)
        return inj, plain, s5, mag

    def mix(x, s5, mag, t0, w):
        m = ((mag - t0) / w).clamp(0, 1)[None, None]
        return (1 - m) * x + m * s5

    V = {k: [] for k in ["inj"] + [f"g{t}_{w}" for t, w in GRID]}
    for i in range(len(va_names)):
        s_ = va_ds[i]
        i0, gt, i1 = (s_[k][None].to(dev) for k in ("i0", "gt", "i1"))
        inj, plain, s5, mag = run(i0, i1, "val", i)
        V["inj"].append(met(inj, gt))
        for t, w in GRID:
            V[f"g{t}_{w}"].append(met(mix(inj, s5, mag, t, w), gt))
    g = lambda k, q: np.array([r[q] for r in V[k]])
    cd0 = np.nanmean(g("inj", "cd"))
    feas = [(t, w) for t, w in GRID if np.nanmean(g(f"g{t}_{w}", "cd")) <= cd0 + CD_SLACK]
    best = max(feas, key=lambda tw: g(f"g{tw[0]}_{tw[1]}", "psnr").mean()) if feas else None
    print(f"validation PSNR: injection alone {g('inj', 'psnr').mean():.3f}; blend grid " + ", ".join(f"({t},{w}) {g(f'g{t}_{w}', 'psnr').mean():.3f}" for t, w in GRID) + f"; chosen {best}", flush=True)
    T = {k: [] for k in ("s1", "s05", "inj", "inj_blend")}
    for i, n in enumerate(tnames):
        i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        inj, plain, s5, mag = run(i0, i1, "test", i)
        T["s1"].append(met(plain, gt))
        T["s05"].append(met(s5, gt))
        T["inj"].append(met(inj, gt))
        T["inj_blend"].append(met(mix(inj, s5, mag, *best) if best else inj, gt))
    G = lambda k, q: np.array([r[q] for r in T[k]])
    print(f"{'setting':10s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard")
    for k in T:
        print(f"{k:10s} {G(k, 'psnr').mean():7.3f} {G(k, 'lpips').mean():7.4f} {np.nanmean(G(k, 'cd')):8.3f} {G(k, 'ef').mean():6.3f} | " + " / ".join(f"{G(k, 'psnr')[levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {G(k, 'psnr')[hard].mean():.2f}")
    rng = np.random.RandomState(0)
    for new, ref in (("inj_blend", "inj"), ("inj_blend", "s1")):
        out = []
        for nm, mk in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L1", levels == 1), ("L2", levels == 2), ("hard", hard)):
            d = (G(new, "psnr") - G(ref, "psnr"))[mk]
            lo, hi = boot(d, rng)
            out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  {new} - {ref} PSNR: " + " | ".join(out) + f" | Chamfer {np.nanmean(G(new, 'cd') - G(ref, 'cd')):+.2f} LPIPS {np.mean(G(new, 'lpips') - G(ref, 'lpips')):+.4f}", flush=True)
    np.savez(os.path.join(a.out, f"inject_{a.tag}.npz"), tnames=np.array(tnames), levels=levels, hard=hard, **{f"{k}_{q}": G(k, q) for k in T for q in ("psnr", "lpips", "cd", "ef")})


if __name__ == "__main__":
    main()
