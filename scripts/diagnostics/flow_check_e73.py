"""Sanity check of the E2 injection (RESEARCH_LOG.md section 73): are the external flows in the same units and sign as AMT's own flows at the injection point?
For 40 validation triplets: AMT-S's flows after its first update (the refined coarse flows, 1/8 grid, 1/8-pixel units, t -> 0 and t -> 1) against the SEA-RAFT-derived flows (same grid). Prints the least-squares slope of AMT's flow on the
external flow (1 = same scale, -1 = flipped sign), the cosine similarity and the mean lengths, for the t -> 0 and t -> 1 flows, over all pixels and over pixels with large external motion (length > 2 grid units = 16 px).
usage: python -I scripts/diagnostics/flow_check_e73.py ATD12K_DATA --amt_dir models/AMT --ckpt CKPT --flows DIR
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--flows", required=True)
    p.add_argument("--n", type=int, default=40)
    a = p.parse_args()
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    from networks.blocks.raft import BidirCorrBlock, coords_grid
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    _, va_names = split_atd(a.data, 500)
    ds = Atd12k(a.data, va_names, False)
    A0, E0, A1, E1 = [], [], [], []
    FA, FE = [], []
    for i in range(0, 500, 500 // a.n):
        s = ds[i]
        i0, i1 = s["i0"][None].to(dev), s["i1"][None].to(dev)
        with torch.no_grad():
            pad = InputPadder(i0.shape, 16)
            x0, x1 = pad.pad(i0, i1)
            f = torch.from_numpy(np.load(os.path.join(a.flows, "val", f"{i}.npy")).astype(np.float32))[None].to(dev)
            f = pad.pad(F.interpolate(f, size=i0.shape[-2:], mode="bilinear", align_corners=False))
            f01, f10 = f[:, :2], f[:, 2:]
            hp, wp = f.shape[-2:]
            down = lambda t: F.adaptive_avg_pool2d(t, (hp // 8, wp // 8)) / 8.0
            e0, e1 = down(-0.25 * f01 + 0.25 * f10), down(0.25 * f01 - 0.25 * f10)
            mean_ = torch.cat([x0, x1], 2).mean(1, keepdim=True).mean(2, keepdim=True).mean(3, keepdim=True)
            x0, x1 = x0 - mean_, x1 - mean_
            b, _, h, w = x0.shape
            coord = coords_grid(b, h // 8, w // 8, x0.device)
            fm0, fm1 = model.feat_encoder([x0, x1])
            corr_fn = BidirCorrBlock(fm0, fm1, radius=model.radius, num_levels=model.corr_levels)
            _, _, _, f0_4 = model.encoder(x0)
            _, _, _, f1_4 = model.encoder(x1)
            u0, u1, ft = model.decoder4(f0_4, f1_4, emb)
            corr, fl = model._corr_scale_lookup(corr_fn, coord, u0, u1, emb, downsample=1)
            dft, dfl = model.update4(ft, fl, corr)
            d0, d1 = torch.chunk(dfl, 2, 1)
            out = model(x0 + mean_, x1 + mean_, emb, scale_factor=1.0, eval=False)
            fa = out['flow0_pred'][0].mean(1)  # final level (full resolution pixels), mean over the flow hypotheses
            FA.append(fa.flatten(2)[0].cpu())
            FE.append((-0.25 * f01 + 0.25 * f10).flatten(2)[0].cpu())
            A0.append((u0 + d0).flatten(2)[0].cpu())
            A1.append((u1 + d1).flatten(2)[0].cpu())
            E0.append(e0.flatten(2)[0].cpu())
            E1.append(e1.flatten(2)[0].cpu())
    for name, A, E in (("t -> 0", A0, E0), ("t -> 1", A1, E1)):
        Aa, Ee = torch.cat(A, 1), torch.cat(E, 1)  # 2 x pixels
        for scope, m in (("all pixels", torch.ones(Ee.shape[1], dtype=torch.bool)), ("large motion", Ee.norm(dim=0) > 2.0)):
            x, y = Ee[:, m].flatten(), Aa[:, m].flatten()
            slope = float((x * y).sum() / (x * x).sum())
            cos = float((x * y).sum() / (x.norm() * y.norm() + 1e-9))
            print(f"{name:7s} {scope:13s} n={int(m.sum()):7d}  slope AMT on external {slope:+.3f}  cosine {cos:+.3f}  mean length AMT {float(Aa[:, m].norm(dim=0).mean()):.2f}  external {float(Ee[:, m].norm(dim=0).mean()):.2f}")

    Aa, Ee = torch.cat(FA, 1), torch.cat(FE, 1)
    for scope, m in (("all pixels", torch.ones(Ee.shape[1], dtype=torch.bool)), ("large motion", Ee.norm(dim=0) > 8.0)):
        x, y = Ee[:, m].flatten(), Aa[:, m].flatten()
        print(f"FINAL level t -> 0 {scope:13s} n={int(m.sum()):8d}  slope AMT on external {float((x * y).sum() / (x * x).sum()):+.3f}  cosine {float((x * y).sum() / (x.norm() * y.norm() + 1e-9)):+.3f}  mean length AMT {float(Aa[:, m].norm(dim=0).mean()):.2f}  external {float(Ee[:, m].norm(dim=0).mean()):.2f}")


if __name__ == "__main__":
    main()
