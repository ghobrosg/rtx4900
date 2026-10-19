"""Zero-shot estimator swap on the validation split (RESEARCH_LOG.md section 16).

usage: python scripts/diagnostics/estimator_swap.py VIMEO_ROOT CACHE [--runs runs] [--estimators NAME=HF_ID@CFG ...]

For each SEA-RAFT checkpoint, estimates flow live (scale 1, 4 iterations, no cache) on the last --n_val train-list
triplets, then reports: PSNR of the training-free warp blend, PSNR of the already-trained generators when fed that
flow instead of the flow they were trained on, forward-backward consistency, and how far the flow is from the first
estimator's flow. A is the flow-free reference. Needs a CUDA GPU.
"""
import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "inference"))
from common import load_generator  # noqa: E402
from models.frame_interp.inputs import build_input  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402
from models.frame_interp.searaft import estimate_flow, load_searaft  # noqa: E402
from models.frame_interp.splatting import backwarp, midpoint_images  # noqa: E402
from models.frame_interp.vimeo90k import Vimeo, split_ids  # noqa: E402

DEFAULTS = ["spring540-M=MemorySlices/Tartan-C-T-TSKH-spring540x960-M@config/eval/spring-M.json",
            "TSKH432-M=MemorySlices/Tartan-C-T-TSKH432x960-M@config/eval/sintel-M.json"]
GENERATORS = {"A": "A/best.pth", "B": "B/best.pth", "B_flow20": "B_flow20/best.pth", "B_flow20_aug": "B_flow20_aug/best.pth"}


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("vimeo_root")
    p.add_argument("cache")
    p.add_argument("--runs", default="runs")
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--estimators", nargs="*", default=DEFAULTS, metavar="NAME=HF_ID@CFG")
    p.add_argument("--scales", nargs="*", type=int, default=[1],
                   help="SEA-RAFT input upsampling 2**scale, tried for every estimator (default: 1, as used in training)")
    a = p.parse_args()
    dev = torch.device("cuda")
    nets = {k: load_generator(os.path.join(a.runs, v), dev) for k, v in GENERATORS.items()}
    _, va = split_ids(a.vimeo_root, a.n_val)
    rows, ref_flows = [], None
    for spec, scale in [(sp, sc) for sp in a.estimators for sc in a.scales]:
        name, rest = spec.split("=", 1)
        hf, cfg = rest.split("@", 1)
        name = f"{name} s{scale}"
        raft = load_searaft(dev, cfg=cfg, hf_id=hf, scale=scale)
        acc = {k: 0.0 for k in ["warp blend", *GENERATORS]}
        fb = dist = mag = 0.0
        n = 0
        for bi, b in enumerate(DataLoader(Vimeo(a.vimeo_root, a.cache, va, False), a.bs, num_workers=0)):
            i0, i1, gt = b["i0"].to(dev), b["i1"].to(dev), b["gt"].to(dev)
            # two calls of batch bs, as cache_flows.py does: SEA-RAFT's correlation sampler fails at batch 32 here
            f01, f10 = estimate_flow(raft, i0, i1), estimate_flow(raft, i1, i0)
            w0, w1 = midpoint_images(i0, i1, f01, f10)
            acc["warp blend"] += psnr((0.5 * (w0 + w1)).clamp(0, 1), gt, reduce=False).sum().item()
            for k, (net, mt) in nets.items():
                pred = net(build_input(mt, i0, i1, f01, f10, net.flow_scale)).clamp(0, 1)
                acc[k] += psnr(pred, gt, reduce=False).sum().item()
            fb += (f01 + backwarp(f10, f01)).norm(dim=1).mean((1, 2)).sum().item()
            mag += f01.norm(dim=1).mean((1, 2)).sum().item()
            if ref_flows is None:
                ref_flows, ref_name = {}, name  # the first estimator/scale is the reference for "dist to 1st"
            if name == ref_name:
                ref_flows[bi] = f01.cpu()
            else:
                dist += (f01.cpu() - ref_flows[bi]).norm(dim=1).mean((1, 2)).sum().item()
            n += len(gt)
        rows.append((name, {k: v / n for k, v in acc.items()}, fb / n, mag / n, dist / n))
        del raft
        torch.cuda.empty_cache()

    print(f"\nvalidation triplets: {n}.  Mean per-triplet PSNR (dB) with flow from each estimator, live, scale 1.\n"
          "Generators were trained on cached flow from spring540-M at scale 1; A ignores flow.\n")
    cols = ["warp blend", *GENERATORS]
    print(f"{'estimator':14s} " + " ".join(f"{c:>13s}" for c in cols) + f" {'fb err px':>10s} {'mean|F01|':>10s} {'dist to 1st':>12s}")
    for name, v, fb, mag, dist in rows:
        print(f"{name:14s} " + " ".join(f"{v[c]:13.3f}" for c in cols) + f" {fb:10.3f} {mag:10.2f} {dist:12.3f}")


if __name__ == "__main__":
    main()
