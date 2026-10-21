"""Weight-space interpolation between zero-shot and ATD-12K fine-tuned AMT (RESEARCH_LOG.md section 36). No training.

theta(a) = (1-a) * theta_zero-shot + a * theta_finetuned. Evaluated on the held-out validation triplets (default) or on the ATD-12K test set (--split test, only
for the final chosen a): PSNR, LPIPS (AlexNet), Chamfer on Canny edges, full 540p frames padded to a multiple of 16 as in the AMT demo.

usage: python -I scripts/diagnostics/wise_amt.py ATD12K_DATA --amt_dir ../external/AMT --ft runs/AMT-S_atd/best.pth [--size S] [--alphas 0,0.25,...] [--split val|test]
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ft", required=True)
    p.add_argument("--size", default="S")
    p.add_argument("--alphas", default="0,0.25,0.5,0.75,1,1.25")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--n", type=int, default=2000)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ft = torch.load(a.ft, map_location="cpu", weights_only=True)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    if a.split == "val":
        _, names = split_atd(a.data, 500)
        ds = Atd12k(a.data, names, False)
        items = [(ds[i]["i0"], ds[i]["gt"], ds[i]["i1"]) for i in range(len(ds))]
    else:
        base = os.path.join(a.data, "datasets", "test_2k_540p")
        allnames = sorted(os.listdir(base))
        idx = np.linspace(0, len(allnames) - 1, min(a.n, len(allnames))).round().astype(int)
        items = [tuple(load_rgb(os.path.join(base, allnames[i], f"frame{k}.png")) for k in (1, 2, 3)) for i in idx]
        items = [(x, y, z) for x, y, z in items]  # (frame1, middle frame2, frame3)
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    print(f"split {a.split}: {len(items)} triplets, AMT-{a.size}\n")
    print(f"{'alpha':>6s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s}")
    for al in [float(x) for x in a.alphas.split(",")]:
        model.load_state_dict({k: ((1 - al) * zs[k].float() + al * ft[k].float()).to(zs[k].dtype) if zs[k].is_floating_point() else zs[k] for k in zs})
        model.eval()
        ps, ls, cs = [], [], []
        with torch.no_grad():
            for i0, gt, i1 in items:
                i0, gt, i1 = i0[None].to(dev), gt[None].to(dev), i1[None].to(dev)
                padder = InputPadder(i0.shape, 16)
                a0, a1 = padder.pad(i0, i1)
                pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                ps.append(psnr(pr, gt, reduce=False).item())
                ls.append(lp(pr * 2 - 1, gt * 2 - 1).item())
                cs.append(chamfer(pr, gt))
        print(f"{al:6.2f} {np.mean(ps):7.3f} {np.mean(ls):7.4f} {np.nanmean(cs):8.3f}", flush=True)


if __name__ == "__main__":
    main()
