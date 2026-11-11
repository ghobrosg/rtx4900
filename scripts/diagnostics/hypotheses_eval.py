"""Per-hypothesis evaluation of AMT-S (RESEARCH_LOG.md section 77). Inference only.

AMT synthesises one candidate image per flow hypothesis (K = 3 for AMT-S) and averages them plus a learned residual (multi_flow_combine). This script records,
per triplet: the combined output, every candidate, the best-of-K candidate chosen with the ground truth (an ORACLE upper bound, not a usable output), and the
diversity of the candidates (mean pairwise L1 between candidates, x255). The raw per-hypothesis images are poor on their own (validation: 23-25 dB against 31.1 dB for
the combined output, because the learned residual of comb_block does much of the work), so a candidate is defined as the combined output plus that hypothesis'
deviation from the mean of the hypotheses. Reported overall, per level and on the hard slice.
usage: python -I scripts/diagnostics/hypotheses_eval.py ATD12K_DATA --amt_dir models/AMT --models "name=CKPT,..." --split val|test --out DIR
"""
import argparse
import csv
import json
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
    p.add_argument("--models", required=True)
    p.add_argument("--split", choices=["val", "test"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    import networks.blocks.multi_flow as mf
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    base = os.path.join(a.data, "datasets")
    if a.split == "val":
        _, names = split_atd(a.data, 500)
        ds = Atd12k(a.data, names, False)
        get = lambda i: (ds[i]["i0"][None], ds[i]["gt"][None], ds[i]["i1"][None])
        levels, hard = np.full(len(names), -1), np.zeros(len(names), bool)
    else:
        names = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
        get = lambda i: tuple(load_rgb(os.path.join(base, "test_2k_540p", names[i], f"frame{k}.png"))[None] for k in (1, 2, 3))
        levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names])
        sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
        sc = np.array([sl[n] for n in names])
        hard = sc <= np.sort(sc)[len(names) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)
    specs = [s.split("=", 1) for s in a.models.split(",")]
    for name, ck in specs:
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        model.eval()
        R = {q: [] for q in ("comb_psnr", "comb_lpips", "comb_cd", "cand_psnr", "cand_lpips", "div")}
        with torch.no_grad():
            for i in range(len(names)):
                i0, gt, i1 = (x.to(dev) for x in get(i))
                pd = InputPadder(i0.shape, 16)
                a0, a1 = pd.pad(i0, i1)
                pr = pd.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                raw = pd.unpad(mf.LAST_WARPS[0])  # [K, 3, h, w] per-hypothesis images before the shared learned residual
                c = (pr + raw - raw.mean(0, keepdim=True)).clamp(0, 1)  # "shifted" candidates: the combined output plus each hypothesis' deviation from the hypothesis mean (section 77)
                R["comb_psnr"].append(psnr(pr, gt, reduce=False).item())
                R["comb_lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                R["comb_cd"].append(chamfer(pr, gt))
                R["cand_psnr"].append([psnr(c[k:k + 1], gt, reduce=False).item() for k in range(c.shape[0])])
                R["cand_lpips"].append(lp(c * 2 - 1, (gt * 2 - 1).expand_as(c)).flatten().tolist())
                K = c.shape[0]
                R["div"].append(float(np.mean([(c[x] - c[y]).abs().mean().item() * 255 for x in range(K) for y in range(x + 1, K)])))
        R = {q: np.array(v) for q, v in R.items()}
        bp = R["cand_psnr"].max(1)
        bl = R["cand_lpips"].min(1)
        sets = {"all": np.ones(len(names), bool)}
        if a.split == "test":
            sets.update({"L2": levels == 2, "hard": hard})
        print(f"=== {name} ({a.split}, {len(names)} triplets)", flush=True)
        for s, m in sets.items():
            print(f"  {s:4s} combined PSNR {R['comb_psnr'][m].mean():.3f} LPIPS {R['comb_lpips'][m].mean():.4f} | candidates PSNR " + " / ".join(f"{v:.3f}" for v in R['cand_psnr'][m].mean(0))
                  + f" | ORACLE best-of-K PSNR {bp[m].mean():.3f} ({bp[m].mean() - R['comb_psnr'][m].mean():+.3f}), LPIPS {bl[m].mean():.4f} ({bl[m].mean() - R['comb_lpips'][m].mean():+.4f}) | diversity {R['div'][m].mean():.2f}", flush=True)
        np.savez(os.path.join(a.out, f"hyp_{name}_{a.split}.npz"), names=np.array(names), levels=levels, hard=hard, **R)


if __name__ == "__main__":
    main()
