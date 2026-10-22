"""Stage 0 of the AMT + ToonCrafter combination (RESEARCH_LOG.md section 68): which no-ground-truth signals predict that ToonCrafter beats AMT on a triplet?

Uses the 100 ToonCrafter outputs of section 52 and the per-triplet DISTS values written by toon_combine.py (diag_combine/per_triplet.json).
usage: python -I scripts/diagnostics/toon_router_signals.py ATD12K_DATA TOON_OUT_DIR --amt_dir models/AMT --amt CKPT --proxy ../overnight/atd_difficulty.csv --combine ../diag_combine/per_triplet.json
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
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402


def png(path):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(path)[..., :3], cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0


def backwarp(img, flow):
    b, _, h, w = img.shape
    gy, gx = torch.meshgrid(torch.arange(h, device=img.device), torch.arange(w, device=img.device), indexing="ij")
    g = torch.stack([gx, gy], 0).float()[None] + flow
    g = torch.stack([2 * g[:, 0] / max(w - 1, 1) - 1, 2 * g[:, 1] / max(h - 1, 1) - 1], -1)
    return torch.nn.functional.grid_sample(img, g, align_corners=True, padding_mode="border")


def auc(score, y):
    s1, s0 = score[y == 1], score[y == 0]
    if len(s1) == 0 or len(s0) == 0:
        return float("nan")
    return float(((s1[:, None] > s0[None]).mean() + 0.5 * (s1[:, None] == s0[None]).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("toon")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt", required=True)
    p.add_argument("--proxy", required=True)
    p.add_argument("--combine", required=True)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    base = os.path.join(a.data, "datasets")
    cmb = json.load(open(a.combine))
    names, level = cmb["names"], np.array(cmb["level"])
    prox_all = {r[1]: float(r[2]) for r in csv.reader(open(a.proxy)) if r[0] == "test"}
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.amt, map_location="cpu", weights_only=True))
    model.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    from torchvision import transforms
    tf = transforms.Compose([transforms.Resize(320, antialias=True), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    sig = {k: [] for k in ("proxy", "wdis", "occl", "at", "t78")}
    for n in names:
        i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
        padder = InputPadder(i0.shape, 16)
        a0, a1 = padder.pad(i0, i1)
        with torch.no_grad():
            out = model(a0, a1, emb, scale_factor=1.0, eval=False)
            pr = padder.unpad(out["imgt_pred"]).clamp(0, 1)
            f0, f1 = out["flow0_pred"][0], out["flow1_pred"][0]  # (batch, flow hypotheses, 2, h, w); the mismatch is averaged over the hypotheses
            diff = torch.stack([(backwarp(a0, f0[:, k]) - backwarp(a1, f1[:, k])).abs().mean(1) for k in range(f0.shape[1])]).mean(0)
            t7, t8 = (png(os.path.join(a.toon, n, f"pred{k}.png"))[None].to(dev) for k in (7, 8))
            sig["proxy"].append(prox_all[n])
            sig["wdis"].append(float(diff.mean()))
            sig["occl"].append(float((diff > 0.1).float().mean()))
            sig["at"].append(float(lp(tf(pr[0].cpu())[None].to(dev) * 2 - 1, t8 * 2 - 1)))
            sig["t78"].append(float(lp(t7 * 2 - 1, t8 * 2 - 1)))
    sig = {k: np.array(v) for k, v in sig.items()}
    rng = np.random.RandomState(0)
    for mname in ("amt", "amt_gan"):
        d_amt = np.array([r["dists"] for r in cmb["results"][mname]])
        d_toon = np.array([r["dists"] for r in cmb["results"]["toon"]])
        y = (d_toon < d_amt).astype(int)
        print(f"\nlabel: ToonCrafter beats {mname} on DISTS ({y.sum()} of {len(y)} triplets; level 2: {y[level == 2].sum()} of {(level == 2).sum()})")
        for scope, k in (("all", np.ones(len(y), bool)), ("level 2", level == 2)):
            for sname, s in sig.items():
                yy, ss = y[k], s[k]
                bs = []
                for _ in range(2000):
                    ix = rng.randint(0, len(yy), len(yy))
                    bs.append(auc(ss[ix], yy[ix]))
                bs = np.array(bs)[~np.isnan(bs)]
                print(f"  {scope:8s} {sname:6s} AUC {auc(ss, yy):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
    json.dump({k: v.tolist() for k, v in sig.items()}, open(os.path.join(HERE, "..", "..", "..", "diag_combine", "signals.json"), "w"))


if __name__ == "__main__":
    main()
