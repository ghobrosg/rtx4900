"""RIFE outputs and RIFE's own uncertainty map at ToonCrafter's 512x320 crop (RESEARCH_LOG.md section 86a). Runs in the project venv.

Same layout as `amt_uncertainty_cache.py`: per triplet the RIFE output (inference scale 1) and U = |W0 - W1| averaged over RGB, Gaussian sigma 4, where
W0, W1 are the two key frames warped along RIFE's final flows (`flow_list[-1]`); RIFE's output is mask * W0 + (1 - mask) * W1, so W0 and W1 are its two
single-source candidates. Everything through ToonCrafter's resize (short side 320) and centre crop. No ground truth, no sketch. Keys amt_<name> (uint8,
named as in the AMT cache so `toon_composite.py` reads it unchanged) and u_<name> (float16).
usage: python -I scripts/diagnostics/rife_uncertainty_cache.py ATD12K_DATA --names NAMES.json [--split val] --dl ../external_dl --ckpt runs/RIFE426_lpips/best.pth --out OUT.npz
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import load_rgb  # noqa: E402
from external_film_rife import load_rife, warp  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--names", required=True)
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--dl", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    names = json.load(open(a.names))
    run = load_rife(os.path.join(a.dl, "rife_v426"), dev, ckpt=a.ckpt, scale=1.0)
    net = run.net
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    if a.split == "val":
        from models.frame_interp.atd12k import Atd12k
        va = Atd12k(a.data, names, False)
        to8 = lambda t: torch.from_numpy((t.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).permute(2, 0, 1).float() / 255.0  # as toon_sketch.py
    base = os.path.join(a.data, "datasets", "test_2k_540p")
    res = {}
    with torch.no_grad():
        for k, n in enumerate(names):
            if a.split == "val":
                it = va[k]
                i0, i1 = to8(it["i0"])[None].to(dev), to8(it["i1"])[None].to(dev)
            else:
                i0, i1 = (load_rgb(os.path.join(base, n, f"frame{j}.png"))[None].to(dev) for j in (1, 3))
            h, w = i0.shape[-2:]
            ph, pw = ((h - 1) // 128 + 1) * 128, ((w - 1) // 128 + 1) * 128
            a0, a1 = (F.pad(x, (0, pw - w, 0, ph - h)) for x in (i0, i1))
            flows, _, merged = net(torch.cat([a0, a1], 1), 0.5, [16, 8, 4, 2, 1])
            fl = flows[-1]
            outs = [merged[-1], warp(a0, fl[:, :2]), warp(a1, fl[:, 2:4])]
            outs = [tf(o[..., :h, :w].clamp(0, 1)[0]).permute(1, 2, 0).cpu().numpy() for o in outs]
            u = cv2.GaussianBlur(np.abs(outs[1] - outs[2]).mean(2), (0, 0), 4)
            res[f"amt_{n}"] = (outs[0] * 255 + 0.5).astype(np.uint8)
            res[f"u_{n}"] = u.astype(np.float16)
            if k % 20 == 0:
                print(f"{k + 1}/{len(names)} {n}: mean U {u.mean():.4f}", flush=True)
    np.savez_compressed(a.out, **res)
    print("done", a.out)


if __name__ == "__main__":
    main()
