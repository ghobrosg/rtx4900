"""AMT outputs and AMT's own uncertainty map at ToonCrafter's 512x320 crop (RESEARCH_LOG.md section 85). Runs in the project venv.

Per triplet: the AMT crop-512 output (seed 0, scale 1) and its two committed single-source candidates (blending mask forced to frame 0 / frame 1; hook
`FORCE_MASK`, section 77), all through ToonCrafter's resize (short side 320) and centre crop. U = |W0 - W1| averaged over RGB, Gaussian-smoothed (sigma 4 px).
No ground truth and no sketch are used. Test triplets are read from test_2k_540p; validation triplets through the dataset class, exactly as `toon_sketch.py`
reads them, so the crops match the ToonCrafter outputs. Writes OUT.npz with amt_<name> (uint8 320x512x3) and u_<name> (float16 320x512).
usage: python -I scripts/diagnostics/amt_uncertainty_cache.py ATD12K_DATA --names NAMES.json [--split val] --amt_dir models/AMT --amt_ckpt runs/AMT-S_crop512/last.pth --out OUT.npz
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--names", required=True)
    p.add_argument("--split", choices=["test", "val", "sakuga"], default="test")
    p.add_argument("--ext", default="jpg")
    p.add_argument("--sakuga", default="", help="section 86d: Sakuga triplet folder")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt_ckpt", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    names = json.load(open(a.names))
    amt = load_amt(os.path.abspath(a.amt_dir), "S", dev)
    amt.load_state_dict(torch.load(a.amt_ckpt, map_location="cpu", weights_only=True)); amt.eval()
    sys.path.insert(0, os.path.abspath(a.amt_dir))
    from utils.utils import InputPadder
    import networks.blocks.multi_flow as mf
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    if a.split == "val":
        from models.frame_interp.atd12k import Atd12k
        va = Atd12k(a.data, names, False)
        to8 = lambda t: torch.from_numpy((t.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).permute(2, 0, 1).float() / 255.0  # same 8-bit frames as toon_sketch.py
    base = os.path.join(a.data, "datasets", "test_2k_540p")
    res = {}
    with torch.no_grad():
        for k, n in enumerate(names):
            if a.split == "val":
                it = va[k]
                i0, i1 = to8(it["i0"])[None].to(dev), to8(it["i1"])[None].to(dev)
            elif a.split == "sakuga":
                i0, i1 = (load_rgb(os.path.join(a.sakuga, "triplets", n, f"frame{j}.{a.ext}"))[None].to(dev) for j in (1, 3))
            else:
                i0, i1 = (load_rgb(os.path.join(base, n, f"frame{j}.png"))[None].to(dev) for j in (1, 3))
            pd = InputPadder(i0.shape, 16)
            a0, a1 = pd.pad(i0, i1)
            outs = []
            for f in (None, 1.0, 0.0):
                mf.FORCE_MASK = f
                outs.append(tf(pd.unpad(amt(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0]).permute(1, 2, 0).cpu().numpy())
            mf.FORCE_MASK = None
            u = cv2.GaussianBlur(np.abs(outs[1] - outs[2]).mean(2), (0, 0), 4)
            res[f"amt_{n}"] = (outs[0] * 255 + 0.5).astype(np.uint8)
            res[f"u_{n}"] = u.astype(np.float16)
            k0, k1 = (tf(x[0]).permute(1, 2, 0).cpu().numpy() for x in (i0, i1))  # section 87: static map of the key frames
            res[f"s_{n}"] = cv2.GaussianBlur(np.abs(k0 - k1).max(2), (0, 0), 2).astype(np.float16)
            if k % 20 == 0:
                print(f"{k + 1}/{len(names)} {n}: mean U {u.mean():.4f}", flush=True)
    np.savez_compressed(a.out, **res)
    print("done", a.out)


if __name__ == "__main__":
    main()
