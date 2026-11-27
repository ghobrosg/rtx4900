"""Stage 1 of the pipeline trials (AMT side; project venv). Caches, at ToonCrafter's 512x320 crop, AMT-S crop 512 at scale 1 ("s1") and with the
half-scale motion blend ("blend", t0 / w from `amt_scale_blend_crop.py`'s validation choice), each with its uncertainty map U and the static map.

Trial sample (no ground truth used to pick it): from the 500 `split_atd` validation triplets, the N with the largest share of the frame that the
frozen threshold t = 0.0293 hands to ToonCrafter (scale-1 U), i.e. where the generator matters most. Validation only: test set 2 is not touched.
Writes OUT/names.json and OUT/cache_{s1,blend}.npz (format of `amt_uncertainty_cache.py`: amt_<name> uint8, u_<name> / s_<name> float16).
usage: python -I scripts/diagnostics/amt_trial_cache.py D:/datasets/atd12k --amt_dir models/AMT --amt_ckpt checkpoints/AMT-S_crop512/last.pth --t0 4 --w 16 --n 10 --out OUT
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
from external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402

T_FROZEN = 0.0293
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def soft(binary):
    return np.clip(cv2.GaussianBlur(cv2.dilate(binary.astype(np.uint8), KER).astype(np.float32), (0, 0), 3), 0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt_ckpt", required=True)
    p.add_argument("--t0", type=float, required=True)
    p.add_argument("--w", type=float, required=True)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    amt = load_amt(amt_dir, "S", dev)
    amt.load_state_dict(torch.load(a.amt_ckpt, map_location="cpu", weights_only=True))
    amt.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    import networks.blocks.multi_flow as mf
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    to8 = lambda t: torch.from_numpy((t.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).permute(2, 0, 1).float() / 255.0  # as toon_sketch.py
    npi = lambda x: tf(x)[0].permute(1, 2, 0).cpu().numpy()
    k = int(6 * 8) | 1

    _, names = split_atd(a.data, 500)
    va = Atd12k(a.data, names, False)
    res = {}
    with torch.no_grad():
        for i, n in enumerate(names):
            it = va[i]
            i0, i1 = to8(it["i0"])[None].to(dev), to8(it["i1"])[None].to(dev)
            p1, p5 = InputPadder(i0.shape, 16), InputPadder(i0.shape, 32)
            a0, a1 = p1.pad(i0, i1)
            b0, b1 = p5.pad(i0, i1)
            o1, o5 = {}, {}
            for f in (None, 1.0, 0.0):
                mf.FORCE_MASK = f
                o = amt(a0, a1, emb, scale_factor=1.0, eval=f is not None)
                o1[f] = npi(p1.unpad(o["imgt_pred"]).clamp(0, 1))
                if f is None:
                    mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0].cpu().numpy()
                    mag = npi(torch.from_numpy(cv2.GaussianBlur(mag, (k, k), 8))[None, None].repeat(1, 3, 1, 1))[..., 0]
                o5[f] = npi(p5.unpad(amt(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1))
            mf.FORCE_MASK = None
            m = np.clip((mag - a.t0) / a.w, 0, 1)[..., None]
            outs = {"s1": o1, "blend": {f: (1 - m) * o1[f] + m * o5[f] for f in o1}}
            k0, k1 = npi(i0), npi(i1)
            st = cv2.GaussianBlur(np.abs(k0 - k1).max(2), (0, 0), 2).astype(np.float16)
            for key, o in outs.items():
                u = cv2.GaussianBlur(np.abs(o[1.0] - o[0.0]).mean(2), (0, 0), 4)
                res[(key, n)] = dict(amt=(o[None] * 255 + 0.5).astype(np.uint8), u=u.astype(np.float16), s=st, share=float(soft(u > T_FROZEN).mean()))
            if i % 100 == 0:
                print(f"{i + 1}/{len(names)}", flush=True)
    order = sorted(names, key=lambda n: -res[("s1", n)]["share"])[: a.n]
    os.makedirs(a.out, exist_ok=True)
    json.dump(order, open(os.path.join(a.out, "names.json"), "w"), indent=0)
    for key in ("s1", "blend"):
        np.savez_compressed(os.path.join(a.out, f"cache_{key}.npz"), **{f"{q}_{n}": res[(key, n)][q] for n in order for q in ("amt", "u", "s")})
    print("trial sample (ToonCrafter share of the frame, s1 -> blend):")
    for n in order:
        print(f"  {n}: {res[('s1', n)]['share'] * 100:.1f}% -> {res[('blend', n)]['share'] * 100:.1f}%")


if __name__ == "__main__":
    main()
