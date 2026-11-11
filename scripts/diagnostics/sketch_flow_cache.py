"""Stage 1 of the sketch-guided experiment (RESEARCH_LOG.md section 78): simulated inbetween sketches and SEA-RAFT flows from the sketch to each key frame.

Line drawing of a frame: pixels whose grey level is more than 0.08 below their 15x15 local mean, drawn as black lines on white, Gaussian sigma 1.
Sketch arms: clean = line drawing of the true middle frame; rough = clean with a smooth random displacement (amplitude about 3 px, correlation length about
20 px) and 30% of the stroke components deleted (seeded per triplet); wrong = line drawing of frame 0 (a control without information about the middle).
For each arm: F(sketch -> frame-0 lines) and F(sketch -> frame-1 lines) with SEA-RAFT (TSKH432-M, scale 0), stored at 1/4 resolution (area average, values in
full-resolution pixels) as float16 `OUT/<arm>/{val,test}/<index>.npy` of shape (4, H/4, W/4) = [Fm0x, Fm0y, Fm1x, Fm1y] (AMT's middle-to-key flows).
Separate process because SEA-RAFT and AMT both define a package called `utils`.
usage: python -I scripts/diagnostics/sketch_flow_cache.py ATD12K_DATA --out DIR [--n_test 2000]
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import HF_TSKH, SINTEL_M  # noqa: E402
from atd12k_check import load_rgb  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.searaft import estimate_flow, load_searaft  # noqa: E402

ARMS = ("clean", "rough", "wrong")


def lines(img):
    """img HxWx3 float in [0, 1] -> binary dark-line mask."""
    g = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    return g < cv2.blur(g, (15, 15)) - 0.08


def render(mask):
    """binary line mask -> 1x3xHxW tensor, black lines on white, sigma 1."""
    im = cv2.GaussianBlur(np.where(mask, 0.0, 1.0).astype(np.float32), (0, 0), 1.0)
    return torch.from_numpy(np.repeat(im[None], 3, 0))[None]


def roughen(mask, seed):
    rng = np.random.RandomState(seed)
    h, w = mask.shape
    n, cc = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    drop = rng.rand(n) < 0.3
    drop[0] = True
    keep = (~drop[cc]) & mask
    dx, dy = (cv2.GaussianBlur(rng.randn(h, w).astype(np.float32), (0, 0), 20) for _ in range(2))
    s = 3.0 / max(np.abs(dx).max(), np.abs(dy).max(), 1e-6)
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(keep.astype(np.float32), xs + s * dx, ys + s * dy, cv2.INTER_LINEAR) > 0.5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--out", required=True)
    p.add_argument("--n_test", type=int, default=2000)
    a = p.parse_args()
    dev = torch.device("cuda")
    raft = load_searaft(dev, cfg=SINTEL_M, hf_id=HF_TSKH, scale=0)
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))[: a.n_test]
    for arm in ARMS:
        for split in ("val", "test"):
            os.makedirs(os.path.join(a.out, arm, split), exist_ok=True)

    def save(split, idx, i0, gt, i1, seed):
        np_ = lambda t: t[0].permute(1, 2, 0).cpu().numpy()
        l0, lm, l1 = lines(np_(i0)), lines(np_(gt)), lines(np_(i1))
        k0, k1 = render(l0).to(dev), render(l1).to(dev)
        sk = {"clean": lm, "rough": roughen(lm, seed), "wrong": l0}
        with torch.no_grad():
            for arm in ARMS:
                s = render(sk[arm]).to(dev)
                f = torch.cat([estimate_flow(raft, s, k0), estimate_flow(raft, s, k1)], 1)
                f = F.adaptive_avg_pool2d(f, (f.shape[-2] // 4, f.shape[-1] // 4))
                np.save(os.path.join(a.out, arm, split, f"{idx}.npy"), f[0].half().cpu().numpy())

    for i in range(len(va_names)):
        s = va_ds[i]
        save("val", i, s["i0"][None], s["gt"][None], s["i1"][None], i)
    print("validation done", flush=True)
    for i, n in enumerate(tnames):
        i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None] for k in (1, 2, 3))
        save("test", i, i0, gt, i1, 100000 + i)
        if (i + 1) % 250 == 0:
            print("test", i + 1, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
