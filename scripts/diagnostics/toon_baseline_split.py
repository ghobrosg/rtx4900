"""[Section 68 variant of toon_baseline.py: --split test|train]
ToonCrafter zero-shot on ATD-12K triplets (RESEARCH_LOG.md section 52). Runs in the ToonCrafter environment (Python 3.10, torch 2.0.0) from the ToonCrafter checkout.

ToonCrafter (Xing et al., 2024; Apache-2.0) is an image-to-video diffusion model for cartoon interpolation: given the first and last frame it generates 16 frames at 512x320 (frames 0 and 15 are the inputs).
We feed frame1 and frame3 of an ATD-12K triplet (960x540) through ToonCrafter's own resize (short side to 320) and centre crop (512x320), with an empty text prompt, no sketch guidance, 50 DDIM steps, guidance 7.5,
eta 1.0, frame stride (fs) 10 as in the authors' script, seed 123. The video writer is bypassed so the frames are not compressed. The two frames nearest to the temporal middle, 7 and 8, are saved as lossless PNGs
together with the ground-truth middle frame passed through the same resize and crop (so that every method can be compared on exactly the same 512x320 region).

usage (from ~/csc490/tooncrafter, venv .venv_toon): python scripts/diagnostics/toon_baseline.py ATD12K_DATA --selection selection.json --out OUT_DIR [--limit N]
selection.json: list of triplet names (e.g. 25 level-0, 25 level-1, 50 level-2 test triplets, seeded random).
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision import transforms


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., :3], cv2.COLOR_BGR2RGB)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--selection", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--toon_dir", default=os.path.expanduser("~/csc490/tooncrafter"))
    p.add_argument("--fs", type=int, default=10)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--split", choices=["test", "train"], default="test")
    a = p.parse_args()
    names = json.load(open(a.selection))
    if a.limit:
        names = names[: a.limit]
    out = os.path.abspath(a.out)
    data = os.path.abspath(a.data)
    os.makedirs(out, exist_ok=True)
    os.chdir(a.toon_dir)
    sys.path.insert(0, a.toon_dir)
    import scripts.gradio.i2v_test_application as m
    cap = {}
    m.save_videos = lambda videos, path, filenames=None, fps=8: cap.__setitem__("v", videos.detach().float().cpu())
    net = m.Image2Video(result_dir=os.path.join(out, "_tmp"), resolution="320_512")
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    base = os.path.join(data, "datasets", "test_2k_540p" if a.split == "test" else "train_10k")
    ext = "png" if a.split == "test" else "jpg"
    t_all = time.time()
    for k, n in enumerate(names):
        d = os.path.join(out, n)
        if os.path.exists(os.path.join(d, "pred8.png")):
            continue
        f1, f2, f3 = (read_rgb(os.path.join(base, n, f"frame{i}.{ext}")) for i in (1, 2, 3))
        t0 = time.time()
        net.get_image(f1, "", steps=a.steps, cfg_scale=7.5, eta=1.0, fs=a.fs, seed=123, image2=f3)
        v = ((cap["v"][0, 0] + 1) / 2).clamp(0, 1)  # c, t, h, w
        os.makedirs(d, exist_ok=True)
        for t in (7, 8):
            cv2.imwrite(os.path.join(d, f"pred{t}.png"), cv2.cvtColor((v[:, t].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        gt = tf(torch.from_numpy(f2).permute(2, 0, 1).float() / 255.0)
        cv2.imwrite(os.path.join(d, "gt.png"), cv2.cvtColor((gt.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        print(f"{k + 1}/{len(names)} {n}: {time.time() - t0:.1f}s (video {tuple(cap['v'].shape)})", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min")


if __name__ == "__main__":
    main()
