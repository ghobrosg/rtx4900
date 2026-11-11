"""ToonCrafter with sketch guidance on ATD-12K test triplets (RESEARCH_LOG.md section 83). Runs in the separate ToonCrafter environment
(`CSC490/external_dl/toon/venv`, which reuses the project's torch) from the checkout of ToonCrafter_with_SketchGuidance (Apache-2.0; official ToonCrafter
weights `Doubiiu/ToonCrafter` model.ckpt and sketch_encoder.ckpt).

Settings as section 52 (`toon_baseline.py`): ToonCrafter's own resize (short side 320) and centre crop to 512x320, empty prompt, 50 DDIM steps, guidance 7.5,
eta 1.0, frame stride 10, seed 123; frames 0 and 15 are the inputs and frame 8 is compared with the true middle frame (same resize and crop). Sketch guidance:
16 control frames, all blank except frame 8, which carries the sketch (black lines on white, as the demo expects; ToonCrafter inverts it), control scale 0.6
(the demo default). Arms: none (no control input: plain ToonCrafter), clean (line map of the true middle frame), rough (amplitude 3 px, 30% of strokes deleted,
seeded with 100000 + the triplet's index in the sorted test list, as in `sketch_amt_eval.py`), wrong (control: line map of frame 1). The sketches come from
`models/frame_interp/sketch.py`, the same generator as the sketch-reading AMT model. Frames are written as lossless PNG; scoring is done separately.
usage (cwd = the ToonCrafter checkout, ToonCrafter venv): python scripts/diagnostics/toon_sketch.py ATD12K_DATA --names NAMES.json --repo RTX4900 --out DIR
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

ARMS = ("none", "clean", "rough", "wrong")


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., :3], cv2.COLOR_BGR2RGB)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--names", required=True)
    p.add_argument("--repo", required=True, help="path of the rtx4900 repository (for the shared sketch generator)")
    p.add_argument("--out", required=True)
    p.add_argument("--control_scale", type=float, default=0.6)
    a = p.parse_args()
    names = json.load(open(a.names))
    out, data = os.path.abspath(a.out), os.path.abspath(a.data)
    sys.path.insert(0, os.path.abspath(a.repo))
    from models.frame_interp.sketch import line_mask, roughen
    sys.path.insert(0, os.getcwd())
    import scripts.gradio.i2v_test_application as m
    cap, guides = {}, {}
    m.save_videos = lambda videos, path, filenames=None, fps=8: cap.__setitem__("v", videos.detach().float().cpu())
    m.extract_frames = lambda path: guides.get("frames", [])  # our in-memory control frames instead of reading a video file
    net = m.Image2Video(result_dir=os.path.join(out, "_tmp"), resolution="320_512")
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    base = os.path.join(data, "datasets", "test_2k_540p")
    order = sorted(os.listdir(base))
    t_all = time.time()
    for k, n in enumerate(names):
        f1, f2, f3 = (read_rgb(os.path.join(base, n, f"frame{i}.png")) for i in (1, 2, 3))
        mm = line_mask(f2.astype(np.float32) / 255.0)
        sk = {"clean": mm, "rough": roughen(mm, np.random.RandomState(100000 + order.index(n)), 3.0, 0.3), "wrong": line_mask(f1.astype(np.float32) / 255.0)}
        d = os.path.join(out, n)
        os.makedirs(d, exist_ok=True)
        if not os.path.exists(os.path.join(d, "gt.png")):
            gt = tf(torch.from_numpy(f2).permute(2, 0, 1).float() / 255.0)
            cv2.imwrite(os.path.join(d, "gt.png"), cv2.cvtColor((gt.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        for arm in ARMS:
            if os.path.exists(os.path.join(d, f"{arm}.png")):
                continue
            t0 = time.time()
            if arm == "none":
                guides["frames"] = []
                net.get_image(f1, "", steps=50, cfg_scale=7.5, eta=1.0, fs=10, seed=123, image2=f3, frame_guides=None, control_scale=a.control_scale)
            else:
                blank = np.full(f1.shape, 255, np.uint8)
                frame8 = np.where(sk[arm][..., None], 0, 255).astype(np.uint8).repeat(3, 2)
                guides["frames"] = [frame8 if t == 8 else blank for t in range(16)]
                net.get_image(f1, "", steps=50, cfg_scale=7.5, eta=1.0, fs=10, seed=123, image2=f3, frame_guides="in-memory", control_scale=a.control_scale)
            v = ((cap["v"][0, 0] + 1) / 2).clamp(0, 1)  # c, t, h, w
            cv2.imwrite(os.path.join(d, f"{arm}.png"), cv2.cvtColor((v[:, 8].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            print(f"{k + 1}/{len(names)} {n} {arm}: {time.time() - t0:.1f}s", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
