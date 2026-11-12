"""Video demo and flicker check of the frozen compositing pipeline (RESEARCH_LOG.md section 89; descriptive). Runs in the project venv.

For each x2 triplet of the clip (`clip_triplets.py`): AMT (cache), median of the ToonCrafter samples, and the frozen composite (U mask t, drift gate d,
s = inf). Reports per method the mean PSNR of the dropped frames and the flicker proxy defined in advance: mean |G(output - truth)|, G a Gaussian of
sigma 8 px (low-frequency colour and brightness error), plus its frame-to-frame change. Writes x2 videos (real frames alternating with each method's
dropped-frame estimate, 512x320 crop) and a side-by-side video, outside the repository (coursework only).
usage: python -I scripts/diagnostics/clip_demo.py --clip ../diag_e92/clip --out_dir ../diag_e92/out --cache ../diag_e92/amt_clip_s.npz --video_out ../diag_e92/videos
"""
import argparse
import json
import os
import sys

import cv2
import imageio
import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toon_composite import comp, drift, psnr, rd, soft, spread  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clip", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--video_out", required=True)
    p.add_argument("--t", type=float, default=0.0293)
    p.add_argument("--d", type=float, default=0.0206)
    p.add_argument("--fps", type=float, default=23.976)
    a = p.parse_args()
    names = json.load(open(os.path.join(a.clip, "names.json")))
    ct = np.load(a.cache)
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    crop = lambda path: tf(torch.from_numpy(rd(path)).permute(2, 0, 1)).permute(1, 2, 0).numpy()
    M = {k: {"psnr": [], "lf": []} for k in ("amt", "toon_median", "composite")}
    seq = {k: [] for k in M}
    gts, reals, shares = [], [], []
    for k, n in enumerate(names):
        am = ct[f"amt_{n}"].astype(np.float32) / 255.0
        u = ct[f"u_{n}"].astype(np.float32)
        g = rd(os.path.join(a.out_dir, n, "gt.png"))
        _, med = spread([rd(os.path.join(a.out_dir, n, f"a2s_clean{s}.png")) for s in ("", "_s7", "_s2024")])
        m = soft(u > a.t)
        if drift(med, am, m) > a.d:
            m = np.zeros_like(m)
        out = {"amt": am, "toon_median": med, "composite": comp(med, am, m, False)}
        shares.append(float(m.mean()))
        r0 = crop(os.path.join(a.clip, "triplets", n, "frame1.png"))
        for key, o in out.items():
            M[key]["psnr"].append(psnr(o, g))
            M[key]["lf"].append(float(np.abs(cv2.GaussianBlur(o - g, (0, 0), 8)).mean()))
            seq[key] += [r0, o]
        gts.append(g)
        reals.append(r0)
        if k == len(names) - 1:
            last = crop(os.path.join(a.clip, "triplets", n, "frame3.png"))
            for key in seq:
                seq[key].append(last)
    print(f"{len(names)} dropped frames; masked share mean {np.mean(shares):.1%}, gated {sum(s == 0 for s in shares)}")
    for key in M:
        lf = np.array(M[key]["lf"])
        print(f"  {key:12s} PSNR {np.mean(M[key]['psnr']):.2f} (min {np.min(M[key]['psnr']):.2f}) | flicker proxy mean {lf.mean() * 255:.2f}/255, max {lf.max() * 255:.2f}/255, mean frame-to-frame change {np.abs(np.diff(lf)).mean() * 255:.2f}/255")
    os.makedirs(a.video_out, exist_ok=True)
    to8 = lambda x: (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    for key in seq:
        w = imageio.get_writer(os.path.join(a.video_out, f"x2_{key}.mp4"), fps=a.fps, codec="libx264", quality=8, macro_block_size=1, pixelformat="yuv420p")
        for f in seq[key]:
            w.append_data(to8(f))
        w.close()
    w = imageio.get_writer(os.path.join(a.video_out, "side_by_side.mp4"), fps=a.fps, codec="libx264", quality=8, macro_block_size=1, pixelformat="yuv420p")
    for fa, fb, fc in zip(seq["amt"], seq["composite"], seq["toon_median"]):
        w.append_data(to8(np.hstack([fa, fb, fc])))
    w.close()
    np.savez(os.path.join(a.video_out, "clip_scores.npz"), names=np.array(names), share=np.array(shares), **{f"{k}_{q}": np.array(M[k][q]) for k in M for q in M[k]})
    print("videos in", a.video_out, "(left to right in side_by_side: AMT | composite | median ToonCrafter)")


if __name__ == "__main__":
    main()
