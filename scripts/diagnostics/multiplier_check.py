"""How well does repeating the midpoint model give 4x on real consecutive frames? (RESEARCH_LOG.md section 28). No training.

usage: python -I scripts/diagnostics/multiplier_check.py ANIMERUN_TEST_DIR [--runs runs] [--n 60] --ckpts NAME=path ...

For AnimeRun test clips: take frames k and k+4 as inputs and predict the three frames between them (times 1/4, 1/2, 3/4) with the recursive
midpoint scheme of inference/interpolate.py (level 1 gives the midpoint, level 2 the quarter points from generated frames); PSNR against the real
frames k+1..k+3, per time, against three training-free baselines (a time-aware warp blend with vanilla TSKH432-M flow, a linear blend of the two inputs, the nearest input). The time 1/2 frame is
a direct prediction; 1/4 and 3/4 use one generated frame as input, so the gap shows how much quality is lost by feeding the model its own output.
Frame k and k+4 are 4 frames apart in the clip, so the motion is larger than between neighbouring frames.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "..", "inference"))
sys.path.insert(0, HERE)
from animerun_check import frames_of, load_img, sample  # noqa: E402
from interpolate import between  # noqa: E402
from common import Interpolator  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402
from models.frame_interp.searaft import estimate_flow, load_searaft  # noqa: E402
from models.frame_interp.splatting import ALPHA, HOLE_THRESH, backwarp, fill_holes, splat  # noqa: E402


@torch.no_grad()
def timed_warp_blend(raft, i0, i1, t):
    """Training-free frame at time t (0 < t < 1) between i0 and i1: splat i0 by t*F01 and i1 by (1-t)*F10 (same occlusion handling as the
    midpoint version), blend with weights (1-t) and t. This is what an arbitrary-time method would start from; it needs no training."""
    f01, f10 = estimate_flow(raft, i0, i1), estimate_flow(raft, i1, i0)
    z0 = -ALPHA * (i0 - backwarp(i1, f01)).abs().mean(1, keepdim=True)
    z1 = -ALPHA * (i1 - backwarp(i0, f10)).abs().mean(1, keepdim=True)
    w0, c0 = splat(i0, t * f01, z0)
    w1, c1 = splat(i1, (1 - t) * f10, z1)
    fb = (1 - t) * i0 + t * i1
    w0, w1 = fill_holes(w0, c0 > HOLE_THRESH, fb), fill_holes(w1, c1 > HOLE_THRESH, fb)
    return ((1 - t) * w0 + t * w1).clamp(0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--runs", default="runs")
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--ckpts", nargs="+", required=True, metavar="NAME=CKPT", help="checkpoint paths relative to --runs")
    a = p.parse_args()
    dev = torch.device("cuda")
    interps = {n.split("=")[0]: Interpolator(os.path.join(a.runs, n.split("=", 1)[1]), dev) for n in a.ckpts}
    raft = load_searaft(dev, cfg="config/eval/sintel-M.json", hf_id="MemorySlices/Tartan-C-T-TSKH432x960-M", scale=0)
    quads = sample([(s, k) for s in sorted(os.listdir(os.path.join(a.root, "Flow"))) for k in frames_of(a.root, s)[:-4]], a.n)
    for md in ("colour", "contour"):
        res = {m: [[], [], []] for m in [*interps, "time-aware warp blend", "linear blend", "nearest input"]}
        for s, k in quads:
            fr = [load_img(a.root, s, md, k + j)[None].to(dev) for j in range(5)]
            with torch.no_grad():
                for m, it in interps.items():
                    seq = list(between(it, fr[0][0], fr[4][0], 2))  # the 3 new frames
                    for j in range(3):
                        res[m][j].append(psnr(seq[j][None].clamp(0, 1), fr[j + 1], reduce=False).item())
                for j, t in enumerate((0.25, 0.5, 0.75)):
                    res["time-aware warp blend"][j].append(psnr(timed_warp_blend(raft, fr[0], fr[4], t), fr[j + 1], reduce=False).item())
                    res["linear blend"][j].append(psnr((1 - t) * fr[0] + t * fr[4], fr[j + 1], reduce=False).item())
                    res["nearest input"][j].append(psnr(fr[0] if t < 0.5 else fr[4] if t > 0.5 else 0.5 * (fr[0] + fr[4]), fr[j + 1], reduce=False).item())
        print(f"\n===== {md}: {len(quads)} clips of 5 frames; PSNR (dB) of the predicted frames at time 1/4, 1/2, 3/4 between frame k and k+4")
        for m, v in res.items():
            print(f"  {m:22s} {np.mean(v[0]):6.2f} {np.mean(v[1]):6.2f} {np.mean(v[2]):6.2f}   mean {np.mean([np.mean(x) for x in v]):6.2f}")


if __name__ == "__main__":
    main()
