"""Exploratory probe (RESEARCH_LOG.md section 35): is the ground-truth middle frame of an animation triplet really the temporal midpoint?

Training-free. For each triplet, the endpoint frames are warped to time t with SEA-RAFT flow (forward splatting, vanilla TSKH432-M, scale 0) and blended
(1-t)*W0 + t*W1, for t on a grid. We record PSNR against the ground-truth middle frame for every t, the best t per triplet, and the oracle gain over t = 0.5.
The same probe runs on Vimeo-90K test triplets (whose middle frame IS the temporal midpoint of real video) as a control, because the per-triplet best t also
absorbs flow errors; only an excess spread on animation over Vimeo can be attributed to timing.

usage: python -I scripts/diagnostics/timing_probe.py ATD12K_DATA VIMEO_TRIPLET_DIR [--n 400] [--out OUT_DIR]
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
from animerun_check import sample  # noqa: E402
from atd12k_check import load_rgb  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402
from models.frame_interp.searaft import estimate_flow, load_searaft  # noqa: E402
from models.frame_interp.splatting import ALPHA, HOLE_THRESH, backwarp, fill_holes, splat  # noqa: E402

TS = [round(0.30 + 0.05 * k, 2) for k in range(9)]  # 0.30 ... 0.70


@torch.no_grad()
def blend_at(t, i0, i1, f01, f10):
    z0 = -ALPHA * (i0 - backwarp(i1, f01)).abs().mean(1, keepdim=True)
    z1 = -ALPHA * (i1 - backwarp(i0, f10)).abs().mean(1, keepdim=True)
    w0, c0 = splat(i0, t * f01, z0)
    w1, c1 = splat(i1, (1 - t) * f10, z1)
    fb = (1 - t) * i0 + t * i1
    w0, w1 = fill_holes(w0, c0 > HOLE_THRESH, fb), fill_holes(w1, c1 > HOLE_THRESH, fb)
    return ((1 - t) * w0 + t * w1).clamp(0, 1)


def probe(name, triplets, raft, dev, out):
    rows = []
    for k, (i0, gt, i1, meta) in enumerate(triplets):
        i0, gt, i1 = i0[None].to(dev), gt[None].to(dev), i1[None].to(dev)
        f01, f10 = estimate_flow(raft, i0, i1), estimate_flow(raft, i1, i0)
        p = [psnr(blend_at(t, i0, i1, f01, f10), gt, reduce=False).item() for t in TS]
        rows.append((meta, p))
        if (k + 1) % 100 == 0:
            print(f"  {name} {k + 1}", flush=True)
    P = np.array([r[1] for r in rows])
    best = np.array(TS)[P.argmax(1)]
    i5 = TS.index(0.5)
    gain = P.max(1) - P[:, i5]
    print(f"\n{name}: {len(rows)} triplets")
    print("  mean PSNR by t: " + " ".join(f"{t:.2f}:{v:.2f}" for t, v in zip(TS, P.mean(0))))
    print(f"  best t: mean {best.mean():.3f}, std {best.std():.3f}; share with |best-0.5| >= 0.10: {100 * (np.abs(best - 0.5) >= 0.1 - 1e-9).mean():.1f}%; share at exactly 0.5: {100 * (best == 0.5).mean():.1f}%")
    print(f"  oracle-t gain over t=0.5: mean {gain.mean():.3f} dB, median {np.median(gain):.3f} dB, 90th pct {np.percentile(gain, 90):.3f} dB")
    with open(os.path.join(out, f"timing_{name}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet", "level", "best_t", "gain_db"] + [f"psnr_t{t}" for t in TS])
        for (meta, p), b, g in zip(rows, best, gain):
            w.writerow([meta[0], meta[1], b, g] + p)
    return best, gain, np.array([r[0][1] for r in rows])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("atd")
    p.add_argument("vimeo")
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--out", default="timing_out")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda")
    raft = load_searaft(dev, cfg="config/eval/sintel-M.json", hf_id="MemorySlices/Tartan-C-T-TSKH432x960-M", scale=0)
    base = os.path.join(a.atd, "datasets")
    names = sample(sorted(os.listdir(os.path.join(base, "test_2k_540p"))), a.n)

    def atd():
        for n in names:
            ann = json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))
            yield (*(load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png")) for k in (1, 2, 3)), (n, ann["level"]))

    ids = sample([l.strip() for l in open(os.path.join(a.vimeo, "tri_testlist.txt")) if l.strip()], a.n)

    def vim():
        for t in ids:
            d = os.path.join(a.vimeo, "sequences", t)
            yield (*(load_rgb(os.path.join(d, f"im{k}.png")) for k in (1, 2, 3)), (t, -1))

    b_a, g_a, lv = probe("atd12k", atd(), raft, dev, a.out)
    b_v, g_v, _ = probe("vimeo", vim(), raft, dev, a.out)
    for l in np.unique(lv):
        print(f"ATD level {l}: best t mean {b_a[lv == l].mean():.3f}, oracle gain {g_a[lv == l].mean():.3f} dB")
    print(f"\nexcess oracle gain, animation minus Vimeo control: {g_a.mean() - g_v.mean():+.3f} dB; excess best-t std: {b_a.std() - b_v.std():+.3f}")


if __name__ == "__main__":
    main()
