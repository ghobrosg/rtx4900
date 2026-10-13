"""Read-only sanity checks on the cached SEA-RAFT flows (RESEARCH_LOG.md sections 4).

usage: python scripts/diagnostics/verify_cache.py VIMEO_ROOT CACHE [all|test]

Checks: every flow.npy present and the same size; shape/dtype/finite/non-zero on a random sample of 300;
flow magnitude; forward-backward cycle error; and the direction/sign convention (warping I1 with +F01 must
reproduce I0 better than no warp or -F01). The sample excludes the last 200 files written (may be mid-write).
"""
import collections
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def load_rgb(p):
    return torch.from_numpy(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255


def warp(img, flow):  # backward warp: out(x) = img(x + flow(x))
    _, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    gx = (xs + flow[0]) / (W - 1) * 2 - 1
    gy = (ys + flow[1]) / (H - 1) * 2 - 1
    return F.grid_sample(img[None], torch.stack([gx, gy], -1)[None], align_corners=True, padding_mode="border")[0]


def read(vimeo, name):
    return [l.strip() for l in open(os.path.join(vimeo, name)) if l.strip()]


def main():
    vimeo, cache = sys.argv[1], sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else "all"
    train, test = read(vimeo, "tri_trainlist.txt"), read(vimeo, "tri_testlist.txt")
    ids = train + test

    sizes, present = collections.Counter(), []
    for t in ids:
        p = os.path.join(cache, t, "flow.npy")
        if os.path.exists(p):
            sizes[os.path.getsize(p)] += 1
            present.append(t)
    print(f"flow.npy present: {len(present)}/{len(ids)}")
    print("distinct file sizes:", dict(sizes), "(expect one value =", 4 * 256 * 448 * 2 + 128, ")")

    random.seed(0)
    pool = present[:-200] if split == "all" and len(present) < len(ids) else present
    if split == "test":
        pool = [t for t in present if t in set(test)]
    sample = random.sample(pool, 300)
    bad, mags, maxes, cyc, e_none, e_pos, e_neg, e_pos10 = 0, [], [], [], [], [], [], []
    for t in sample:
        a = np.load(os.path.join(cache, t, "flow.npy"))
        if a.shape != (4, 256, 448) or a.dtype != np.float16 or not np.isfinite(a).all() or not a.any():
            bad += 1
            print("BAD", t, a.shape, a.dtype)
            continue
        f = torch.from_numpy(a.astype(np.float32))
        f01, f10 = f[:2], f[2:]
        mags.append(f01.norm(dim=0).mean().item())
        maxes.append(f01.norm(dim=0).max().item())
        d = os.path.join(vimeo, "sequences", t)
        i0, i1 = load_rgb(os.path.join(d, "im1.png")), load_rgb(os.path.join(d, "im3.png"))
        e_none.append((i0 - i1).abs().mean().item())
        e_pos.append((i0 - warp(i1, f01)).abs().mean().item())
        e_neg.append((i0 - warp(i1, -f01)).abs().mean().item())
        e_pos10.append((i1 - warp(i0, f10)).abs().mean().item())
        cyc.append((f01 + warp(f10, f01)).norm(dim=0).median().item())

    print(f"pool: {len(pool)}  bad files in sample: {bad}/{len(sample)}")
    print(f"|F01| mean over frames: {np.mean(mags):.2f}px  worst-case max: {np.max(maxes):.1f}px")
    print(f"median cycle error: {np.median(cyc):.3f}px")
    print(f"photometric L1 I0 vs warp(I1,+F01): {np.mean(e_pos):.4f}   (no warp {np.mean(e_none):.4f}, wrong sign {np.mean(e_neg):.4f})")
    print(f"photometric L1 I1 vs warp(I0,+F10): {np.mean(e_pos10):.4f}")
    print("frames where +F01 beats no-warp:", sum(p < n for p, n in zip(e_pos, e_none)), "/", len(e_pos))
    print("frames where +F01 beats -F01   :", sum(p < n for p, n in zip(e_pos, e_neg)), "/", len(e_pos))


if __name__ == "__main__":
    main()
