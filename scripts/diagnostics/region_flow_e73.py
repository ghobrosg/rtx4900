"""E3 stage 1 (RESEARCH_LOG.md section 73): a crude colour-region flow, the idea of AnimeInterp's segment-guided matching in miniature. No learning, CPU only.

For each triplet: both frames are reduced to 1/4 resolution, colours are quantised jointly (k-means, 8 colours, Lab space) so the two frames share a palette, flat regions = connected components of one colour with at least 12 pixels
(about 200 pixels at full resolution), regions of frame 1 are matched to regions of frame 3 with the Hungarian algorithm (cost = same palette colour required, |log area ratio| and centroid distance relative to the frame diagonal;
unmatched cost fixed), matched centroid shifts become a piecewise-constant flow (zero for unmatched regions and for pixels in no region). Output files have the format of flow_cache_e73.py ((4, H/4, W/4) float16, full-resolution pixels).
usage: python -I scripts/diagnostics/region_flow_e73.py ATD12K_DATA --out DIR
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import load_rgb  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402

K, MIN_AREA, UNMATCHED = 8, 12, 0.9


def regions(lab_img, labels):
    comps = []
    for c in range(K):
        n, cc, st, cen = cv2.connectedComponentsWithStats((labels == c).astype(np.uint8), connectivity=4)
        for j in range(1, n):
            if st[j, cv2.CC_STAT_AREA] >= MIN_AREA:
                comps.append((c, int(st[j, cv2.CC_STAT_AREA]), cen[j], j, cc))
    return comps


def region_flow(i0, i1):
    """i0, i1: HxWx3 uint8 RGB at the working (1/4) resolution; returns flows (4, H, W) in working-resolution pixels."""
    h, w = i0.shape[:2]
    lab = cv2.cvtColor(np.concatenate([i0, i1], 1), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    _, lbl, _ = cv2.kmeans(lab, K, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0), 1, cv2.KMEANS_PP_CENTERS)
    lbl = lbl.reshape(h, 2 * w)
    A, B = regions(None, lbl[:, :w]), regions(None, lbl[:, w:])
    flow = np.zeros((4, h, w), np.float32)
    if not A or not B:
        return flow
    diag = float(np.hypot(h, w))
    C = np.full((len(A), len(B)), 10.0)
    for i, (ca, aa, pa, _, _) in enumerate(A):
        for j, (cb, ab, pb, _, _) in enumerate(B):
            if ca == cb:
                C[i, j] = 0.5 * abs(np.log(aa / ab)) + float(np.hypot(*(pb - pa))) / diag
    ri, ci = linear_sum_assignment(C)
    for i, j in zip(ri, ci):
        if C[i, j] >= UNMATCHED:
            continue
        sh = B[j][2] - A[i][2]
        flow[0:2][:, A[i][4] == A[i][3]] = np.array(sh, np.float32)[:, None]
        flow[2:4][:, B[j][4] == B[j][3]] = -np.array(sh, np.float32)[:, None]
    return flow


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    for split in ("val", "test"):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)

    def work(t):
        x = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        return cv2.resize(x, (x.shape[1] // 4, x.shape[0] // 4), interpolation=cv2.INTER_AREA)

    for i in range(len(va_names)):
        s = va_ds[i]
        np.save(os.path.join(a.out, "val", f"{i}.npy"), (4.0 * region_flow(work(s["i0"]), work(s["i1"]))).astype(np.float16))
    print("validation done", flush=True)
    for i, n in enumerate(tnames):
        i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png")) for k in (1, 3))
        np.save(os.path.join(a.out, "test", f"{i}.npy"), (4.0 * region_flow(work(i0), work(i1))).astype(np.float16))
        if (i + 1) % 250 == 0:
            print("test", i + 1, flush=True)
    print("done")


if __name__ == "__main__":
    main()
