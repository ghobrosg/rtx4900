"""Stage 2 of section 81 (RESEARCH_LOG.md): a thin-plate-spline (TPS) keypoint motion field for the middle frame, after Zhu et al. (AAAI 2025, line-art
inbetweening), adapted to coloured frames. CPU only, no learning, no download (OpenCV SIFT).

For each triplet: SIFT keypoints on frame 1 and frame 3 (grey, full resolution), mutual nearest-neighbour matches that pass Lowe's ratio test (0.75) and move at
most 30% of the frame diagonal; each match (p0, p1) puts a control point at the midpoint m = (p0 + p1) / 2 of the middle frame. Two regularised TPS maps are
fitted, m -> p0 and m -> p1 (lambda = --reg x mean squared control-point spacing), with one robust pass that drops matches whose residual exceeds 8 px and refits.
The dense middle-to-key flows F_m0(x) = T0(x) - x and F_m1(x) = T1(x) - x are evaluated on the 1/4 grid. Triplets with fewer than --min_pts surviving matches get
a zero flow (and a flag). Output in the format read by sketch_inject.py: (5, H/4, W/4) float16, [Fm0x, Fm0y, Fm1x, Fm1y] in full-resolution pixels plus a confidence channel
exp(-d^2 / (2 x 40^2)), d = distance to the nearest control point (stage 2b: the TPS is trusted only near its keypoints; sketch_inject uses it for arms ending in _local).
usage: python -I scripts/diagnostics/tps_flow.py ATD12K_DATA --out DIR/tps
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402

SIGMA = 40.0  # px at full resolution; section 81 stage 2b (local trust region of the TPS)


def tps_fit(src, dst, lam):
    """Thin-plate spline from src (N, 2) to dst (N, 2); returns a function mapping (M, 2) points."""
    n = len(src)
    d2 = ((src[:, None] - src[None]) ** 2).sum(2)
    K = np.where(d2 > 0, d2 * np.log(d2 + 1e-12), 0.0) + lam * np.eye(n)
    P = np.hstack([np.ones((n, 1)), src])
    A = np.zeros((n + 3, n + 3))
    A[:n, :n], A[:n, n:], A[n:, :n] = K, P, P.T
    b = np.zeros((n + 3, 2))
    b[:n] = dst
    coef = np.linalg.solve(A, b)
    w, aff = coef[:n], coef[n:]

    def f(x):
        r2 = ((x[:, None] - src[None]) ** 2).sum(2)
        U = np.where(r2 > 0, r2 * np.log(r2 + 1e-12), 0.0)
        return U @ w + np.hstack([np.ones((len(x), 1)), x]) @ aff
    return f


def matches(g0, g1, sift, max_shift):
    k0, d0 = sift.detectAndCompute(g0, None)
    k1, d1 = sift.detectAndCompute(g1, None)
    if d0 is None or d1 is None or len(k0) < 3 or len(k1) < 3:
        return np.zeros((0, 2)), np.zeros((0, 2))
    bf = cv2.BFMatcher(cv2.NORM_L2)
    f = bf.knnMatch(d0, d1, k=2)
    r = bf.knnMatch(d1, d0, k=1)
    back = {m[0].queryIdx: m[0].trainIdx for m in r if m}
    p0, p1 = [], []
    for m in f:
        if len(m) == 2 and m[0].distance < 0.75 * m[1].distance and back.get(m[0].trainIdx) == m[0].queryIdx:
            a, b = np.array(k0[m[0].queryIdx].pt), np.array(k1[m[0].trainIdx].pt)
            if np.linalg.norm(a - b) <= max_shift:
                p0.append(a); p1.append(b)
    return np.array(p0).reshape(-1, 2), np.array(p1).reshape(-1, 2)


def flow_for(f0, f1, sift, reg, min_pts):
    h, w = f0.shape[:2]
    g0, g1 = (cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (f0, f1))
    p0, p1 = matches(g0, g1, sift, 0.3 * np.hypot(h, w))
    gy, gx = np.mgrid[0:h // 4, 0:w // 4]
    grid = np.stack([gx.ravel() * 4 + 1.5, gy.ravel() * 4 + 1.5], 1).astype(np.float64)
    out = np.zeros((5, h // 4, w // 4), np.float32)  # channel 4: confidence exp(-d^2 / (2 sigma^2)), d = distance to the nearest control point
    if len(p0) < min_pts:
        return out, len(p0)
    m = (p0 + p1) / 2
    for _ in range(2):  # fit, drop matches with residual > 8 px, refit
        sp = np.mean(np.sqrt(((m[:, None] - m[None]) ** 2).sum(2)))
        lam = reg * sp ** 2
        T0, T1 = tps_fit(m, p0, lam), tps_fit(m, p1, lam)
        res = np.maximum(np.linalg.norm(T0(m) - p0, axis=1), np.linalg.norm(T1(m) - p1, axis=1))
        keep = res <= 8.0
        if keep.all() or keep.sum() < min_pts:
            break
        m, p0, p1 = m[keep], p0[keep], p1[keep]
    fm0, fm1 = T0(grid) - grid, T1(grid) - grid
    out[0], out[1] = fm0[:, 0].reshape(h // 4, w // 4), fm0[:, 1].reshape(h // 4, w // 4)
    out[2], out[3] = fm1[:, 0].reshape(h // 4, w // 4), fm1[:, 1].reshape(h // 4, w // 4)
    d2 = ((grid[:, None] - m[None]) ** 2).sum(2).min(1)
    out[4] = np.exp(-d2 / (2.0 * SIGMA ** 2)).reshape(h // 4, w // 4)
    return out, len(m)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--out", required=True)
    p.add_argument("--reg", type=float, default=0.01)
    p.add_argument("--min_pts", type=int, default=8)
    a = p.parse_args()
    sift = cv2.SIFT_create(nfeatures=2000)
    base = os.path.join(a.data, "datasets")
    tr_names, va_names = split_atd(a.data, 500)
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    va_ds = Atd12k(a.data, va_names, False)
    stats = {}
    for split, names, root in (("val", va_names, None), ("test", tnames, "test_2k_540p")):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
        cnt = []
        for i, n in enumerate(names):
            if split == "val":  # through the dataset class, so the geometry (scaled to 540 px high) is exactly what the evaluation sees
                s_ = va_ds[i]
                fr = [cv2.cvtColor((s_[k].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR) for k in ("i0", "i1")]
            else:
                fr = [cv2.imread(os.path.join(base, root, n, f"frame{k}.png"), cv2.IMREAD_COLOR) for k in (1, 3)]
            fl, k = flow_for(fr[0], fr[1], sift, a.reg, a.min_pts)
            np.save(os.path.join(a.out, split, f"{i}.npy"), fl.astype(np.float16))
            cnt.append(k)
            if (i + 1) % 250 == 0:
                print(split, i + 1, "median matches", int(np.median(cnt)), flush=True)
        stats[split] = dict(median_matches=float(np.median(cnt)), share_zero=float(np.mean(np.array(cnt) < a.min_pts)))
        print(split, stats[split], flush=True)
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
