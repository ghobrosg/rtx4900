"""Near-duplicate check between Sakuga triplets and the ATD-12K test set (RESEARCH_LOG.md section 46).

dHash (8x8 gradient hash, 64 bits) of every Sakuga triplet's middle frame is compared with the middle frame (frame2) of every ATD-12K test triplet; pairs with Hamming
distance <= --thr are listed. Writes flagged Sakuga triplet names to OUT_CSV so training can exclude them.

usage: python -I scripts/sakuga_leak_check.py SAKUGA_TRIPLET_DIR ATD12K_DATA OUT_CSV [--thr 8]
"""
import argparse
import csv
import os

import cv2
import numpy as np


def dhash(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sakuga")
    p.add_argument("atd")
    p.add_argument("out")
    p.add_argument("--thr", type=int, default=8)
    a = p.parse_args()
    names = sorted(os.listdir(os.path.join(a.sakuga, "triplets")))
    S = np.stack([dhash(os.path.join(a.sakuga, "triplets", n, "frame2.jpg")) for n in names])
    base = os.path.join(a.atd, "datasets", "test_2k_540p")
    T = np.stack([dhash(os.path.join(base, n, "frame2.png")) for n in sorted(os.listdir(base))])
    ham = (S[:, None, :] != T[None, :, :]).sum(2)
    d = ham.min(1)
    flagged = [names[i] for i in np.where(d <= a.thr)[0]]
    print(f"{len(names)} Sakuga triplets vs {len(T)} ATD-12K test; minimum Hamming distance quantiles: {np.percentile(d, [0, 1, 5, 50]).tolist()}; flagged (<= {a.thr}): {len(flagged)}")
    with open(a.out, "w", newline="") as f:
        csv.writer(f).writerows([[n] for n in flagged])


if __name__ == "__main__":
    main()
