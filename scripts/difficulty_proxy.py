"""Motion-size proxy for ATD-12K triplets (RESEARCH_LOG.md section 50).

The training set has no difficulty labels, the test set has levels 0/1/2. Proxy = mean absolute gray-level difference between the two input frames (frame1 vs frame3) after
resizing both to 480x270 (0-255 scale); the same measure was used when building the Sakuga triplets (manifest endpoint_diff, half resolution). Writes OUT_CSV with columns split,name,diff,
and prints how the proxy relates to the test levels (mean per level, Spearman) so that the "hard" threshold can be justified.

usage: python -I scripts/difficulty_proxy.py ATD12K_DATA OUT_CSV [--workers 12]
"""
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def diff(job):
    split, name, path1, path3 = job
    a, b = (cv2.resize(cv2.cvtColor(cv2.imread(p)[..., :3], cv2.COLOR_BGR2GRAY), (480, 270), interpolation=cv2.INTER_AREA).astype(np.float32) for p in (path1, path3))
    return split, name, float(np.abs(a - b).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    base = os.path.join(a.data, "datasets")
    jobs = []
    for n in sorted(os.listdir(os.path.join(base, "train_10k"))):
        jobs.append(("train", n, os.path.join(base, "train_10k", n, "frame1.jpg"), os.path.join(base, "train_10k", n, "frame3.jpg")))
    for n in sorted(os.listdir(os.path.join(base, "test_2k_540p"))):
        jobs.append(("test", n, os.path.join(base, "test_2k_540p", n, "frame1.png"), os.path.join(base, "test_2k_540p", n, "frame3.png")))
    with Pool(a.workers) as pool:
        rows = pool.map(diff, jobs, chunksize=32)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "name", "diff"])
        w.writerows(rows)
    te = [(n, d) for s, n, d in rows if s == "test"]
    lv = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n, _ in te])
    d = np.array([x for _, x in te])
    from scipy.stats import spearmanr
    print("test proxy by level: " + "  ".join(f"L{l}: mean {d[lv == l].mean():.1f} (median {np.median(d[lv == l]):.1f})" for l in (0, 1, 2)) + f" | Spearman with level {spearmanr(d, lv)[0]:+.3f}")
    tr = np.array([x for s, _, x in rows if s == "train"])
    print("train proxy quantiles 33/50/67/90%:", np.percentile(tr, [33, 50, 67, 90]).round(1).tolist(), "| test quantiles:", np.percentile(d, [33, 50, 67, 90]).round(1).tolist())


if __name__ == "__main__":
    main()
