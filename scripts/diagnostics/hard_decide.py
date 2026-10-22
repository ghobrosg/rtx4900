"""Applies the pre-registered claim rule of RESEARCH_LOG.md section 50 and prints the hard-case arms that qualify for replication (one arm name per line; nothing else on stdout).

Rule: against the control arm, level-2 PSNR rises by at least +0.3 dB with a 95% bootstrap CI excluding zero, the hard-slice (200 test triplets with the lowest PSNR of the independent model B_atd_frozen) CI
excludes zero on the positive side, and level-0 and overall PSNR fall by at most 0.1 dB. Details go to stderr.

usage: python -I scripts/diagnostics/hard_decide.py PER_TRIPLET.csv --ref CONTROL --arms A,B,C [--slice_csv ... --slice_col ...]
"""
import argparse
import csv
import sys

import numpy as np


def boot(d, rng, n=2000):
    m = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)]
    return np.percentile(m, [2.5, 97.5])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--ref", required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    p.add_argument("--slice_col", default="B_atd_frozen|psnr")
    a = p.parse_args()
    rows = {r["triplet"]: r for r in csv.DictReader(open(a.csv))}
    sl = {r["triplet"]: float(r[a.slice_col]) for r in csv.DictReader(open(a.slice_csv))}
    names = sorted(rows)
    lv = np.array([int(rows[n]["level"]) for n in names])
    ref_scores = np.array([sl[n] for n in names])
    hard = ref_scores <= np.sort(ref_scores)[len(names) // 10 - 1]
    g = lambda arm: np.array([float(rows[n][f"{arm}|psnr"]) for n in names])
    rng = np.random.RandomState(0)
    for m in a.arms.split(","):
        d = g(m) - g(a.ref)
        l2, lo2, hi2 = d[lv == 2].mean(), *boot(d[lv == 2], rng)
        lh, hih = boot(d[hard], rng)
        ok = l2 >= 0.3 and lo2 > 0 and lh > 0 and d[lv == 0].mean() >= -0.1 and d.mean() >= -0.1
        print(f"{m}: L2 {l2:+.3f} [{lo2:+.3f}, {hi2:+.3f}] hard {d[hard].mean():+.3f} [{lh:+.3f}, {hih:+.3f}] L0 {d[lv == 0].mean():+.3f} all {d.mean():+.3f} -> {'QUALIFIES' if ok else 'does not qualify'}", file=sys.stderr)
        if ok:
            print(m)


if __name__ == "__main__":
    main()
