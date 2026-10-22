"""Hard-case analysis of per-triplet results (RESEARCH_LOG.md section 50).

Reads the per-triplet CSV written by external_baselines.py (columns '<arm>|psnr', '<arm>|lpips', '<arm>|cd', '<arm>|ef', ...) and the test levels; the HARD SLICE is the 200 test triplets (10%) with the
lowest PSNR of an independent reference model (B_atd_frozen from the final ATD-12K pass), so the slice is not chosen with the arms under test. Prints, per arm, PSNR by level and on the hard slice, and paired
differences against --ref (95% bootstrap CI) for overall, level 0, level 2 and the hard slice.

usage: python -I scripts/diagnostics/hard_slice.py PER_TRIPLET.csv --ref ARM --arms A,B,C [--slice_csv atd12k_per_triplet.csv --slice_col "B_atd_frozen|psnr"]
"""
import argparse
import csv

import numpy as np


def boot(d, rng, n=2000):
    d = d[~np.isnan(d)]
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
    g = lambda arm, q: np.array([float(rows[n][f"{arm}|{q}"]) for n in names])
    rng = np.random.RandomState(0)
    arms = [a.ref] + a.arms.split(",")
    print(f"{len(names)} triplets; hard slice = {int(hard.sum())} lowest-PSNR triplets of {a.slice_col}\n")
    print(f"{'arm':22s} {'all':>7s} {'L0':>7s} {'L1':>7s} {'L2':>7s} {'hard':>7s} | LPIPS   Chamfer")
    for m in arms:
        ps = g(m, "psnr")
        print(f"{m:22s} {ps.mean():7.3f} {ps[lv == 0].mean():7.3f} {ps[lv == 1].mean():7.3f} {ps[lv == 2].mean():7.3f} {ps[hard].mean():7.3f} | {g(m, 'lpips').mean():.4f}  {np.nanmean(g(m, 'cd')):.2f}")
    print(f"\npaired PSNR differences against {a.ref} (95% bootstrap CI):")
    for m in a.arms.split(","):
        d = g(m, "psnr") - g(a.ref, "psnr")
        out = []
        for nm, mask in (("all", np.ones(len(d), bool)), ("L0", lv == 0), ("L2", lv == 2), ("hard", hard)):
            lo, hi = boot(d[mask], rng)
            out.append(f"{nm} {d[mask].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        dl, dc = g(m, "lpips") - g(a.ref, "lpips"), g(m, "cd") - g(a.ref, "cd")
        print(f"  {m:20s} " + " | ".join(out) + f" | LPIPS {dl.mean():+.4f} Chamfer {np.nanmean(dc):+.2f}")


if __name__ == "__main__":
    main()
