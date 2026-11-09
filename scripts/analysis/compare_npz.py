"""Paired comparison of two per-triplet result files (.npz from scale_blend.py / flow_inject_e73.py) overall, per difficulty level and on the hard slice (RESEARCH_LOG.md section 75).
usage: python -I scripts/analysis/compare_npz.py NEW.npz NEW_KEY REF.npz REF_KEY   (keys: s1, s05, inj, policy, blend)
Prints NEW - REF for PSNR, LPIPS, Chamfer, edge F-score with 95% bootstrap CIs (2,000 resamples) for PSNR."""
import sys

import numpy as np

new_f, new_k, ref_f, ref_k = sys.argv[1:5]
a, b = np.load(new_f), np.load(ref_f)
assert (a["tnames"] == b["tnames"]).all(), "triplet order differs"
lv, hard = a["levels"], a["hard"].astype(bool)
rng = np.random.RandomState(0)


def ci(d):
    m = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)]
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


sets = {"all": np.ones(len(lv), bool), "L0": lv == 0, "L1": lv == 1, "L2": lv == 2, "hard": hard}
print(f"{new_f}:{new_k}  minus  {ref_f}:{ref_k}")
for s, m in sets.items():
    d = a[f"{new_k}_psnr"][m] - b[f"{ref_k}_psnr"][m]
    lo, hi = ci(d)
    print(f"  {s:5s} n={m.sum():4d}  PSNR {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  (new {a[f'{new_k}_psnr'][m].mean():.3f}, ref {b[f'{ref_k}_psnr'][m].mean():.3f})")
for q, fmt in (("lpips", "+.4f"), ("cd", "+.2f"), ("ef", "+.4f")):
    d = np.nanmean(a[f"{new_k}_{q}"] - b[f"{ref_k}_{q}"])
    print(f"  all {q} {d:{fmt}}")
