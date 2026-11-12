"""Paired difference between two saved composites of toon_composite.py (U_comp of A minus U_comp of B), per level, 2,000 bootstrap resamples (RESEARCH_LOG.md section 85).
usage: python -I scripts/diagnostics/composite_diff.py A.npz B.npz [--key_a U_comp] [--key_b U_comp]"""
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("a"); p.add_argument("b")
p.add_argument("--key_a", default="U_comp"); p.add_argument("--key_b", default="U_comp")
a = p.parse_args()
A, B = np.load(a.a), np.load(a.b)
assert list(A["names"]) == list(B["names"])
lv = A["levels"]; rng = np.random.RandomState(0)
for m in ("psnr", "dists"):
    out = []
    for L in (0, 1, 2):
        d = (A[f"{a.key_a}_{m}"] - B[f"{a.key_b}_{m}"])[lv == L]
        bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)]
        out.append(f"L{L} {d.mean():+.{2 if m == 'psnr' else 4}f} [{np.percentile(bs, 2.5):+.{2 if m == 'psnr' else 4}f}, {np.percentile(bs, 97.5):+.{2 if m == 'psnr' else 4}f}]")
    print(m, " | ".join(out))
if "Disney_v4_20_044383_s2" in list(A["names"]):
    i = list(A["names"]).index("Disney_v4_20_044383_s2")
    print(f"Alice psnr {A[a.key_a + '_psnr'][i]:.2f} vs {B[a.key_b + '_psnr'][i]:.2f}")
