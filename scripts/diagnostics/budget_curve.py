"""Sketch budget curve (RESEARCH_LOG.md section 86b; descriptive). Runs in the project venv.

Frozen AMT pipeline of section 85 (per-pixel median of the ToonCrafter + a2s_clean samples, drift gate d on the median, s = inf), with the U threshold t
swept over the VALIDATION U quantiles 50, 60, 70, 80, 85, 90, 95, 97.5, 99%. Per test set and level: mean masked share of the frame and mean PSNR gain over
the base model (PSNR only). Writes OUT.npz and prints a table. Thresholds are not re-chosen from this curve.
usage: python -I scripts/diagnostics/budget_curve.py ATD12K_DATA --cache_val ../diag_e88/amt_val.npz --sets ../diag_e87/out:../diag_e87/names.json:../diag_e88/amt_test.npz,... --out OUT.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toon_composite import comp, drift, psnr, rd, soft, spread  # noqa: E402

QS = (50, 60, 70, 80, 85, 90, 95, 97.5, 99)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--cache_val", required=True)
    p.add_argument("--sets", required=True, help="comma list of TEST_DIR:NAMES.json:CACHE.npz")
    p.add_argument("--d", type=float, default=0.0206)
    p.add_argument("--samples", default=",_s7,_s2024")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cv = np.load(a.cache_val)
    allu = np.concatenate([cv[k].astype(np.float32).ravel() for k in cv.files if k.startswith("u_")])
    grid = [float(np.percentile(allu, q)) for q in QS]
    sfx = a.samples.split(",")
    res = {}
    for si, spec in enumerate(a.sets.split(",")):
        tdir, nfile, cache = spec.split(":")
        names = json.load(open(nfile))
        ct = np.load(cache)
        lv = np.array([json.load(open(os.path.join(a.data, "datasets", "test_2k_annotations", n, n + ".json")))["level"] for n in names])
        gain, share = np.zeros((len(QS), len(names))), np.zeros((len(QS), len(names)))
        for j, n in enumerate(names):
            am = ct[f"amt_{n}"].astype(np.float32) / 255.0
            u = ct[f"u_{n}"].astype(np.float32)
            g = rd(os.path.join(tdir, n, "gt.png"))
            _, med = spread([rd(os.path.join(tdir, n, f"a2s_clean{s}.png")) for s in sfx])
            pa = psnr(am, g)
            for i, t in enumerate(grid):
                m = soft(u > t)
                if drift(med, am, m) > a.d:
                    m = np.zeros_like(m)
                gain[i, j] = psnr(comp(med, am, m, False), g) - pa
                share[i, j] = m.mean()
        res[f"set{si + 1}_gain"], res[f"set{si + 1}_share"], res[f"set{si + 1}_levels"] = gain, share, lv
        print(f"\nset {si + 1} ({tdir}): quantile | share L0 / L1 / L2 | gain L0 / L1 / L2 (dB)")
        for i, q in enumerate(QS):
            print(f"  q{q:5.1f} t={grid[i]:.4f} | " + " / ".join(f"{share[i, lv == l].mean():5.1%}" for l in (0, 1, 2)) + " | "
                  + " / ".join(f"{gain[i, lv == l].mean():+.2f}" for l in (0, 1, 2)), flush=True)
    np.savez(a.out, quantiles=np.array(QS), t=np.array(grid), **res)


if __name__ == "__main__":
    main()
