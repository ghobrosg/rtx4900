"""Paired bootstrap CIs of the adversarial arms against the headline fine-tune (head_s0), from the per-triplet CSVs written by eval_models.py (section 62 claim rule)."""
import csv
import sys

import numpy as np

rng = np.random.default_rng(0)
for ds in ("atd", "sakuga"):
    rows = list(csv.reader(open(f"c:/Users/Adriana/Documents/School/CSC490/diag_eval3/eval_{ds}_S.csv")))
    h = rows[0]
    data = np.array([[float(x) if x not in ("", "nan") else np.nan for x in r[1:]] for r in rows[1:]])
    col = {n: i for i, n in enumerate(h[1:])}
    print(ds, len(data), "triplets")
    for arm in ("gan_a001", "gan_a003"):
        out = []
        for q in ("psnr", "lpips", "dists", "cd", "ef", "en"):
            d = data[:, col[f"{arm}|{q}"]] - data[:, col[f"head_s0|{q}"]]
            d = d[~np.isnan(d)]
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            out.append(f"{q} {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
        print(" ", arm, "vs head_s0:", " | ".join(out))
