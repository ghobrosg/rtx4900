"""Paired bootstrap differences of adversarial arms against the matching headline seeds (RESEARCH_LOG.md section 65). usage: python -I paired_pairs.py CSV new1:ref1,new2:ref2,..."""
import csv
import sys

import numpy as np

rows = list(csv.reader(open(sys.argv[1])))
h = rows[0]
D = np.array([[float(x) if x not in ("", "nan") else np.nan for x in r[1:]] for r in rows[1:]])
c = {n: i for i, n in enumerate(h[1:])}
rng = np.random.default_rng(0)
for pair in sys.argv[2].split(","):
    new, ref = pair.split(":")
    out = []
    for q in ("psnr", "lpips", "dists", "cd", "ef", "en"):
        d = D[:, c[f"{new}|{q}"]] - D[:, c[f"{ref}|{q}"]]
        d = d[~np.isnan(d)]
        bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
        out.append(f"{q} {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f},{np.percentile(bs, 97.5):+.4f}]")
    print(f"{new} - {ref}: " + " | ".join(out))
