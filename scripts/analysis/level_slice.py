"""Per-level and hard-slice comparison of two models from an eval_models.py per-triplet CSV (RESEARCH_LOG.md section 64, S1)."""
import csv
import json
import os
import sys

import numpy as np

D = "c:/Users/Adriana/Documents/School/CSC490"
csv_path, new, ref = sys.argv[1], sys.argv[2], sys.argv[3]
rows = {r["triplet"]: r for r in csv.DictReader(open(csv_path))}
names = sorted(rows)
lv = np.array([json.load(open(f"{D}/atd12k_data/datasets/test_2k_annotations/{n}/{n}.json"))["level"] for n in names])
sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(f"{D}/overnight/final_atd12k/atd12k_per_triplet.csv"))}
sc = np.array([sl[n] for n in names])
hard = sc <= np.sort(sc)[len(names) // 10 - 1]
g = lambda m, q: np.array([float(rows[n][f"{m}|{q}"]) if rows[n][f"{m}|{q}"] not in ("", "nan") else np.nan for n in names])
rng = np.random.RandomState(0)
print(f"{len(names)} triplets, hard slice {int(hard.sum())}")
for q in ("psnr", "lpips", "dists", "ef"):
    for nm, k in (("all", np.ones(len(names), bool)), ("L0", lv == 0), ("L1", lv == 1), ("L2", lv == 2), ("hard", hard)):
        d = (g(new, q) - g(ref, q))[k]
        d = d[~np.isnan(d)]
        bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)]
        print(f"{q:6s} {nm:5s} n={k.sum():4d} {new} - {ref}: {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]   ({ref} {np.nanmean(g(ref, q)[k]):.4f}, {new} {np.nanmean(g(new, q)[k]):.4f})")
