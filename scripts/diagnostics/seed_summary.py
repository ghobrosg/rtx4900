"""Aggregate per-seed test results (RESEARCH_LOG.md section 17).

usage: python scripts/diagnostics/seed_summary.py RESULTS_DIR_GLOB [--json out.json]
  e.g. python scripts/diagnostics/seed_summary.py "inference/results/seeds_*"

Reads the per_sample.csv written by inference/compare.py in every matching folder. Models must be labelled
<base> for seed 0 and <base>_s<k> for seed k (use compare.py --labels), e.g. A, A_s1, A_s2, B_flow20_aug_s1.
Several comparison folders may contain the same model; per-triplet values are merged by triplet id.

Prints, per base model: test PSNR / SSIM / LPIPS per seed, mean and sample standard deviation over seeds; and for
selected pairs of base models the per-seed paired difference (same seed index in both), whether its sign is the same
in every seed, and whether the mean difference exceeds both models' seed standard deviations (the decision rule).
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st

PAIRS = [("B_flow20_aug", "A"), ("B_flow20", "A"), ("B_flow20_aug", "B_flow20")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pattern")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    data = {}  # label -> {metric: {id: value}}
    for d in sorted(glob.glob(a.pattern)):
        f = os.path.join(d, "per_sample.csv")
        if not os.path.exists(f):
            continue
        for row in csv.DictReader(open(f)):
            for k, v in row.items():
                m = re.match(r"(.+)_(psnr|ssim|lpips)$", k)
                if m and m.group(1) not in ("Warp blend", "Average"):
                    data.setdefault(m.group(1), {}).setdefault(m.group(2), {})[row["id"]] = float(v)
    if not data:
        raise SystemExit("no per_sample.csv found")
    split = lambda lab: (re.sub(r"_s\d+$", "", lab), int(m.group(1)) if (m := re.search(r"_s(\d+)$", lab)) else 0)
    per = {}  # base -> seed -> metric -> mean
    for lab, mm in data.items():
        base, seed = split(lab)
        per.setdefault(base, {})[seed] = {k: sum(v.values()) / len(v) for k, v in mm.items()}
        per[base][seed]["n"] = len(mm["psnr"])
    out = {"models": {}, "pairs": {}}
    print(f"{'model':16s} {'seeds':>5s} | {'PSNR per seed':36s} {'mean':>7s} {'std':>6s} | {'SSIM mean':>9s} {'LPIPS mean':>10s} {'LPIPS std':>9s}")
    for base, seeds in sorted(per.items()):
        ks = sorted(seeds)
        ps = [seeds[k]["psnr"] for k in ks]
        ss = [seeds[k]["ssim"] for k in ks]
        ls = [seeds[k]["lpips"] for k in ks]
        sd = lambda x: st.stdev(x) if len(x) > 1 else float("nan")
        print(f"{base:16s} {len(ks):5d} | {' '.join(f'{x:.3f}' for x in ps):36s} {st.mean(ps):7.3f} {sd(ps):6.3f} | "
              f"{st.mean(ss):9.4f} {st.mean(ls):10.4f} {sd(ls):9.4f}")
        out["models"][base] = dict(seeds=ks, psnr=ps, ssim=ss, lpips=ls, psnr_mean=st.mean(ps), psnr_std=sd(ps))
    print("\nper-seed paired difference in test PSNR (dB), same seed index in both models:")
    for x, y in PAIRS:
        if x not in per or y not in per:
            continue
        ks = sorted(set(per[x]) & set(per[y]))
        d = [per[x][k]["psnr"] - per[y][k]["psnr"] for k in ks]
        if not d:
            continue
        same = all(v > 0 for v in d) or all(v < 0 for v in d)
        sx = st.stdev([per[x][k]["psnr"] for k in per[x]]) if len(per[x]) > 1 else float("nan")
        sy = st.stdev([per[y][k]["psnr"] for k in per[y]]) if len(per[y]) > 1 else float("nan")
        big = abs(st.mean(d)) > max(sx, sy) if len(ks) > 1 else False
        verdict = "REAL by the rule" if (same and big and len(ks) >= 3) else "not established"
        print(f"  {x} - {y}: " + " ".join(f"s{k}:{v:+.3f}" for k, v in zip(ks, d)) +
              f" | mean {st.mean(d):+.3f}, same sign in all seeds: {same}, mean > both seed stds: {big} -> {verdict} ({len(ks)} seeds)")
        out["pairs"][f"{x}-{y}"] = dict(seeds=ks, diffs=d, mean=st.mean(d), same_sign=same, exceeds_std=big, verdict=verdict)
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
