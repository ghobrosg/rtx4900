"""Analyses the JSON files downloaded from the rating page (RESEARCH_LOG.md section 61): ratings_<alias>.json, one per rater.

For every pair type (ours_vs_published, ours_vs_plain, catch) it reports wins for the first-listed model ("x", ours or the real frame), losses, ties, the preference rate with ties counted as half, and a
95% Wilson interval (trials treated as independent; with few raters the interval ignores rater-to-rater variation, which a per-rater table makes visible). Also: catch-trial accuracy per rater, the
rate of choosing the left image A (position bias) and the median seconds per answer (very short answers suggest low attention).

usage: python -I scripts/human_check/analyze_ratings.py RATINGS_FOLDER_OR_FILES...
"""
import glob
import json
import math
import os
import sys


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    files = []
    for a in sys.argv[1:] or ["."]:
        files += glob.glob(os.path.join(a, "ratings_*.json")) if os.path.isdir(a) else [a]
    rows = []
    for f in files:
        d = json.load(open(f))
        rows += [dict(r, rater=d["alias"]) for r in d["results"]]
    raters = sorted({r["rater"] for r in rows})
    print(f"{len(rows)} answers from {len(raters)} rater(s): {raters}\n")
    for t in sorted({r["type"] for r in rows}, key=lambda t: (t == "catch", t)):  # any pair types (version 1: ours_vs_*; version 2: final_vs_*_H / _R), catch last
        rs = [r for r in rows if r["type"] == t]
        if not rs:
            continue
        w = sum(r["pick"] == "x" for r in rs)
        l = sum(r["pick"] == "y" for r in rs)
        ties = sum(r["pick"] == "none" for r in rs)
        score = (w + 0.5 * ties) / len(rs)
        lo, hi = wilson(w + 0.5 * ties, len(rs))
        print(f"{t:18s} n={len(rs):3d}: first-listed wins {w}, loses {l}, ties {ties} -> preference {100 * score:.0f}% (95% Wilson {100 * lo:.0f}% to {100 * hi:.0f}%)"
              + ("" if t != "catch" else "   [first = the real frame, so this is the catch-trial accuracy]"))
    print("\nper rater:")
    for who in raters:
        rs = [r for r in rows if r["rater"] == who]
        cat = [r for r in rs if r["type"] == "catch"]
        ok = sum(r["pick"] == "x" for r in cat)
        main_ = [r for r in rs if r["type"] != "catch"]
        pref = (sum(r["pick"] == "x" for r in main_) + 0.5 * sum(r["pick"] == "none" for r in main_)) / max(len(main_), 1)
        a_rate = sum(r["choice"] == "A" for r in rs) / len(rs)
        secs = sorted(r["seconds"] for r in rs)
        print(f"  {who}: catch {ok}/{len(cat)} correct; ours preferred in {100 * pref:.0f}% of the non-catch pairs; chose the left image in {100 * a_rate:.0f}%; median {secs[len(secs) // 2]:.1f} s per answer")
    print("\nlargest disagreements with the metrics are best inspected by triplet name:")
    for r in rows:
        if r["type"] != "catch" and r["pick"] == "y":
            print(f"  rater preferred {r['y']} over {r['x']}: {r['triplet']} ({r['type']})")


if __name__ == "__main__":
    main()
