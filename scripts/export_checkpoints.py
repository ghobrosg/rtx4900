"""Copy the checkpoints we cite in the report into checkpoints/ (committed to the PRIVATE course repository so the instructor can run them).

Each run folder gets best.pth, config.json and, for Model C type runs, raft_best.pth, so `--runs checkpoints` works with inference/compare.py, interpolate.py and
scripts/diagnostics/atd12k_check.py exactly like `--runs runs`. last.pth and optimizer-free extras are not copied. Identical files (the frozen SEA-RAFT copies) are stored
once by git. No single file may exceed 90 MB (GitHub rejects 100 MB).

usage: python -I scripts/export_checkpoints.py [--runs runs] [--out checkpoints] [--names A,A_s1,...]   (default: the core set below)
"""
import argparse
import os
import shutil

CORE = ["A", "A_s1", "A_s2", "B_flow20_aug", "B_flow20_aug_s1", "B_flow20_aug_s2", "C_control_tskh432", "C_tskh432",
        "A_atd", "A_atd_s1", "A_atd_s2", "B_atd_frozen", "B_atd_frozen_s1", "B_atd_frozen_s2", "AMT-S_atd", "AMT-L_atd"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--names", default=",".join(CORE))
    a = p.parse_args()
    total = 0
    for n in a.names.split(","):
        src, dst = os.path.join(a.runs, n), os.path.join(a.out, n)
        if not os.path.exists(os.path.join(src, "best.pth")):
            print("missing", n)
            continue
        os.makedirs(dst, exist_ok=True)
        for f in ("best.pth", "raft_best.pth", "config.json"):
            if os.path.exists(os.path.join(src, f)):
                size = os.path.getsize(os.path.join(src, f))
                assert size < 90 * 2**20, f"{n}/{f} is {size / 2**20:.0f} MB (GitHub limit 100 MB)"
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                total += size
    print(f"copied {total / 2**20:.0f} MB (before git's de-duplication of identical files) to {a.out}")


if __name__ == "__main__":
    main()
