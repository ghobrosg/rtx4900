"""Copy the checkpoints we cite in the report into checkpoints/ (committed to the repository so they can be run directly; AMT-derived weights are CC BY-NC 4.0).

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


# The fine-tunes behind the final results: AMT fine-tunes are evaluated at their LAST step (last.pth), the flow-in-the-loop model at its best validation step (best.pth).
# AMT-G_head_s0 (123 MB) is over the GitHub limit and is not exported. Run folders may be in --runs or in the folder pulled from the rented machine (--extra_runs).
FINAL = ["AMT-S_lpips_m1_lr4e-5_30k", "AMT-S_head_s1", "AMT-S_head_s2", "AMT-S_gan_a003", "AMT-S_gan_a003_s1", "AMT-S_gan_a003_s2", "AMT-S_flow", "AMT-S_soup", "AMT-S_dists",
         "AMT-L_head_s0", "AMT-L_gan_a003_s0",
         # sections 75-92: larger-crop and flow-in-the-loop fine-tunes; AMT-S_crop512 (last.pth) is the interpolator of the frozen compositing pipeline,
         # RIFE426_lpips (best.pth) the second interpolator of section 86
         "AMT-S_crop512", "AMT-S_crop512_s1", "AMT-S_crop512_s2", "AMT-S_flow_crop512", "AMT-S_flow_crop512_s1", "AMT-S_flow_crop512_s2",
         "AMT-L_crop512", "RIFE426_lpips"]
WITH_BEST = {"AMT-S_flow", "AMT-S_flow_crop512", "AMT-S_flow_crop512_s1", "AMT-S_flow_crop512_s2", "RIFE426_lpips"}  # evaluated at best.pth


def export_final(roots, out):
    total = 0
    for n in FINAL:
        src = next((os.path.join(r, n) for r in roots if os.path.exists(os.path.join(r, n, "last.pth"))), None)
        if src is None:
            print("missing", n)
            continue
        dst = os.path.join(out, n)
        os.makedirs(dst, exist_ok=True)
        for f in ("last.pth", "best.pth", "config.json"):
            if f == "best.pth" and n not in WITH_BEST:
                continue
            if os.path.exists(os.path.join(src, f)):
                size = os.path.getsize(os.path.join(src, f))
                assert size < 90 * 2**20, f"{n}/{f} is {size / 2**20:.0f} MB (GitHub limit 100 MB)"
                shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
                total += size
    print(f"copied {total / 2**20:.0f} MB of final-result checkpoints to {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--names", default=",".join(CORE))
    p.add_argument("--final", action="store_true", help="export the fine-tunes behind the final results (last.pth) instead of the core set")
    p.add_argument("--extra_runs", default="../remote_results/runs")
    a = p.parse_args()
    if a.final:
        export_final([a.runs, a.extra_runs], a.out)
        return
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
