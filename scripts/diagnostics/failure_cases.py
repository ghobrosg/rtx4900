"""Failure-case figures for A vs B_flow20 on the validation split (RESEARCH_LOG.md section 14, experiment 3).

usage: python scripts/diagnostics/failure_cases.py VIMEO_ROOT CACHE OUT_DIR [--runs runs] [--rows 4]

Writes OUT_DIR/A_better.png (triplets where A beats B_flow20 the most), OUT_DIR/B_better.png (the reverse) and
OUT_DIR/cases.csv. Columns per row: ground truth | A | B_flow20 | error A | error B_flow20 | flow F01.
Error maps are mean |pred - gt| over channels, x5, clipped. Selection uses validation numbers only.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "inference"))
from common import flow_to_rgb, load_generator, to_bgr  # noqa: E402
from models.frame_interp.inputs import build_input  # noqa: E402
from models.frame_interp.vimeo90k import Vimeo, split_ids  # noqa: E402


def psnr(a, b):
    return float(-10 * np.log10(max(float(((a - b) ** 2).mean()), 1e-10)))


def heat(err):
    return cv2.applyColorMap((np.clip(err * 5, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("vimeo_root")
    p.add_argument("cache")
    p.add_argument("out_dir")
    p.add_argument("--runs", default="runs")
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--n_val", type=int, default=2000)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nets = {k: load_generator(os.path.join(a.runs, v), dev) for k, v in (("A", "A/best.pth"), ("B20", "B_flow20/best.pth"))}
    _, va = split_ids(a.vimeo_root, a.n_val)
    ds = Vimeo(a.vimeo_root, a.cache, va, False)
    rows = []
    for i, b in enumerate(DataLoader(ds, 1, num_workers=0)):
        b = {k: v.to(dev) for k, v in b.items()}
        pr = {k: net(build_input(mt, b["i0"], b["i1"], b["f01"], b["f10"], net.flow_scale)).clamp(0, 1)
              for k, (net, mt) in nets.items()}
        gt = b["gt"]
        rows.append(dict(id=va[i], idx=i, motion=float(b["f01"].norm(dim=1).mean()),
                         psnr_A=psnr(pr["A"], gt), psnr_B20=psnr(pr["B20"], gt)))
    for r in rows:
        r["diff"] = r["psnr_B20"] - r["psnr_A"]
    with open(os.path.join(a.out_dir, "cases.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for name, order in (("A_better", sorted(rows, key=lambda r: r["diff"])), ("B_better", sorted(rows, key=lambda r: -r["diff"]))):
        panels = []
        for r in order[: a.rows]:
            b = {k: v.to(dev) for k, v in ds[r["idx"]].items()}
            b = {k: v[None] for k, v in b.items()}
            pr = {k: net(build_input(mt, b["i0"], b["i1"], b["f01"], b["f10"], net.flow_scale)).clamp(0, 1)[0]
                  for k, (net, mt) in nets.items()}
            gt = b["gt"][0]
            err = {k: (pr[k] - gt).abs().mean(0).cpu().numpy() for k in pr}
            flow = cv2.cvtColor(flow_to_rgb(b["f01"][0]), cv2.COLOR_RGB2BGR)
            txt = f"{r['id']}  motion {r['motion']:.1f}px"
            panels.append(np.concatenate([
                label(to_bgr(gt), "ground truth  " + txt),
                label(to_bgr(pr["A"]), f"A  {r['psnr_A']:.2f} dB"),
                label(to_bgr(pr["B20"]), f"B_flow20  {r['psnr_B20']:.2f} dB"),
                label(heat(err["A"]), "error A"), label(heat(err["B20"]), "error B_flow20"),
                label(flow, "flow F01")], 1))
        cv2.imwrite(os.path.join(a.out_dir, f"{name}.png"), np.concatenate(panels, 0))
        print(name, [(r["id"], round(r["diff"], 2), round(r["motion"], 1)) for r in order[: a.rows]])
    d = np.array([r["diff"] for r in rows])
    m = np.array([r["motion"] for r in rows])
    print(f"B_flow20 - A over {len(rows)} val triplets: mean {d.mean():+.3f}, median {np.median(d):+.3f}, "
          f"A better in {(d < 0).mean():.1%}; corr(diff, motion) = {np.corrcoef(d, m)[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
