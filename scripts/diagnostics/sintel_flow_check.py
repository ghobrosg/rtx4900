"""Flow accuracy and uncertainty check on Sintel (RESEARCH_LOG.md section 18). No training.

usage: python -I scripts/diagnostics/sintel_flow_check.py SINTEL_ROOT [--runs runs] [--pairs 200] [--down 1.0] [--json out.json]
  SINTEL_ROOT contains training/clean, training/final, training/flow (extracted from MPI-Sintel-complete.zip).

For `--pairs` evenly spaced training pairs per pass (clean and final) and each SEA-RAFT variant it reports the endpoint error
(EPE, mean over all pixels incl. occluded ones, then over pairs) and the share of pixels above 1 px and 3 px, plus, for the
uncertainty map used in this project (estimate_flow_unc), the per-pixel Spearman correlation with the true EPE and a sparsification
curve: the EPE of the remaining pixels after removing the 10/20/50% most uncertain ones.
--down 0.4375 resizes frames (area) and ground truth (flow rescaled) to a Vimeo-like width of 448 px.
Sintel is in the training data of the checkpoints, so absolute numbers are optimistic; compare variants only.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from models.frame_interp.searaft import estimate_flow_unc, load_searaft  # noqa: E402

SINTEL_M = "config/eval/sintel-M.json"
SPRING_M = "config/eval/spring-M.json"
HF_TSKH = "MemorySlices/Tartan-C-T-TSKH432x960-M"
HF_SPRING = "MemorySlices/Tartan-C-T-TSKH-spring540x960-M"


def read_flo(path):
    with open(path, "rb") as f:
        assert np.fromfile(f, np.float32, 1)[0] == 202021.25, "bad .flo magic"
        w, h = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, w * h * 2).reshape(h, w, 2)


def pairs(root, n):
    items = []
    for seq in sorted(os.listdir(os.path.join(root, "training", "flow"))):
        fl = sorted(os.listdir(os.path.join(root, "training", "flow", seq)))
        items += [(seq, f[:-4]) for f in fl]  # frame_0001 -> flow from frame_0001 to frame_0002
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx], len(items)


def load_pair(root, passname, seq, name, down):
    num = int(name.split("_")[1])
    img = lambda k: cv2.cvtColor(cv2.imread(os.path.join(root, "training", passname, seq, f"frame_{k:04d}.png")), cv2.COLOR_BGR2RGB)
    i0, i1 = (torch.from_numpy(img(k)).permute(2, 0, 1).float() / 255 for k in (num, num + 1))
    gt = torch.from_numpy(read_flo(os.path.join(root, "training", "flow", seq, name + ".flo"))).permute(2, 0, 1)
    if down != 1.0:
        h, w = int(round(i0.shape[1] * down)), int(round(i0.shape[2] * down))
        i0, i1 = (F.interpolate(t[None], (h, w), mode="area")[0] for t in (i0, i1))
        gt = F.interpolate(gt[None], (h, w), mode="area")[0] * down
    return i0, i1, gt


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sintel_root")
    p.add_argument("--runs", default="runs")
    p.add_argument("--pairs", type=int, default=200)
    p.add_argument("--down", type=float, default=1.0)
    p.add_argument("--json", default=None)
    a = p.parse_args()
    dev = torch.device("cuda")
    variants = {
        "TSKH432-M original, s0": dict(cfg=SINTEL_M, hf=HF_TSKH, scale=0),
        "Model C SEA-RAFT (tuned), s0": dict(cfg=SINTEL_M, hf=HF_TSKH, scale=0, ckpt=os.path.join(a.runs, "C_tskh432", "raft_best.pth")),
        "spring540-M, s1 (our pipeline)": dict(cfg=SPRING_M, hf=HF_SPRING, scale=1),
        "spring540-M, s0": dict(cfg=SPRING_M, hf=HF_SPRING, scale=0),
    }
    items, total = pairs(a.sintel_root, a.pairs)
    print(f"{len(items)} evenly spaced pairs of {total} per pass; down factor {a.down}\n")
    rng = np.random.RandomState(0)
    fracs = [0.1, 0.2, 0.5]
    out = {}
    for name, kw in variants.items():
        raft = load_searaft(dev, cfg=kw["cfg"], hf_id=kw["hf"], ckpt=kw.get("ckpt"), scale=kw["scale"])
        res = {}
        for passname in ("clean", "final"):
            epe, o1, o3, rho, spar = [], [], [], [], {q: [] for q in fracs}
            for seq, nm in items:
                i0, i1, gt = load_pair(a.sintel_root, passname, seq, nm, a.down)
                with torch.no_grad():
                    f, u = estimate_flow_unc(raft, i0[None].to(dev), i1[None].to(dev))
                e = (f[0].cpu() - gt).norm(dim=0).flatten().numpy()
                u = u[0, 0].cpu().flatten().numpy()
                epe.append(e.mean()); o1.append((e > 1).mean() * 100); o3.append((e > 3).mean() * 100)
                sel = rng.choice(len(e), 50000, replace=False)
                rho.append(np.corrcoef(rankdata(u[sel]), rankdata(e[sel]))[0, 1])
                order = np.argsort(-u, kind="stable")            # most uncertain first
                for q in fracs:
                    spar[q].append(e[order[int(q * len(e)):]].mean())
            res[passname] = dict(epe=float(np.mean(epe)), gt1=float(np.mean(o1)), gt3=float(np.mean(o3)), rho=float(np.mean(rho)),
                                 spars={str(q): float(np.mean(v)) for q, v in spar.items()})
        res["mean_epe"] = (res["clean"]["epe"] + res["final"]["epe"]) / 2
        out[name] = res
        del raft
        torch.cuda.empty_cache()
        print(f"{name:34s} EPE clean {res['clean']['epe']:.3f} final {res['final']['epe']:.3f} mean {res['mean_epe']:.3f} | "
              f">1px {res['clean']['gt1']:.2f}/{res['final']['gt1']:.2f}% >3px {res['clean']['gt3']:.2f}/{res['final']['gt3']:.2f}% | "
              f"Spearman(unc, EPE) {res['clean']['rho']:.3f}/{res['final']['rho']:.3f}", flush=True)
    print("\nsparsification: mean EPE of the pixels left after removing the most uncertain 0/10/20/50% (clean | final)")
    for name, r in out.items():
        row = lambda ps: " ".join(f"{r[ps]['epe'] if q == 0 else r[ps]['spars'][str(q)]:.3f}" for q in [0] + fracs)
        print(f"{name:34s} {row('clean')} | {row('final')}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
