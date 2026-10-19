"""Go/no-go tests for the selector idea (RESEARCH_LOG.md section 14). No training.

usage: python scripts/diagnostics/selector_headroom.py oracle  VIMEO_ROOT CACHE [--runs runs] [--json out.json]
       python scripts/diagnostics/selector_headroom.py corrupt VIMEO_ROOT CACHE [--runs runs] [--json out.json]

Both use the validation split (last --n_val train-list triplets), not the test split.

oracle : per-block best-of-two-models PSNR (upper bound, non-causal) for several block sizes and model pairs,
         including same-run best-vs-last controls, plus how well cheap features predict "A is better" per 32x32 block.
corrupt: PSNR of A / B / B_flow20 / warp blend when the flows fed to the generators and the splatting are corrupted.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch.utils.data import DataLoader

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "inference"))
from common import load_generator  # noqa: E402
from models.frame_interp.inputs import build_input  # noqa: E402
from models.frame_interp.splatting import backwarp, midpoint_images  # noqa: E402
from models.frame_interp.vimeo90k import Vimeo, split_ids  # noqa: E402

CKPTS = {"A": "A/best.pth", "A_last": "A/last.pth", "B": "B/best.pth",
         "B_flow20": "B_flow20/best.pth", "B_flow20_last": "B_flow20/last.pth"}
GS = [1, 8, 16, 32, 64, None]  # block sizes; 1 = pixel, None = whole image
PAIRS = [("B_flow20", "A"), ("B_flow20", "B"), ("A", "B"), ("B_flow20", "B_flow20_last"), ("A", "A_last")]


def psnr_from_mse(mse):
    return -10 * torch.log10(mse.clamp(min=1e-10))


def blocks(e, g):
    """e: BxHxW squared error (mean over channels) -> block-mean error, Bx1xhxw."""
    x = e[:, None]
    if g is None:
        return x.mean((2, 3), keepdim=True)
    return x if g == 1 else F.avg_pool2d(x, g)


def auc(score, y):
    """P(score of a positive > score of a negative); y is a bool array (positive = model A better)."""
    r = rankdata(score)
    npos = int(y.sum())
    nneg = len(y) - npos
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def load_models(runs, names, dev):
    out = {}
    for n in names:
        net, mt = load_generator(os.path.join(runs, CKPTS[n]), dev)
        out[n] = (net, mt)
    return out


@torch.no_grad()
def predict(net, mt, b):
    return net(build_input(mt, b["i0"], b["i1"], b["f01"], b["f10"], net.flow_scale)).clamp(0, 1)


def make_loader(a):
    _, va = split_ids(a.vimeo_root, a.n_val)
    return DataLoader(Vimeo(a.vimeo_root, a.cache, va, False), a.bs, num_workers=a.workers)


# ------------------------------------------------------------------ experiment 1
def run_oracle(a, dev):
    pairs = list(PAIRS)
    for spec in a.extra:  # NAME=path.../best.pth: adds NAME and NAME_last (its last.pth, the control) and pairs with A and B_flow20
        name, path = spec.split("=", 1)
        CKPTS[name], CKPTS[name + "_last"] = path, path.replace("best.pth", "last.pth")
        pairs += [(name, "A"), (name, "B_flow20"), (name, name + "_last")]
    models = load_models(a.runs, CKPTS.keys(), dev)
    single = {n: 0.0 for n in models}
    orc = {(p, g): 0.0 for p in pairs for g in GS}
    feats = {"label": [], "motion": [], "inconsistency": [], "texture": []}
    n = 0
    for b in make_loader(a):
        b = {k: v.to(dev) for k, v in b.items()}
        err = {k: ((predict(*models[k], b) - b["gt"]) ** 2).mean(1) for k in models}  # B,H,W
        for k in models:
            single[k] += psnr_from_mse(err[k].mean((1, 2))).sum().item()
        for (x, y) in pairs:
            for g in GS:
                m = torch.minimum(blocks(err[x], g), blocks(err[y], g)).mean((1, 2, 3))
                orc[((x, y), g)] += psnr_from_mse(m).sum().item()
        # cheap features per 32x32 block, for "is A better than B_flow20 here?"
        eA, eB = blocks(err["A"], 32), blocks(err["B_flow20"], 32)
        f01, f10 = b["f01"], b["f10"]
        incons = (f01 + backwarp(f10, f01)).norm(dim=1, keepdim=True)
        gray = b["i0"].mean(1, keepdim=True)
        tex = (gray[..., :, 1:] - gray[..., :, :-1]).abs()[..., :-1, :] + (gray[..., 1:, :] - gray[..., :-1, :]).abs()[..., :, :-1]
        tex = F.pad(tex, (0, 1, 0, 1), mode="replicate")
        feats["label"].append((eA < eB).flatten().cpu().numpy())
        feats["motion"].append(F.avg_pool2d(f01.norm(dim=1, keepdim=True), 32).flatten().cpu().numpy())
        feats["inconsistency"].append(F.avg_pool2d(incons, 32).flatten().cpu().numpy())
        feats["texture"].append(F.avg_pool2d(tex, 32).flatten().cpu().numpy())
        n += len(b["gt"])

    print(f"\nvalidation triplets: {n}\n")
    print("single-model mean PSNR (dB):", {k: round(v / n, 3) for k, v in single.items()})
    res = {"n": n, "single": {k: v / n for k, v in single.items()}, "oracle": {}, "auc": {}}
    for (x, y) in pairs:
        base = max(single[x], single[y]) / n
        print(f"\noracle {x} / {y}   (better single model = {base:.3f} dB)")
        print("  block      oracle PSNR   headroom over better single")
        for g in GS:
            o = orc[((x, y), g)] / n
            label = "image" if g is None else ("pixel" if g == 1 else f"{g}x{g}")
            print(f"  {label:7s}  {o:10.3f}   {o - base:+.3f} dB")
            res["oracle"][f"{x}|{y}|{label}"] = {"psnr": o, "headroom": o - base}
    y = np.concatenate(feats["label"])
    print(f"\n32x32 blocks: {len(y)}; A better than B_flow20 in {y.mean():.1%} of blocks")
    print("AUC of each feature for 'A is better' (0.5 = no information; > 0.5 means larger value -> A better):")
    for k in ("motion", "inconsistency", "texture"):
        v = auc(np.concatenate(feats[k]), y)
        res["auc"][k] = v
        print(f"  {k:14s} {v:.3f}")
    return res


# ------------------------------------------------------------------ experiment 2
def smooth_noise(B, H, W, sigma, gen, dev):
    lo = torch.randn(B, 2, H // 16, W // 16, generator=gen, device=dev)
    f = F.interpolate(lo, size=(H, W), mode="bilinear", align_corners=False)
    return f / f.flatten(1).std(1).view(B, 1, 1, 1) * sigma


def patch_corrupt(f01, f10, m, gen_cpu, k=4, size=64):
    B, _, H, W = f01.shape
    mask = torch.zeros(B, 1, H, W, device=f01.device)
    f01, f10 = f01.clone(), f10.clone()
    for i in range(B):
        for _ in range(k):
            y = int(torch.randint(0, H - size + 1, (1,), generator=gen_cpu))
            x = int(torch.randint(0, W - size + 1, (1,), generator=gen_cpu))
            for f in (f01, f10):
                th = float(torch.rand(1, generator=gen_cpu)) * 2 * math.pi
                f[i, :, y:y + size, x:x + size] = torch.tensor([m * math.cos(th), m * math.sin(th)], device=f.device).view(2, 1, 1)
            mask[i, :, y:y + size, x:x + size] = 1
    return f01, f10, mask


CONDS = ([("clean", None, None)]
         + [("smooth noise", "noise", s) for s in (0.5, 1, 2, 4, 8)]
         + [("scale", "scale", s) for s in (0.5, 0.75, 1.25, 1.5, 2.0)]
         + [("patches", "patch", m) for m in (4, 8, 16, 32)]
         + [("other-triplet flow", "shuffle", None), ("zero flow", "zero", None)])


def corrupt(kind, par, b, gen, gen_cpu, dev):
    f01, f10, mask = b["f01"], b["f10"], None
    B, _, H, W = f01.shape
    if kind == "noise":
        f01, f10 = f01 + smooth_noise(B, H, W, par, gen, dev), f10 + smooth_noise(B, H, W, par, gen, dev)
    elif kind == "scale":
        f01, f10 = f01 * par, f10 * par
    elif kind == "patch":
        f01, f10, mask = patch_corrupt(f01, f10, par, gen_cpu)
    elif kind == "shuffle":
        f01, f10 = f01.roll(1, 0), f10.roll(1, 0)
    elif kind == "zero":
        f01, f10 = torch.zeros_like(f01), torch.zeros_like(f10)
    return f01, f10, mask


def run_corrupt(a, dev):
    for spec in a.extra:  # NAME=path relative to --runs; evaluated exactly like the other models
        name, path = spec.split("=", 1)
        CKPTS[name] = path
    extra = [spec.split("=", 1)[0] for spec in a.extra]
    models = load_models(a.runs, ["A", "B", "B_flow20"] + extra, dev)
    methods = ["A", "B", "B_flow20"] + extra + ["Warp blend"]
    acc = {(ci, m): 0.0 for ci in range(len(CONDS)) for m in methods}
    win = {ci: 0 for ci in range(len(CONDS))}
    win_x = {(ci, x): 0 for ci in range(len(CONDS)) for x in extra}
    inside = {(ci, m): 0.0 for ci, c in enumerate(CONDS) if c[1] == "patch" for m in methods}
    outside = dict(inside)
    n = 0
    for bi, b in enumerate(make_loader(a)):
        b = {k: v.to(dev) for k, v in b.items()}
        pA = predict(*models["A"], b)
        for ci, (_, kind, par) in enumerate(CONDS):
            gen = torch.Generator(device=dev).manual_seed(100000 + 1000 * ci + bi)
            gen_cpu = torch.Generator().manual_seed(100000 + 1000 * ci + bi)
            f01, f10, mask = corrupt(kind, par, b, gen, gen_cpu, dev)
            bc = dict(b, f01=f01, f10=f10)
            w0, w1 = midpoint_images(b["i0"], b["i1"], f01, f10)
            preds = {"A": pA, "B": predict(*models["B"], bc), "B_flow20": predict(*models["B_flow20"], bc)}
            for x in extra:
                preds[x] = predict(*models[x], bc)
            preds["Warp blend"] = (0.5 * (w0 + w1)).clamp(0, 1)
            errs = {m: ((p - b["gt"]) ** 2).mean(1) for m, p in preds.items()}
            ps = {m: psnr_from_mse(e.mean((1, 2))) for m, e in errs.items()}
            for m in methods:
                acc[(ci, m)] += ps[m].sum().item()
            win[ci] += (ps["B_flow20"] > ps["A"]).sum().item()
            for x in extra:
                win_x[(ci, x)] += (ps[x] > ps["A"]).sum().item()
            if mask is not None:
                mk = mask[:, 0]
                for m in methods:
                    e = errs[m]
                    inside[(ci, m)] += psnr_from_mse((e * mk).sum((1, 2)) / mk.sum((1, 2)).clamp(min=1)).sum().item()
                    outside[(ci, m)] += psnr_from_mse((e * (1 - mk)).sum((1, 2)) / (1 - mk).sum((1, 2)).clamp(min=1)).sum().item()
        n += len(b["gt"])

    print(f"\nvalidation triplets: {n}.  Mean per-triplet PSNR (dB).  'B20>A' = share of triplets where B_flow20 beats A.\n")
    print(f"{'condition':20s} {'level':>6s} | {'A':>7s} {'B':>7s} {'B_flow20':>9s} {'warp':>7s} | {'B20-A':>7s} {'B20>A':>6s}")
    res = {}
    for ci, (name, kind, par) in enumerate(CONDS):
        v = {m: acc[(ci, m)] / n for m in methods}
        lvl = "" if par is None else f"{par:g}"
        print(f"{name:20s} {lvl:>6s} | {v['A']:7.3f} {v['B']:7.3f} {v['B_flow20']:9.3f} {v['Warp blend']:7.3f} | "
              f"{v['B_flow20'] - v['A']:+7.3f} {win[ci] / n:6.1%}")
        res[f"{name} {lvl}".strip()] = {**v, "B20_win": win[ci] / n}
    print("\nlocal patches: PSNR inside / outside the corrupted 64x64 patches (dB)")
    print(f"{'m (px)':>7s} | {'A in':>7s} {'B in':>7s} {'B20 in':>7s} {'warp in':>8s} || {'A out':>7s} {'B out':>7s} {'B20 out':>8s}")
    for ci, (name, kind, par) in enumerate(CONDS):
        if kind != "patch":
            continue
        i = {m: inside[(ci, m)] / n for m in methods}
        o = {m: outside[(ci, m)] / n for m in methods}
        print(f"{par:7g} | {i['A']:7.2f} {i['B']:7.2f} {i['B_flow20']:7.2f} {i['Warp blend']:8.2f} || "
              f"{o['A']:7.2f} {o['B']:7.2f} {o['B_flow20']:8.2f}")
        res[f"patches {par:g} inside"] = i
        res[f"patches {par:g} outside"] = o
    for x in extra:  # extra models (--extra NAME=path): same conditions, difference to A and win rate vs A
        print(f"\n{x}: mean PSNR, difference to A, and share of triplets where it beats A")
        print(f"{'condition':20s} {'level':>6s} | {x[:12]:>12s} {'-A':>7s} {'>A':>6s}")
        for ci, (name, kind, par) in enumerate(CONDS):
            v = acc[(ci, x)] / n
            lvl = "" if par is None else f"{par:g}"
            print(f"{name:20s} {lvl:>6s} | {v:12.3f} {v - acc[(ci, 'A')] / n:+7.3f} {win_x[(ci, x)] / n:6.1%}")
        print(f"patches: PSNR inside / outside the corrupted 64x64 patches (dB), {x} (A in/out for reference)")
        for ci, (name, kind, par) in enumerate(CONDS):
            if kind == "patch":
                print(f"  m={par:<3g} in {inside[(ci, x)] / n:6.2f} (A {inside[(ci, 'A')] / n:6.2f})   "
                      f"out {outside[(ci, x)] / n:6.2f} (A {outside[(ci, 'A')] / n:6.2f})")
        res[x] = {f"{name} {'' if par is None else format(par, 'g')}".strip(): {"psnr": acc[(ci, x)] / n, "win_vs_A": win_x[(ci, x)] / n}
                  for ci, (name, kind, par) in enumerate(CONDS)}
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=["oracle", "corrupt"])
    p.add_argument("vimeo_root")
    p.add_argument("cache")
    p.add_argument("--runs", default="runs")
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--json", default=None)
    p.add_argument("--extra", nargs="*", default=[], metavar="NAME=CKPT",
                   help="extra checkpoints, path relative to --runs, e.g. B_flow20_aug=B_flow20_aug/best.pth "
                        "(corrupt: extra columns; oracle: extra pairs with A, B_flow20 and the model's own last.pth)")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_oracle(a, dev) if a.exp == "oracle" else run_corrupt(a, dev)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this file
    main()
