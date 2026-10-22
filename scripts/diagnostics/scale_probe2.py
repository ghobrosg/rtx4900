"""[Section 59 version of scale_probe.py: --size, a wider tau grid, and a line-distance-constrained tau rule]
Training-free probe: does running AMT on a downscaled copy help large motion? (RESEARCH_LOG.md sections 58-59)

AMT's correlation search has a limited range; for very large displacements the match is missed. AMT's forward() takes scale_factor (inputs are resized by that factor, flows and mask are resized back).
Here the published AMT-S and fine-tuned checkpoints are evaluated at scale_factor 1.0 and 0.5 on the 500 validation triplets (held-out training folders; used to choose the policy) and on the 2,000
test triplets. Policy: use scale 0.5 when the motion-size proxy (mean abs gray difference of the two inputs, scripts/difficulty_proxy.py) is at least a threshold tau; tau is chosen on the VALIDATION
triplets only (grid below) and then applied unchanged to the test set. Metrics: PSNR, LPIPS (Alex), Chamfer, EdgeF; per level and on the HARD SLICE (200 test triplets with the lowest PSNR of the independent
model B_atd_frozen). Paired bootstrap CIs against scale 1.0.

usage: python -I scripts/diagnostics/scale_probe.py ATD12K_DATA --amt_dir models/AMT --ckpts published,head=runs/.../last.pth --proxy ../overnight/atd_difficulty.csv --out OUT_DIR
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import boot  # noqa: E402
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402

SCALES = [1.0, 0.5]
TAUS = [0, 2, 4, 6, 8, 10, 12, 15, 20, 30, 1e9]
CD_SLACK = 0.3  # constrained rule: validation Chamfer of the policy may exceed that of scale 1.0 by at most this much


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpts", required=True, help="comma list of NAME=path or 'published'")
    p.add_argument("--proxy", required=True)
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    p.add_argument("--size", default="S")
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, a.size, dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    proxy = {(r[0], r[1]): float(r[2]) for r in csv.reader(open(a.proxy)) if r[0] in ("train", "test")}
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    val = [(n, va_ds[i]["i0"], va_ds[i]["gt"], va_ds[i]["i1"], proxy[("train", n)]) for i, n in enumerate(va_names)]
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))[: a.n_test]
    levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
    sc = np.array([sl[n] for n in tnames])
    hard = sc <= np.sort(sc)[len(tnames) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)

    def run(items, scale, with_edges):
        out = {q: [] for q in ("psnr", "lpips", "cd", "ef")}
        with torch.no_grad():
            for it in items:
                i0, gt, i1 = (t[None].to(dev) for t in it)
                padder = InputPadder(i0.shape, int(round(16 / scale)))  # scale 0.5 needs sizes divisible by 32 (the validation frames have varying widths)
                a0, a1 = padder.pad(i0, i1)
                pr = padder.unpad(model(a0, a1, emb, scale_factor=scale, eval=True)["imgt_pred"]).clamp(0, 1)
                out["psnr"].append(psnr(pr, gt, reduce=False).item())
                out["lpips"].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                if with_edges:
                    out["cd"].append(chamfer(pr, gt))
                    out["ef"].append(edge_f(pr, gt)[0])
        return {k: np.array(v) for k, v in out.items()}

    tproxy = np.array([proxy[("test", n)] for n in tnames])
    for spec in a.ckpts.split(","):
        name, path = (spec.split("=", 1) + [None])[:2] if "=" in spec else (spec, None)
        model.load_state_dict(zs if path is None else torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        V = {s: run([(i0, gt, i1) for _, i0, gt, i1, _ in val], s, True) for s in SCALES}
        vproxy = np.array([v[4] for v in val])
        best = max(TAUS, key=lambda t: np.where(vproxy >= t, V[0.5]["psnr"], V[1.0]["psnr"]).mean())  # rule (a): validation PSNR only
        cd_base = np.nanmean(V[1.0]["cd"])
        feas = [t for t in TAUS if np.nanmean(np.where(vproxy >= t, V[0.5]["cd"], V[1.0]["cd"])) <= cd_base + CD_SLACK]
        best_c = max(feas, key=lambda t: np.where(vproxy >= t, V[0.5]["psnr"], V[1.0]["psnr"]).mean()) if feas else 1e9  # rule (b): PSNR subject to the line-distance constraint
        T = {}
        for s in SCALES:
            items = []
            for n in tnames:
                i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png")) for k in (1, 2, 3))
                items.append((i0, gt, i1))
            T[s] = run(items, s, True)
        pols = {}
        for lab, tau in (("a PSNR-only", best), ("b constrained", best_c)):
            use = tproxy >= tau
            pols[f"policy {lab} tau={tau:g}"] = ({q: np.where(use, T[0.5][q], T[1.0][q]) for q in ("psnr", "lpips", "cd", "ef")}, float(use.mean()))
        print(f"
=== {a.size} {name}: validation-chosen tau (a, PSNR only) = {best:g}, (b, line distance within +{CD_SLACK}) = {best_c:g}; validation PSNR scale 1.0: {V[1.0]['psnr'].mean():.3f}, scale 0.5: {V[0.5]['psnr'].mean():.3f}")
        print(f"{'setting':34s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard-slice PSNR | share at 0.5")
        rows = {"scale 1.0": T[1.0], "scale 0.5": T[0.5]}
        rows.update({k: v[0] for k, v in pols.items()})
        share = {k: 100 * v[1] for k, v in pols.items()}
        for k, r in rows.items():
            print(f"{k:34s} {r['psnr'].mean():7.3f} {r['lpips'].mean():7.4f} {np.nanmean(r['cd']):8.3f} {r['ef'].mean():6.3f} | " + " / ".join(f"{r['psnr'][levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {r['psnr'][hard].mean():.2f} | {share.get(k, 100 if k == 'scale 0.5' else 0):.0f}%")
        rng = np.random.RandomState(0)
        for k in [k for k in rows if k != "scale 1.0"]:
            r = rows[k]
            out = []
            for nm, mask in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L2", levels == 2), ("hard", hard)):
                d = (r["psnr"] - T[1.0]["psnr"])[mask]
                lo, hi = boot(d, rng)
                out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
            dl, dc = (r["lpips"] - T[1.0]["lpips"]), (r["cd"] - T[1.0]["cd"])
            print(f"  {k:32s} PSNR vs scale 1.0: " + " | ".join(out) + f" | LPIPS {dl.mean():+.4f} Chamfer {np.nanmean(dc):+.2f}")
        np.savez(os.path.join(a.out, f"scale_probe2_{a.size}_{name}.npz"), tnames=np.array(tnames), levels=levels, hard=hard, proxy=tproxy, tau=best, tau_c=best_c, **{f"s{s}_{q}": T[s][q] for s in SCALES for q in T[s]})


if __name__ == "__main__":
    main()
