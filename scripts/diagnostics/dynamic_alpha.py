"""Flow-gated per-sample weight interpolation for AMT (RESEARCH_LOG.md section 37). No training.

compute: for every triplet of a split, run AMT-S with weights theta(a) = (1-a) theta_zero-shot + a theta_finetuned for a in {0, .25, .5, .75, 1} and store PSNR /
         LPIPS / Chamfer per triplet and per a, plus two statistics from vanilla SEA-RAFT TSKH432-M (scale 0) flow on the endpoint frames: mean flow magnitude
         (px) and mean SEA-RAFT uncertainty. Splits: val (500 held-out training triplets) and test (2,000 test triplets).
analyze: offline policy evaluation on the stored per-triplet table (see the pre-registration): constant-a curve, oracle a, tercile policies fitted on val.

usage: python -I scripts/diagnostics/dynamic_alpha.py compute ATD12K_DATA --amt_dir ../external/AMT --ft runs/AMT-S_atd/best.pth --split val|test --stage stats|metrics --out OUT_DIR
       (run --stage stats first for each split; the two stages are separate processes because AMT and SEA-RAFT both define a top-level package named utils)
       python -I scripts/diagnostics/dynamic_alpha.py analyze OUT_DIR
"""
import argparse
import csv
import itertools
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
STATS = ("mag", "unc")


def compute(a):
    """Two stages, run as separate processes: AMT and SEA-RAFT both ship a top-level package called "utils", so they cannot be imported together."""
    from atd12k_check import chamfer, load_rgb
    from models.frame_interp.atd12k import Atd12k, split_atd
    dev = torch.device("cuda")
    stats_path = os.path.join(a.out, f"stats_{a.split}.csv")
    if a.split == "val":
        _, names = split_atd(a.data, 500)
        ds = Atd12k(a.data, names, False)
        items = [(names[i], ds[i]["i0"], ds[i]["gt"], ds[i]["i1"]) for i in range(len(ds))]
    else:
        base = os.path.join(a.data, "datasets", "test_2k_540p")
        nm = sorted(os.listdir(base))
        idx = np.linspace(0, len(nm) - 1, min(a.n, len(nm))).round().astype(int)
        items = []
        for i in idx:
            f1, f2, f3 = (load_rgb(os.path.join(base, nm[i], f"frame{k}.png")) for k in (1, 2, 3))
            items.append((nm[i], f1, f2, f3))  # (name, frame1, middle frame2, frame3)
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "stats":
        from models.frame_interp.searaft import estimate_flow_unc, load_searaft
        raft = load_searaft(dev, cfg="config/eval/sintel-M.json", hf_id="MemorySlices/Tartan-C-T-TSKH432x960-M", scale=0)
        with torch.no_grad(), open(stats_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["triplet", "mag", "unc"])
            for n, i0, gt, i1 in items:
                fl, u = estimate_flow_unc(raft, i0[None].to(dev), i1[None].to(dev))
                w.writerow([n, fl.norm(dim=1).mean().item(), u.mean().item()])
        return
    stats = [(float(r["mag"]), float(r["unc"])) for r in csv.DictReader(open(stats_path))]
    import lpips
    from external_baselines import load_amt
    from models.frame_interp.metrics import psnr
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ft = torch.load(a.ft, map_location="cpu", weights_only=True)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    res = {al: ([], [], []) for al in ALPHAS}
    for al in ALPHAS:
        model.load_state_dict({k: ((1 - al) * zs[k].float() + al * ft[k].float()).to(zs[k].dtype) if zs[k].is_floating_point() else zs[k] for k in zs})
        model.eval()
        with torch.no_grad():
            for n, i0, gt, i1 in items:
                i0, gt, i1 = i0[None].to(dev), gt[None].to(dev), i1[None].to(dev)
                padder = InputPadder(i0.shape, 16)
                a0, a1 = padder.pad(i0, i1)
                pr = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
                res[al][0].append(psnr(pr, gt, reduce=False).item())
                res[al][1].append(lp(pr * 2 - 1, gt * 2 - 1).item())
                res[al][2].append(chamfer(pr, gt))
        print(f"a={al} done", flush=True)
    with open(os.path.join(a.out, f"{a.split}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet", "mag", "unc"] + [f"{q}_a{al}" for al in ALPHAS for q in ("psnr", "lpips", "cd")])
        for i, item in enumerate(items):
            w.writerow([item[0], *stats[i]] + [res[al][j][i] for al in ALPHAS for j in range(3)])


def load(path):
    r = list(csv.DictReader(open(path)))
    g = lambda k: np.array([float(x[k]) for x in r])
    d = {s: g(s) for s in STATS}
    for q in ("psnr", "lpips", "cd"):
        d[q] = np.stack([g(f"{q}_a{al}") for al in ALPHAS], 1)  # N x len(ALPHAS)
    return d


def point(d, choice):
    """Mean (PSNR, LPIPS, Chamfer) when sample i uses alpha index choice[i]."""
    ix = np.arange(len(choice))
    return d["psnr"][ix, choice].mean(), d["lpips"][ix, choice].mean(), np.nanmean(d["cd"][ix, choice])


def cd_gain_at_equal_psnr(const, pt):
    """Chamfer of the constant-alpha curve at this point's PSNR (linear interpolation over a) minus the point's Chamfer; positive = point is better."""
    ps, cs = const[:, 0], const[:, 2]
    if not (ps.min() <= pt[0] <= ps.max()):
        return float("nan")
    return float(np.interp(pt[0], ps, cs) - pt[2])


def analyze(a):
    from scipy.stats import spearmanr
    val, test = load(os.path.join(a.dir, "val.csv")), load(os.path.join(a.dir, "test.csv"))
    for nm, d in (("val", val), ("test", test)):
        print(f"\n{nm}: constant alpha")
        for k, al in enumerate(ALPHAS):
            print(f"  a={al:4.2f}: PSNR {d['psnr'][:, k].mean():.3f} LPIPS {d['lpips'][:, k].mean():.4f} Chamfer {np.nanmean(d['cd'][:, k]):.3f}")
        orc = d["psnr"].argmax(1)
        print(f"  oracle a per triplet by PSNR: PSNR {point(d, orc)[0]:.3f} (mean chosen a {np.mean([ALPHAS[i] for i in orc]):.2f})")
    const_test = np.array([[test["psnr"][:, k].mean(), test["lpips"][:, k].mean(), np.nanmean(test["cd"][:, k])] for k in range(len(ALPHAS))])
    print("\nspearman(statistic, per-triplet PSNR gain of a=1 over a=0), val / test:")
    for s in STATS:
        print(f"  {s}: " + " / ".join(f"{spearmanr(d[s], d['psnr'][:, -1] - d['psnr'][:, 0])[0]:+.3f}" for d in (val, test)))
    rng = np.random.RandomState(0)
    for s in STATS:
        q = np.quantile(val[s], [1 / 3, 2 / 3])
        bv, bt = np.digitize(val[s], q), np.digitize(test[s], q)  # tercile buckets, thresholds from val
        pols = [t for t in itertools.product(range(len(ALPHAS)), repeat=3) if t[0] <= t[1] <= t[2]]  # more fine-tuning for a higher statistic
        print(f"\n[{s}] tercile policies (alpha per bucket; thresholds fitted on val). gain = Chamfer saved vs the constant-alpha curve at equal test PSNR")
        rows = []
        for pol in pols:
            pv, pt = point(val, np.array(pol)[bv]), point(test, np.array(pol)[bt])
            ptr = point(test, np.array(pol)[rng.permutation(bt)])  # same alpha mix assigned at random: control
            rows.append((cd_gain_at_equal_psnr(const_test, pt), pol, pv, pt, cd_gain_at_equal_psnr(const_test, ptr)))
        rows = [r for r in rows if not np.isnan(r[0])]
        rows.sort(key=lambda r: -r[0])
        print("  top 5 by test gain; 'rand' = same alpha mix assigned at random")
        for g, pol, pv, pt, gr in rows[:5]:
            print(f"   alphas {[ALPHAS[i] for i in pol]}: test PSNR {pt[0]:.3f} LPIPS {pt[1]:.4f} Chamfer {pt[2]:.3f} | gain {g:+.3f} | rand gain {gr:+.3f} | val PSNR {pv[0]:.3f}")
        print(f"   mean gain over all {len(rows)} policies: {np.mean([r[0] for r in rows]):+.3f}; mean rand gain {np.mean([r[4] for r in rows]):+.3f}; "
              f"share with gain > rand: {100 * np.mean([r[0] > r[4] for r in rows]):.0f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compute")
    c.add_argument("data")
    c.add_argument("--amt_dir", required=True)
    c.add_argument("--ft", required=True)
    c.add_argument("--split", choices=["val", "test"], required=True)
    c.add_argument("--n", type=int, default=2000)
    c.add_argument("--stage", choices=["stats", "metrics"], required=True, help="stats: SEA-RAFT flow statistics; metrics: AMT at every alpha (needs the stats file)")
    c.add_argument("--out", required=True)
    an = sub.add_parser("analyze")
    an.add_argument("dir")
    a = p.parse_args()
    compute(a) if a.cmd == "compute" else analyze(a)


if __name__ == "__main__":
    main()
