"""Half-scale motion blend (section 70) for the FROZEN pipeline's AMT (AMT-S crop 512), scored at ToonCrafter's 512x320 crop. Training-free; AMT only.

Why: the frozen pipeline (sections 85-92) runs AMT at scale 1 only (`amt_uncertainty_cache.py`), but section 70 found that blending in AMT at scale 0.5
where AMT's own motion is large gains +0.64 dB at level 2 for the earlier headline model. This script tests whether that still holds for the crop-512
model, which already learned some large motion (section 75).

Per triplet, at the 540p input: pr1 = AMT(scale 1), pr5 = AMT(scale 0.5), motion |flow| = mean over AMT's flow hypotheses of the flow length (scale 1),
m = clip((G_sigma8 * |flow| - t0) / w, 0, 1), blend = (1 - m) * pr1 + m * pr5. Everything is then put through ToonCrafter's resize (short side 320) and
centre crop, exactly as `amt_uncertainty_cache.py`, and scored against the true middle frame at that crop.
Also the uncertainty map U (section 85) for both: U = G_sigma4 * |W0 - W1|, W0 / W1 = forced single-source candidates (scale 1, or blended with the
same m), and the share of the frame the frozen threshold t = 0.0293 would hand to ToonCrafter.

Selection (rule of section 70, fixed before any run): (t0, w) from {4, 8, 12, 16, 24} x {8, 16} maximising mean validation PSNR subject to validation
Chamfer <= Chamfer(scale 1) + 0.3, on the 500 validation triplets of `split_atd` (training split; never test). Applied unchanged to the test sets.
Test sets: test set 2 (`results/final/85_confirmation_test2/names_test2.json`, the pipeline's confirmation set) and the full ATD-12K test (2,000).
Writes OUT/summary.txt, OUT/per_triplet_<set>.npz, and for test set 2 two caches in the format of `amt_uncertainty_cache.py`
(cache_test2_s1.npz, cache_test2_blend.npz) so `toon_composite.py` can be rerun with ToonCrafter outputs on a CUDA machine.
usage: python -I scripts/diagnostics/amt_scale_blend_crop.py D:/datasets/atd12k --amt_dir models/AMT --amt_ckpt checkpoints/AMT-S_crop512/last.pth --out OUT
"""
import argparse
import itertools
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402

GRID = list(itertools.product([4, 8, 12, 16, 24], [8, 16]))
CD_SLACK = 0.3
T_FROZEN = 0.0293
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def soft(binary):  # same dilation + feathering as toon_composite.py
    return np.clip(cv2.GaussianBlur(cv2.dilate(binary.astype(np.uint8), KER).astype(np.float32), (0, 0), 3), 0, 1)


def gauss(x, sigma):
    k = int(6 * sigma) | 1
    return torch.from_numpy(cv2.GaussianBlur(x.cpu().numpy(), (k, k), sigma)).to(x.device)


def boot(d, rng, n=2000):
    idx = rng.randint(0, len(d), (n, len(d)))
    return np.percentile(d[idx].mean(1), [2.5, 97.5])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt_ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n_val", type=int, default=500)
    p.add_argument("--limit", type=int, default=0, help="smoke test: only the first N triplets of every set")
    p.add_argument("--skip_full", action="store_true", help="skip the full 2,000-triplet test set")
    p.add_argument("--names", default=None, help="section 94: names .json of the cached test set (default: test set 2)")
    p.add_argument("--set_name", default="test2", help="section 94: name of that set; caches are written as cache_<set_name>_{s1,blend}.npz")
    a = p.parse_args()
    import lpips
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "summary.txt"), "a", encoding="utf-8")

    def say(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    say(f"=== {time.strftime('%Y-%m-%d %H:%M')} {torch.cuda.get_device_name(0)} torch {torch.__version__}; ckpt {a.amt_ckpt}")
    amt_dir = os.path.abspath(a.amt_dir)
    amt = load_amt(amt_dir, "S", dev)
    amt.load_state_dict(torch.load(a.amt_ckpt, map_location="cpu", weights_only=True))
    amt.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    import networks.blocks.multi_flow as mf
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dd = DISTS().to(dev).eval()
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    to8 = lambda t: torch.from_numpy((t.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)).permute(2, 0, 1).float() / 255.0  # as toon_sketch.py

    def run(i0, i1):
        """AMT at both scales at the 540p input: outputs, forced candidates and the motion magnitude (all full size)."""
        out = {}
        with torch.no_grad():
            p1 = InputPadder(i0.shape, 16)
            a0, a1 = p1.pad(i0, i1)
            p5 = InputPadder(i0.shape, 32)
            b0, b1 = p5.pad(i0, i1)
            for f in (None, 1.0, 0.0):
                mf.FORCE_MASK = f
                o = amt(a0, a1, emb, scale_factor=1.0, eval=f is not None)
                out[("s1", f)] = p1.unpad(o["imgt_pred"]).clamp(0, 1)
                if f is None:
                    mag = o["flow0_pred"][0].norm(dim=2).mean(1)
                    out["mag"] = gauss(p1.unpad(mag[:, None])[0, 0], 8)
                out[("s5", f)] = p5.unpad(amt(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
            mf.FORCE_MASK = None
        return out

    def crop(x):
        return tf(x)

    def metrics(pr, gt):  # pr, gt: 1x3x320x512 in [0, 1]
        with torch.no_grad():
            mse = float(((pr - gt) ** 2).mean())
            return dict(psnr=10 * np.log10(1.0 / max(mse, 1e-10)), lpips=float(lp(pr * 2 - 1, gt * 2 - 1)), dists=float(dd(pr, gt, batch_average=True)), cd=chamfer(pr, gt))

    def umap(w0, w1):
        return cv2.GaussianBlur(np.abs(w0 - w1).mean(2), (0, 0), 4)

    def np_img(x):
        return x[0].permute(1, 2, 0).cpu().numpy()

    # ---------- validation: choose (t0, w) ----------
    _, va_names = split_atd(a.data, a.n_val)
    if a.limit:
        va_names = va_names[: a.limit]
    va = Atd12k(a.data, va_names, False)
    V = {k: [] for k in ["s1", "s5"] + [f"g{t}_{w}" for t, w in GRID]}
    t_start = time.time()
    for k in range(len(va_names)):
        it = va[k]
        i0, gt, i1 = (to8(it[q])[None].to(dev) for q in ("i0", "gt", "i1"))
        o = run(i0, i1)
        g = crop(gt)
        c1, c5 = crop(o[("s1", None)]), crop(o[("s5", None)])
        mag = crop(o["mag"][None, None])
        V["s1"].append(metrics(c1, g))
        V["s5"].append(metrics(c5, g))
        for t, w in GRID:
            m = ((mag - t) / w).clamp(0, 1)
            V[f"g{t}_{w}"].append(metrics((1 - m) * c1 + m * c5, g))
        if k % 50 == 0:
            say(f"  val {k + 1}/{len(va_names)} ({time.time() - t_start:.0f} s)")
    G = lambda D, key, q: np.array([r[q] for r in D[key]])
    cd1 = np.nanmean(G(V, "s1", "cd"))
    say(f"validation ({len(va_names)} triplets, 512x320 crop): scale 1 PSNR {G(V, 's1', 'psnr').mean():.3f} Chamfer {cd1:.3f} | scale 0.5 PSNR {G(V, 's5', 'psnr').mean():.3f}")
    for t, w in GRID:
        kk = f"g{t}_{w}"
        say(f"  t0 {t:2d} w {w:2d}: PSNR {G(V, kk, 'psnr').mean():.3f} LPIPS {G(V, kk, 'lpips').mean():.4f} DISTS {G(V, kk, 'dists').mean():.4f} Chamfer {np.nanmean(G(V, kk, 'cd')):.3f}")
    feas = [(t, w) for t, w in GRID if np.nanmean(G(V, f"g{t}_{w}", "cd")) <= cd1 + CD_SLACK]
    best = max(feas, key=lambda tw: G(V, f"g{tw[0]}_{tw[1]}", "psnr").mean()) if feas else None
    say(f"CHOSEN on validation (rule: max PSNR s.t. Chamfer <= scale 1 + {CD_SLACK}): (t0, w) = {best}")
    if best is None:
        say("no feasible setting: the blend is not adopted; stopping before any test triplet is run")
        return

    # ---------- test sets ----------
    base = os.path.join(a.data, "datasets")
    all_test = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    sets = [(a.set_name, json.load(open(a.names or os.path.join(ROOT, "results", "final", "85_confirmation_test2", "names_test2.json"))))]
    if not a.skip_full:
        sets.append(("full2000", all_test))
    for set_name, names in sets:
        if a.limit:
            names = names[: a.limit]
        levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names])
        T = {"s1": [], "blend": []}
        share = {"s1": [], "blend": []}
        caches = {"s1": {}, "blend": {}}
        t_start = time.time()
        for k, n in enumerate(names):
            i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{j}.png"))[None].to(dev) for j in (1, 2, 3))
            o = run(i0, i1)
            g = crop(gt)
            mag = crop(o["mag"][None, None])
            m = ((mag - best[0]) / best[1]).clamp(0, 1)
            c = {f: (crop(o[("s1", f)]), crop(o[("s5", f)])) for f in (None, 1.0, 0.0)}
            outs = {"s1": {f: c[f][0] for f in c}, "blend": {f: (1 - m) * c[f][0] + m * c[f][1] for f in c}}
            for key in ("s1", "blend"):
                T[key].append(metrics(outs[key][None], g))
                u = umap(np_img(outs[key][1.0]), np_img(outs[key][0.0]))
                share[key].append(float(soft(u > T_FROZEN).mean()))
                if set_name != "full2000":
                    caches[key][f"amt_{n}"] = (np_img(outs[key][None]) * 255 + 0.5).astype(np.uint8)
                    caches[key][f"u_{n}"] = u.astype(np.float16)
                    k0, k1 = (np_img(crop(x)) for x in (i0, i1))
                    caches[key][f"s_{n}"] = cv2.GaussianBlur(np.abs(k0 - k1).max(2), (0, 0), 2).astype(np.float16)
            if k % 100 == 0:
                say(f"  {set_name} {k + 1}/{len(names)} ({time.time() - t_start:.0f} s)")
        say(f"\n--- {set_name}: {len(names)} triplets (levels L0/L1/L2: {[(levels == l).sum() for l in (0, 1, 2)]}); blend (t0, w) = {best}")
        say(f"{'':8s} {'L0 PSNR / LPIPS / DISTS':>26s} | {'L1':>24s} | {'L2':>24s} | ToonCrafter share L0/L1/L2")
        for key in ("s1", "blend"):
            row = " | ".join(f"{G(T, key, 'psnr')[levels == l].mean():6.2f} / {G(T, key, 'lpips')[levels == l].mean():.4f} / {G(T, key, 'dists')[levels == l].mean():.4f}" for l in (0, 1, 2))
            sh = " / ".join(f"{np.array(share[key])[levels == l].mean() * 100:4.1f}%" for l in (0, 1, 2))
            say(f"{key:8s} {row} | {sh}")
        rng = np.random.RandomState(0)
        for q in ("psnr", "dists", "lpips"):
            parts = []
            for nm, mk in (("all", np.ones(len(names), bool)), ("L0", levels == 0), ("L1", levels == 1), ("L2", levels == 2)):
                d = (G(T, "blend", q) - G(T, "s1", q))[mk]
                lo, hi = boot(d, rng)
                parts.append(f"{nm} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
            say(f"  blend - scale 1, {q}: " + " | ".join(parts))
        np.savez(os.path.join(a.out, f"per_triplet_{set_name}.npz"), names=np.array(names), levels=levels, best=np.array(best),
                 **{f"{k}_{q}": G(T, k, q) for k in T for q in ("psnr", "lpips", "dists", "cd")},
                 **{f"share_{k}": np.array(share[k]) for k in share})
        if set_name != "full2000":
            for key in ("s1", "blend"):
                np.savez_compressed(os.path.join(a.out, f"cache_{set_name}_{key}.npz"), **caches[key])
    say("done")


if __name__ == "__main__":
    main()
