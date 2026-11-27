"""Uncertainty-guided compositing of AMT and ToonCrafter + sketch (RESEARCH_LOG.md section 85). Runs in the project venv; uses cached AMT outputs and maps.

composite = m * ToonCrafter + (1 - m) * AMT at the 512x320 crop. Masks:
  oracle (C0, upper bound, uses the ground truth): per-pixel lower error (squared error averaged over RGB, smoothed with sigma 4) -> ToonCrafter;
  U (C1 / C2 / C3, no ground truth): AMT's own uncertainty U > t (cache from `amt_uncertainty_cache.py`).
Both are dilated by 7 px and feathered (Gaussian sigma 3). t is chosen on the validation triplets by maximising the composite's mean PSNR over the U
quantiles 50, 55, ..., 100% of all validation pixels (100% = AMT alone), then applied unchanged to the test triplets (`--t` fixes it instead, e.g. to
reuse C1's threshold for the partial-sketch arm). Reports per level with paired bootstrap CIs (2,000 resamples) against AMT and against the standalone
ToonCrafter arm, the falling Alice, and the masked share of the frame. `--save_masks` writes the test masks (for the a2s_part arm of `toon_sketch.py`).
usage: python -I scripts/diagnostics/toon_composite.py ATD12K_DATA --arm a2s_clean --test_dir ../diag_e87/out --names ../diag_e87/names.json
       --val_dir ../diag_e87/out_val --val_names ../diag_e87/names_val.json --cache_test ../diag_e88/amt_test.npz --cache_val ../diag_e88/amt_val.npz
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch

ALICE = "Disney_v4_20_044383_s2"
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def soft(binary):
    return np.clip(cv2.GaussianBlur(cv2.dilate(binary.astype(np.uint8), KER).astype(np.float32), (0, 0), 3), 0, 1)


def colour_match(tc, am, m, sigma=16):
    """Section 85c: ToonCrafter + low-pass(AMT - ToonCrafter), the low-pass a normalised convolution over the confident pixels (weight 1 - m)."""
    w = (1 - m).astype(np.float32)
    num = cv2.GaussianBlur((am - tc) * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)[..., None]
    return np.clip(tc + num / np.maximum(den, 1e-3), 0, 1)


def comp(tc, am, m, colour):
    tc_ = colour_match(tc, am, m) if colour else tc
    m = m[..., None]
    return m * tc_ + (1 - m) * am


def pick(cands, am, m):
    """Section 85d: the candidate with the lowest mean |candidate - AMT| over the confident pixels (weight 1 - m); no ground truth."""
    w = (1 - m)[..., None]
    return min(cands, key=lambda c: float((np.abs(c - am) * w).sum() / max(w.sum() * 3, 1e-6)))


def sdrift(tc, am, m, s0, e):
    """Section 87: mean |ToonCrafter - AMT| over STATIC pixels (key-frame difference s0 < e) outside the mask; -inf (never gated) if < 1% static."""
    st = (s0 < e).astype(np.float32)
    if st.mean() < 0.01:
        return -np.inf
    w = (st * (1 - m))[..., None]
    return float((np.abs(tc - am) * w).sum() / max(w.sum() * 3, 1e-6))


def drift(tc, am, m):
    """Section 85e: mean |ToonCrafter - AMT| over the confident pixels (weight 1 - m)."""
    w = (1 - m)[..., None]
    return float((np.abs(tc - am) * w).sum() / max(w.sum() * 3, 1e-6))


def spread(tcs):
    """Section 85g: per-pixel standard deviation across ToonCrafter samples (mean over RGB, Gaussian sigma 4) and the per-pixel median image."""
    st = np.stack(tcs)
    return cv2.GaussianBlur(st.std(0).mean(2), (0, 0), 4), np.median(st, 0)


def rd(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def psnr(o, g):
    return float(10 * np.log10(1.0 / max(((o - g) ** 2).mean(), 1e-10)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--arm", required=True)
    p.add_argument("--test_dir", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--val_dir", default="")
    p.add_argument("--val_names", default="")
    p.add_argument("--val_arm", default="", help="arm used on validation for tuning (default: --arm)")
    p.add_argument("--cache_test", required=True)
    p.add_argument("--cache_val", default="")
    p.add_argument("--t", type=float, default=None)
    p.add_argument("--save_masks", default="")
    p.add_argument("--d", type=float, default=None, help="fixed drift-gate threshold (frozen pipeline) instead of tuning it on validation")
    p.add_argument("--samples", default="", help="section 85d: comma list of extra sample suffixes (e.g. _s7,_s2024); per triplet the sample closest to AMT on the confident pixels is used")
    p.add_argument("--drift_gate", action="store_true", help="section 85e: per triplet, AMT alone when ToonCrafter's drift D (mean |ToonCrafter - AMT| on confident pixels) exceeds d, d chosen on validation")
    p.add_argument("--two_sided", action="store_true", help="section 85g: needs --samples; ToonCrafter image = per-pixel median of the samples, weight *= 1 - soft(S > s), S = sample spread, s chosen on validation")
    p.add_argument("--s", type=float, default=None, help="fixed spread threshold for --two_sided (frozen pipeline; inf = no ToonCrafter-side mask) instead of tuning it on validation")
    p.add_argument("--static_gate", action="store_true", help="section 87: replaces the drift gate; drift measured on static pixels (key-frame difference < --static_e) outside the mask; needs s_<name> in the caches")
    p.add_argument("--static_e", type=float, default=0.03)
    p.add_argument("--ds", type=float, default=None, help="fixed static-gate threshold instead of tuning it on validation")
    p.add_argument("--levels", default="", help="json {name: level} instead of the ATD-12K annotations (section 86d)")
    p.add_argument("--tag", default="", help="suffix of the saved .npz (section 86: '_rife' when the caches hold another base model)")
    p.add_argument("--colour", action="store_true", help="section 85c: colour-match ToonCrafter to AMT's confident surroundings before compositing")
    a = p.parse_args()
    import lpips
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dd = DISTS().to(dev).eval()
    T = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)

    sfx = [""] + [x for x in a.samples.split(",") if x]
    t = a.t
    if t is None or (a.drift_gate and a.d is None) or (a.two_sided and a.s is None) or (a.static_gate and a.ds is None):  # validation only when a threshold is tuned
        cv_ = np.load(a.cache_val)
        vn = json.load(open(a.val_names))
        va = a.val_arm or a.arm
        V = [(cv_[f"amt_{n}"].astype(np.float32) / 255.0, cv_[f"u_{n}"].astype(np.float32), [rd(os.path.join(a.val_dir, n, f"{va}{sf}.png")) for sf in sfx], rd(os.path.join(a.val_dir, n, "gt.png"))) for n in vn]
    if t is None:
        allu = np.concatenate([v[1].ravel() for v in V])
        qs = list(range(50, 101, 5))
        grid = [float(np.percentile(allu, q)) for q in qs[:-1]] + [np.inf]
        res = []
        for q, tt in zip(qs, grid):
            ps = []
            for am, u, tcs, g in V:
                m_ = soft(u > tt)
                ps.append(psnr(comp(pick(tcs, am, m_), am, m_, a.colour), g))
            res.append(np.mean(ps))
            print(f"  val q{q:3d} t={tt:.4f}: composite PSNR {np.mean(ps):.3f}", flush=True)
        j = int(np.argmax(res))
        t = grid[j]
        print(f"validation ({len(vn)}, arm {va}): AMT {res[-1]:.3f}; best quantile {qs[j]} t={t:.4f} -> {res[j]:.3f}", flush=True)
    dgate = a.d if (a.drift_gate and a.d is not None) else np.inf  # 27 Nov: --d alone no longer gates (section 93b)
    if a.drift_gate and a.d is None:
        VD = []
        for am, u, tcs, g in V:
            m_ = soft(u > t)
            tc_ = pick(tcs, am, m_)
            VD.append((drift(tc_, am, m_), psnr(comp(tc_, am, m_, a.colour), g), psnr(am, g)))
        vd = np.array([x[0] for x in VD])
        qs = list(range(50, 101, 5))
        grid = [float(np.percentile(vd, q)) for q in qs[:-1]] + [np.inf]
        res = [np.mean([pc if d_ <= dd_ else pa for d_, pc, pa in VD]) for dd_ in grid]
        for q, dd_, r_ in zip(qs, grid, res):
            print(f"  val drift q{q:3d} d={dd_:.4f}: gated composite PSNR {r_:.3f}", flush=True)
        j = int(np.argmax(res))
        dgate = grid[j]
        print(f"validation drift gate: best quantile {qs[j]} d={dgate:.4f} -> {res[j]:.3f}", flush=True)
    sgate = a.s if a.s is not None else np.inf
    if a.two_sided and a.s is None:
        VS = []
        for am, u, tcs, g in V:
            m_ = soft(u > t)
            S_, med = spread(tcs)
            gated = drift(med, am, m_) > dgate
            VS.append((am, m_ * (0.0 if gated else 1.0), S_, med, g))
        alls = np.concatenate([v[2].ravel() for v in VS])
        qs = list(range(50, 101, 5))
        grid = [float(np.percentile(alls, q)) for q in qs[:-1]] + [np.inf]
        res = [np.mean([psnr(comp(med, am, m_ * (1 - soft(S_ > ss)), a.colour), g) for am, m_, S_, med, g in VS]) for ss in grid]
        for q, ss, r_ in zip(qs, grid, res):
            print(f"  val spread q{q:3d} s={ss:.4f}: two-sided composite PSNR {r_:.3f}", flush=True)
        j = int(np.argmax(res))
        sgate = grid[j]
        print(f"validation two-sided: best quantile {qs[j]} s={sgate:.4f} -> {res[j]:.3f}", flush=True)
    sdg = a.ds if a.ds is not None else np.inf
    if a.static_gate and a.ds is None:  # section 87: tune the static-gate threshold on validation
        VD = []
        for (am, u, tcs, g), n in zip(V, vn):
            m_ = soft(u > t)
            tc_ = spread(tcs)[1] if a.two_sided else pick(tcs, am, m_)
            VD.append((sdrift(tc_, am, m_, cv_[f"s_{n}"].astype(np.float32), a.static_e), psnr(comp(tc_, am, m_, a.colour), g), psnr(am, g)))
        vd = np.array([x[0] for x in VD])
        qs = list(range(50, 101, 5))
        grid = [float(np.percentile(vd[np.isfinite(vd)], q)) for q in qs[:-1]] + [np.inf]
        res = [np.mean([pc if d_ <= dd_ else pa for d_, pc, pa in VD]) for dd_ in grid]
        for q, dd_, r_ in zip(qs, grid, res):
            print(f"  val static gate q{q:3d} ds={dd_:.4f}: gated composite PSNR {r_:.3f}", flush=True)
        j = int(np.argmax(res))
        sdg = grid[j]
        print(f"validation static gate: best quantile {qs[j]} ds={sdg:.4f} -> {res[j]:.3f}; triplets with < 1% static pixels: {int(np.isinf(vd).sum())}", flush=True)

    ct = np.load(a.cache_test)
    names = json.load(open(a.names))
    base = os.path.join(a.data, "datasets")
    if a.levels:  # section 86d: levels from a json (Sakuga tertiles)
        lj = json.load(open(a.levels))
        lv = np.array([lj[n] for n in names])
    else:
        lv = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in names])
    R = {k: {q: [] for q in ("psnr", "lpips", "dists")} for k in ("amt", "toon", "C0_oracle", "U_comp")}
    share, masks = [], {}
    with torch.no_grad():
        for n in names:
            am = ct[f"amt_{n}"].astype(np.float32) / 255.0
            u = ct[f"u_{n}"].astype(np.float32)
            tcs = [rd(os.path.join(a.test_dir, n, f"{a.arm}{sf}.png")) for sf in sfx]
            g = rd(os.path.join(a.test_dir, n, "gt.png"))
            mu = soft(u > t)
            if a.two_sided:
                S_, tc = spread(tcs)
            else:
                tc = pick(tcs, am, mu)  # with no extra samples: the seed-123 output
            if (sdrift(tc, am, mu, ct[f"s_{n}"].astype(np.float32), a.static_e) > sdg) if a.static_gate else (drift(tc, am, mu) > dgate):
                mu = np.zeros_like(mu)  # section 85e: ToonCrafter not trusted for this triplet
            if a.two_sided:
                mu = mu * (1 - soft(S_ > sgate))
            eo = cv2.GaussianBlur(((tc - g) ** 2).mean(2), (0, 0), 4) < cv2.GaussianBlur(((am - g) ** 2).mean(2), (0, 0), 4)
            mo = soft(eo)
            masks[n] = mu
            share.append(float(mu.mean()))
            for k, o in (("amt", am), ("toon", tc), ("C0_oracle", comp(tc, am, mo, a.colour)), ("U_comp", comp(tc, am, mu, a.colour))):
                o = np.ascontiguousarray(o.astype(np.float32))
                R[k]["psnr"].append(psnr(o, g))
                ot, gt_ = T(o), T(g)
                R[k]["lpips"].append(lp(ot * 2 - 1, gt_ * 2 - 1).item())
                R[k]["dists"].append(dd(ot, gt_).item())
    G = {k: {q: np.array(v) for q, v in R[k].items()} for k in R}
    share = np.array(share)
    rng = np.random.RandomState(0)
    ci = lambda d: np.percentile([d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
    print(f"\ntest, arm {a.arm}, t={t:.4f}; U-mask share of the frame per level: " + ", ".join(f"L{l} {share[lv == l].mean():.1%}" for l in (0, 1, 2)))
    print(f"{'method':10s} " + " | ".join(f"L{l} PSNR / LPIPS / DISTS" for l in (0, 1, 2)) + " | Alice")
    ai = names.index(ALICE) if ALICE in names else None
    for k in G:
        print(f"{k:10s} " + " | ".join(f"{G[k]['psnr'][lv == l].mean():.2f} / {G[k]['lpips'][lv == l].mean():.4f} / {G[k]['dists'][lv == l].mean():.4f}" for l in (0, 1, 2))
              + (f" | {G[k]['psnr'][ai]:.2f} / {G[k]['lpips'][ai]:.4f} / {G[k]['dists'][ai]:.4f}" if ai is not None else ""))
    for ref in ("amt", "toon"):
        print(f"\nminus {ref} (95% CI):")
        for k in ("C0_oracle", "U_comp"):
            parts = []
            for l in (0, 1, 2):
                m = lv == l
                for q, fmt in (("psnr", "+.2f"), ("dists", "+.4f")):
                    d = (G[k][q] - G[ref][q])[m]
                    lo, hi = ci(d)
                    parts.append(f"L{l} {q} {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            print(f"  {k:10s} " + " | ".join(parts))
    if ai is not None:
        print(f"\nAlice: U-mask share {share[ai]:.1%}")
    np.savez(os.path.join(a.test_dir, f"composite_{a.arm}{'_colour' if a.colour else ''}{'_pick' if a.samples else ''}{'_gate' if a.drift_gate else ''}{'_2sided' if a.two_sided else ''}{'_static' if a.static_gate else ''}{a.tag}.npz"), names=np.array(names), levels=lv, t=t, share=share, **{f"{k}_{q}": G[k][q] for k in G for q in G[k]})
    if a.save_masks:
        np.savez_compressed(a.save_masks, **masks)


if __name__ == "__main__":
    main()
