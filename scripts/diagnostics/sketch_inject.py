"""Stage 2 of the sketch-guided experiment (RESEARCH_LOG.md section 78). Inference only.

Middle-to-key flows estimated from a (simulated) inbetween sketch (`sketch_flow_cache.py`) are mixed into AMT-S after its coarsest decoder AND its first
refinement (update4), the injection point of section 76: flow = (1 - lam) * own + lam * sketch flow, on the 1/8 grid in grid pixels; the rest of the forward
pass is unchanged. Per sketch arm, lam in {0, 0.25, 0.5, 0.75, 1.0} is chosen on 500 validation triplets (PSNR); test on 2,000 triplets against lam 0 (the same
model at scale 1, same padding), per level and hard slice, paired CIs. Also writes the falling-Alice triplet for a visual check.
usage: python -I scripts/diagnostics/sketch_inject.py ATD12K_DATA --amt_dir models/AMT --ckpt CKPT --flows DIR --arms clean,rough,wrong --out DIR
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import boot  # noqa: E402
from atd12k_check import chamfer, load_rgb  # noqa: E402
from external_baselines import edge_f, load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.metrics import psnr  # noqa: E402

LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--flows", required=True)
    p.add_argument("--arms", default="clean,rough,wrong")
    p.add_argument("--alice", default="Disney_v4_20_044383_s2")
    p.add_argument("--fixed_lam", type=float, default=None, help="EXPLORATORY: skip the validation choice and use this lam for every arm (labelled as exploratory in the log)")
    p.add_argument("--slice_csv", default="../overnight/final_atd12k/atd12k_per_triplet.csv")
    a = p.parse_args()
    import lpips
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    from networks.blocks.multi_flow import multi_flow_combine
    from networks.blocks.raft import BidirCorrBlock, coords_grid as model_coords
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    levels = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    sl = {r["triplet"]: float(r["B_atd_frozen|psnr"]) for r in csv.DictReader(open(a.slice_csv))}
    sc = np.array([sl[n] for n in tnames])
    hard = sc <= np.sort(sc)[len(tnames) // 10 - 1]
    os.makedirs(a.out, exist_ok=True)

    def prep(img0, img1):
        mean_ = torch.cat([img0, img1], 2).mean(1, keepdim=True).mean(2, keepdim=True).mean(3, keepdim=True)
        img0, img1 = img0 - mean_, img1 - mean_
        b, _, h, w = img0.shape
        coord = model_coords(b, h // 8, w // 8, img0.device)
        fmap0, fmap1 = model.feat_encoder([img0, img1])
        corr_fn = BidirCorrBlock(fmap0, fmap1, radius=model.radius, num_levels=model.corr_levels)
        return mean_, img0, img1, coord, corr_fn, model.encoder(img0), model.encoder(img1)

    def level(dec, upd, corr_fn, coord, ds, ft_, f0, f1, fl0, fl1):
        fl0, fl1, ft_ = dec(ft_, f0, f1, fl0, fl1)
        corr, flow = model._corr_scale_lookup(corr_fn, coord, fl0, fl1, emb, downsample=ds)
        dft, dfl = upd(ft_, flow, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        return fl0 + d0, fl1 + d1, ft_ + dft

    def sketch_flows(arm, split, idx, pd, shape):
        local = arm.endswith("_local")  # section 81 stage 2b: per-pixel trust weight from the cache's 5th channel
        f = torch.from_numpy(np.load(os.path.join(a.flows, arm[: -len("_local")] if local else arm, split, f"{idx}.npy")).astype(np.float32))[None].to(dev)
        f = pd.pad(F.interpolate(f, size=shape, mode="bilinear", align_corners=False))  # full resolution, values in full-resolution pixels
        hp, wp = f.shape[-2:]
        down = lambda x: F.adaptive_avg_pool2d(x, (hp // 8, wp // 8)) / 8.0
        c = F.adaptive_avg_pool2d(f[:, 4:5], (hp // 8, wp // 8)) if local else None
        return down(f[:, :2]), down(f[:, 2:4]), c

    def full_forward(img0, img1, ext, lam):
        mean_, img0, img1, coord, corr_fn, (f0_1, f0_2, f0_3, f0_4), (f1_1, f1_2, f1_3, f1_4) = prep(img0, img1)
        fl0, fl1, ft_ = model.decoder4(f0_4, f1_4, emb)
        corr, flow = model._corr_scale_lookup(corr_fn, coord, fl0, fl1, emb, downsample=1)
        dft, dfl = model.update4(ft_, flow, corr)
        d0, d1 = torch.chunk(dfl, 2, 1)
        fl0, fl1, ft_ = fl0 + d0, fl1 + d1, ft_ + dft
        if lam > 0:  # section 76 amendment: mix AFTER the first refinement (the raw decoder4 flow is about zero; mixing before it double-counts the motion)
            wgt = lam if len(ext) < 3 or ext[2] is None else lam * ext[2]  # section 81 stage 2b: local trust weight
            fl0 = (1 - wgt) * fl0 + wgt * ext[0]
            fl1 = (1 - wgt) * fl1 + wgt * ext[1]
        fl0, fl1, ft_ = level(model.decoder3, model.update3, corr_fn, coord, 2, ft_, f0_3, f1_3, fl0, fl1)
        fl0, fl1, ft_ = level(model.decoder2, model.update2, corr_fn, coord, 4, ft_, f0_2, f1_2, fl0, fl1)
        fl0, fl1, mask, img_res = model.decoder1(ft_, f0_1, f1_1, fl0, fl1)
        return torch.clamp(multi_flow_combine(model.comb_block, img0, img1, fl0, fl1, mask, img_res, mean_), 0, 1)

    def run(i0, i1, arm, split, idx, lams):
        with torch.no_grad():
            pd = InputPadder(i0.shape, 16)
            a0, a1 = pd.pad(i0, i1)
            ext = sketch_flows(arm, split, idx, pd, i0.shape[-2:])
            return {lam: pd.unpad(full_forward(a0, a1, ext, lam)) for lam in lams}

    def met(pr, gt):
        return dict(psnr=psnr(pr, gt, reduce=False).item(), lpips=lp(pr * 2 - 1, gt * 2 - 1).item(), cd=chamfer(pr, gt), ef=edge_f(pr, gt)[0])

    import cv2
    arms = a.arms.split(",")
    alice_i = tnames.index(a.alice) if a.alice in tnames else None
    T, chosen = {}, {}
    for arm in arms:
        if a.fixed_lam is not None:
            chosen[arm] = a.fixed_lam
            print(f"[{arm}] EXPLORATORY fixed lam {a.fixed_lam} (no validation choice)", flush=True)
            continue
        V = {l: [] for l in LAMS}
        for i in range(len(va_names)):
            s_ = va_ds[i]
            i0, gt, i1 = (s_[k][None].to(dev) for k in ("i0", "gt", "i1"))
            out = run(i0, i1, arm, "val", i, LAMS)
            with torch.no_grad():
                for l in LAMS:
                    V[l].append(psnr(out[l], gt, reduce=False).item())
        vp = {l: float(np.mean(V[l])) for l in LAMS}
        chosen[arm] = max(LAMS, key=lambda l: vp[l])
        print(f"[{arm}] validation PSNR by lam: " + str({l: round(v, 3) for l, v in vp.items()}) + f" -> chosen {chosen[arm]}", flush=True)
    T["s1"] = []
    for arm in arms:
        T[arm] = []
    for i, n in enumerate(tnames):
        i0, gt, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 2, 3))
        for j, arm in enumerate(arms):
            out = run(i0, i1, arm, "test", i, sorted({0.0, chosen[arm]}))
            with torch.no_grad():
                if j == 0:
                    T["s1"].append(met(out[0.0], gt))
                T[arm].append(met(out[chosen[arm]], gt))
            if i == alice_i:
                for key, im in (("s1", out[0.0]), (arm, out[chosen[arm]])):
                    cv2.imwrite(os.path.join(a.out, f"alice_{key}.png"), cv2.cvtColor((im[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    G = lambda k, q: np.array([r[q] for r in T[k]])
    print(f"{'setting':6s} {'PSNR':>7s} {'LPIPS':>7s} {'Chamfer':>8s} {'EdgeF':>6s} | L0 / L1 / L2 PSNR | hard | Alice")
    for k in T:
        print(f"{k:6s} {G(k, 'psnr').mean():7.3f} {G(k, 'lpips').mean():7.4f} {np.nanmean(G(k, 'cd')):8.3f} {G(k, 'ef').mean():6.3f} | " + " / ".join(f"{G(k, 'psnr')[levels == l].mean():.2f}" for l in (0, 1, 2)) + f" | {G(k, 'psnr')[hard].mean():.2f}" + (f" | {G(k, 'psnr')[alice_i]:.2f}" if alice_i is not None else ""))
    rng = np.random.RandomState(0)
    for arm in arms:
        out = []
        for nm, mk in (("all", np.ones(len(tnames), bool)), ("L0", levels == 0), ("L1", levels == 1), ("L2", levels == 2), ("hard", hard)):
            d = (G(arm, "psnr") - G("s1", "psnr"))[mk]
            lo, hi = boot(d, rng)
            out.append(f"{nm} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  {arm} - s1 PSNR: " + " | ".join(out) + f" | Chamfer {np.nanmean(G(arm, 'cd') - G('s1', 'cd')):+.2f} LPIPS {np.mean(G(arm, 'lpips') - G('s1', 'lpips')):+.4f}", flush=True)
    np.savez(os.path.join(a.out, "sketch_inject.npz"), tnames=np.array(tnames), levels=levels, hard=hard, **{f"{k}_{q}": G(k, q) for k in T for q in ("psnr", "lpips", "cd", "ef")})


if __name__ == "__main__":
    main()
