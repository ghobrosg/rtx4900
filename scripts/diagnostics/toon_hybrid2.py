"""Fair AMT / ToonCrafter-with-sketch switch H2 (RESEARCH_LOG.md section 84b). Runs in the project venv; uses existing ToonCrafter outputs.

H2: output ToonCrafter + rough sketch when AMT's OWN Chamfer distance to the rough sketch (Canny edges of AMT's output against the sketch lines, at
ToonCrafter's 512x320 crop) exceeds tau, else AMT. tau is chosen on the validation triplets (`--val_dir`, `--val_names`; rough-sketch seeds 200000 + index)
by maximising the hybrid's mean PSNR over the AMT-Chamfer quantiles 0, 5, ..., 100%, then applied unchanged to the test triplets (`--dir`, `--names`;
seeds 100000 + the index in the sorted test list). Test results per level with paired CIs against AMT, ToonCrafter + rough and the oracle switch.
usage: python -I scripts/diagnostics/toon_hybrid2.py ATD12K_DATA --dir ../diag_e87/out --names ../diag_e87/names.json --val_dir ../diag_e87/out_val --val_names ../diag_e87/names_val.json --amt_dir models/AMT --amt_ckpt runs/AMT-S_crop512/last.pth
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import Atd12k  # noqa: E402
from models.frame_interp.sketch import line_mask, roughen  # noqa: E402
from toon_hybrid import ALICE, chamfer_to, edges  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--dir", required=True)
    p.add_argument("--names", required=True)
    p.add_argument("--val_dir", required=True)
    p.add_argument("--val_names", required=True)
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt_ckpt", required=True)
    a = p.parse_args()
    import lpips
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    base = os.path.join(a.data, "datasets")
    order = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    amt = load_amt(os.path.abspath(a.amt_dir), "S", dev)
    amt.load_state_dict(torch.load(a.amt_ckpt, map_location="cpu", weights_only=True)); amt.eval()
    sys.path.insert(0, os.path.abspath(a.amt_dir))
    from utils.utils import InputPadder
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    dd = DISTS().to(dev).eval()
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    to8 = lambda t: (t.permute(1, 2, 0).cpu().numpy() * 255 + 0.5).astype(np.uint8)
    T = lambda x: torch.from_numpy(x).permute(2, 0, 1).float()[None].to(dev) / 255.0

    def run(names, d, frames, seed_of):
        rows = []
        with torch.no_grad():
            for n in names:
                i0, f2, i1 = frames(n)
                gt8 = cv2.cvtColor(cv2.imread(os.path.join(d, n, "gt.png")), cv2.COLOR_BGR2RGB)
                toon8 = cv2.cvtColor(cv2.imread(os.path.join(d, n, "rough.png")), cv2.COLOR_BGR2RGB)
                pd = InputPadder(i0[None].shape, 16)
                a0, a1 = pd.pad(i0[None].to(dev), i1[None].to(dev))
                amt8 = to8(tf(pd.unpad(amt(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)[0]))
                sk = roughen(line_mask(f2.permute(1, 2, 0).numpy()), np.random.RandomState(seed_of(n)), 3.0, 0.3)
                sk = tf(torch.from_numpy(sk.astype(np.float32))[None])[0].numpy() > 0.5
                g = T(gt8)
                r = {"c_amt": chamfer_to(edges(amt8), sk)}
                for k, im in (("amt", amt8), ("toon", toon8)):
                    o = T(im)
                    r[k] = ((10 * torch.log10(1.0 / ((o - g) ** 2).mean().clamp(min=1e-10))).item(), lp(o * 2 - 1, g * 2 - 1).item(), dd(o, g).item())
                rows.append(r)
        return rows

    vnames = json.load(open(a.val_names))
    vds = Atd12k(a.data, vnames, False)
    vrows = run(vnames, a.val_dir, lambda n: (lambda it: (it["i0"], it["gt"], it["i1"]))(vds[vnames.index(n)]), lambda n: 200000 + vnames.index(n))
    vc = np.array([r["c_amt"] for r in vrows])
    vp = {k: np.array([r[k][0] for r in vrows]) for k in ("amt", "toon")}
    taus = sorted(set(np.percentile(vc, list(range(0, 101, 5))).tolist() + [np.inf]))
    vh = {t: np.where(vc > t, vp["toon"], vp["amt"]).mean() for t in taus}
    tau = max(taus, key=lambda t: vh[t])
    print(f"validation ({len(vnames)}): AMT {vp['amt'].mean():.3f}, ToonCrafter+rough {vp['toon'].mean():.3f}, oracle {np.maximum(vp['amt'], vp['toon']).mean():.3f}; "
          f"best tau {tau:.2f} -> hybrid {vh[tau]:.3f} (switches {np.mean(vc > tau):.0%})", flush=True)

    tnames = json.load(open(a.names))
    lv = np.array([json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))["level"] for n in tnames])
    trows = run(tnames, a.dir, lambda n: tuple(load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png")) for k in (1, 2, 3)), lambda n: 100000 + order.index(n))
    tc = np.array([r["c_amt"] for r in trows])
    pick = tc > tau
    G = {}
    for j, q in enumerate(("psnr", "lpips", "dists")):
        am, to = np.array([r["amt"][j] for r in trows]), np.array([r["toon"][j] for r in trows])
        G.setdefault("amt", {})[q], G.setdefault("toon", {})[q] = am, to
        G.setdefault("H2", {})[q] = np.where(pick, to, am)
        best = np.array([r["toon"][0] > r["amt"][0] for r in trows])
        G.setdefault("oracle", {})[q] = np.where(best, to, am)
    rng = np.random.RandomState(0)
    ci = lambda d: np.percentile([d[rng.randint(0, len(d), len(d))].mean() for _ in range(2000)], [2.5, 97.5])
    for l in (0, 1, 2):
        print(f"test level {l}: H2 switches to ToonCrafter in {pick[lv == l].mean():.0%} of {(lv == l).sum()}")
    print(f"{'method':7s} " + " | ".join(f"L{l} PSNR / LPIPS / DISTS" for l in (0, 1, 2)))
    for k in G:
        print(f"{k:7s} " + " | ".join(f"{G[k]['psnr'][lv == l].mean():.2f} / {G[k]['lpips'][lv == l].mean():.4f} / {G[k]['dists'][lv == l].mean():.4f}" for l in (0, 1, 2)))
    for ref in ("amt", "toon"):
        print(f"\nH2 and oracle minus {ref} (95% CI):")
        for k in ("H2", "oracle"):
            parts = []
            for l in (0, 1, 2):
                m = lv == l
                for q, fmt in (("psnr", "+.2f"), ("dists", "+.4f")):
                    d = (G[k][q] - G[ref][q])[m]
                    lo, hi = ci(d)
                    parts.append(f"L{l} {q} {d.mean():{fmt}} [{lo:{fmt}}, {hi:{fmt}}]")
            print(f"  {k:7s} " + " | ".join(parts))
    if ALICE in tnames:
        i = tnames.index(ALICE)
        print(f"\nfalling Alice: AMT Chamfer to sketch {tc[i]:.2f} (tau {tau:.2f}) -> H2 picks {'ToonCrafter' if pick[i] else 'AMT'}")
    np.savez(os.path.join(a.dir, "hybrid2.npz"), names=np.array(tnames), levels=lv, pick=pick, tau=tau, c_amt=tc, val_c=vc, **{f"{k}_{q}": G[k][q] for k in G for q in G[k]})


if __name__ == "__main__":
    main()
