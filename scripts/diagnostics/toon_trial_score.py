"""Stage 3 of the pipeline trials (project venv): build every pipeline variant from the stage-1 caches and stage-2 ToonCrafter frames, and score them.

Variants (composite = m * ToonCrafter + (1 - m) * AMT, m = soft(U > 0.0293) as `toon_composite.py`; gate = section 85e drift gate, d = 0.0206):
  amt          AMT scale 1 alone
  current      the frozen pipeline: free ToonCrafter pasted into AMT scale 1, with the drift gate   (ONE seed here; the frozen pipeline uses 3)
  B            change B: free ToonCrafter pasted into AMT + half-scale blend (its own U), with the gate
  A            change A: ToonCrafter anchored to AMT scale 1, pasted into AMT scale 1 (no gate; '+gate' also reported)
  A+B          both: ToonCrafter anchored to AMT + blend, pasted into AMT + blend (no gate; '+gate' also reported)
  toon         free ToonCrafter alone
Reports PSNR and DISTS per variant, paired differences against `current` with 95% bootstrap intervals (small n: a trial, not a claim), how often
the gate fires, and writes a montage per triplet (gt | AMT | current | A+B | uncertain region) to OUT/montage (copyrighted frames: keep local).
usage: python -I scripts/diagnostics/toon_trial_score.py --cache_dir TRIAL --toon_dir TRIAL/toon --out TRIAL/score
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch

T_FROZEN, D_FROZEN = 0.0293, 0.0206
KER = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


def soft(binary):
    return np.clip(cv2.GaussianBlur(cv2.dilate(binary.astype(np.uint8), KER).astype(np.float32), (0, 0), 3), 0, 1)


def comp(tc, am, m):
    return m[..., None] * tc + (1 - m[..., None]) * am


def drift(tc, am, m):  # section 85e: mean |ToonCrafter - AMT| over the confident pixels
    w = (1 - m)[..., None]
    return float((np.abs(tc - am) * w).sum() / max(w.sum() * 3, 1e-6))


def rd(p):
    return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def psnr(o, g):
    return float(10 * np.log10(1.0 / max(((o - g) ** 2).mean(), 1e-10)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--toon_dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from DISTS_pytorch import DISTS
    dev = torch.device("cuda")
    dd = DISTS().to(dev).eval()
    T = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].to(dev)
    names = [n for n in json.load(open(os.path.join(a.cache_dir, "names.json"))) if all(os.path.exists(os.path.join(a.toon_dir, n, f"{k}.png")) for k in ("free", "anc_s1", "anc_blend"))]
    C = {k: np.load(os.path.join(a.cache_dir, f"cache_{k}.npz")) for k in ("s1", "blend")}
    os.makedirs(os.path.join(a.out, "montage"), exist_ok=True)
    V = ["amt", "current", "B", "A", "A+gate", "A+B", "A+B+gate", "toon"]
    R = {v: {"psnr": [], "dists": []} for v in V}
    gate = {"current": 0, "B": 0, "A+gate": 0, "A+B+gate": 0}
    shares = {"s1": [], "blend": []}
    for n in names:
        g = rd(os.path.join(a.toon_dir, n, "gt.png"))
        am = {k: C[k][f"amt_{n}"].astype(np.float32) / 255.0 for k in C}
        ms = {k: soft(C[k][f"u_{n}"].astype(np.float32) > T_FROZEN) for k in C}
        for k in ms:
            shares[k].append(ms[k].mean())
        tc = {k: rd(os.path.join(a.toon_dir, n, f"{k}.png")) for k in ("free", "anc_s1", "anc_blend")}

        def gated(t, key, label):
            if drift(t, am[key], ms[key]) > D_FROZEN:
                gate[label] += 1
                return am[key]
            return comp(t, am[key], ms[key])

        out = {"amt": am["s1"], "current": gated(tc["free"], "s1", "current"), "B": gated(tc["free"], "blend", "B"),
               "A": comp(tc["anc_s1"], am["s1"], ms["s1"]), "A+gate": gated(tc["anc_s1"], "s1", "A+gate"),
               "A+B": comp(tc["anc_blend"], am["blend"], ms["blend"]), "A+B+gate": gated(tc["anc_blend"], "blend", "A+B+gate"), "toon": tc["free"]}
        with torch.no_grad():
            for v in V:
                R[v]["psnr"].append(psnr(out[v], g))
                R[v]["dists"].append(float(dd(T(out[v]), T(g), batch_average=True)))
        edge = cv2.morphologyEx((ms["blend"] > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
        region = out["A+B"].copy()
        region[edge] = (1.0, 0.0, 0.0)
        tiles = [g, out["amt"], out["current"], out["A+B"], region]
        lab = ["truth", f"AMT {R['amt']['psnr'][-1]:.1f}", f"current {R['current']['psnr'][-1]:.1f}", f"A+B {R['A+B']['psnr'][-1]:.1f}", "A+B, red = ToonCrafter region"]
        row = []
        for im, t in zip(tiles, lab):
            im8 = cv2.cvtColor((np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.putText(im8, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im8, t, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            row.append(im8)
        cv2.imwrite(os.path.join(a.out, "montage", f"{n}.jpg"), np.concatenate(row, 1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    rng = np.random.RandomState(0)
    lines = [f"pipeline trial on {len(names)} validation triplets (hardest by AMT's own uncertainty; ONE ToonCrafter seed, 123)",
             f"ToonCrafter share of the frame: AMT scale 1 {np.mean(shares['s1']) * 100:.1f}%, AMT + blend {np.mean(shares['blend']) * 100:.1f}%",
             f"drift gate fired (fell back to AMT): " + ", ".join(f"{k} {v}/{len(names)}" for k, v in gate.items()), "",
             f"{'variant':10s} {'PSNR':>7s} {'DISTS':>7s} | minus current: PSNR [95% CI]            DISTS [95% CI]"]
    for v in V:
        P, D = np.array(R[v]["psnr"]), np.array(R[v]["dists"])
        s = f"{v:10s} {P.mean():7.2f} {D.mean():7.4f}"
        if v != "current":
            parts = []
            for q, arr in (("psnr", P), ("dists", D)):
                d = arr - np.array(R["current"][q])
                b = d[rng.randint(0, len(d), (2000, len(d)))].mean(1)
                parts.append(f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]" if q == "psnr" else f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]")
            s += " | " + "   ".join(parts)
        lines.append(s)
    lines += ["", "per triplet PSNR (amt / current / B / A / A+B / toon):"]
    for i, n in enumerate(names):
        lines.append(f"  {n}: " + " / ".join(f"{R[v]['psnr'][i]:.2f}" for v in ("amt", "current", "B", "A", "A+B", "toon")))
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.out, "trial_scores.txt"), "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
