"""Sketch conditions and difficulty levels for the Anita triplets (RESEARCH_LOG.md section 92). Runs in the project venv.

At ToonCrafter's 512x320 crop (resize short side 320, centre crop), written as NAME_trace.png so toon_sketch.py's hand-sketch path reads them unchanged:
  sk_raw   the animator's sketch as is (grey)
  sk_a2s   Anime2Sketch applied to the animator's sketch (whole frame first, then cropped, as the a2s_clean sketch)
  gt_a2s   Anime2Sketch of the true colour frame (the simulated sketch of the earlier sections; reference)
Levels: tertiles of AMT's crop PSNR (cache from amt_uncertainty_cache.py) -> OUT/levels_anita.json (0 easiest, 2 hardest), 30 per tertile.
usage: python -I scripts/diagnostics/anita_sketches.py --dir ../diag_e95 --cache ../diag_e95/amt_anita_s.npz --a2s ../external_dl/anima2sketch
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from translator_data import load_a2s  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--a2s", required=True)
    a = p.parse_args()
    names = json.load(open(os.path.join(a.dir, "names_anita.json")))
    ct = np.load(a.cache)
    a2s = load_a2s(a.a2s)
    tf = transforms.Compose([transforms.Resize(320, antialias=True), transforms.CenterCrop((320, 512))])
    rd = lambda pth: torch.from_numpy(cv2.cvtColor(cv2.imread(pth), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).permute(2, 0, 1)[None].cuda()

    def sketch(x):
        y = F.interpolate(x, size=(512, 1024), mode="bicubic", align_corners=False) * 2 - 1
        with torch.no_grad():
            return F.interpolate((a2s(y) + 1) / 2, size=x.shape[2:], mode="bilinear", align_corners=False).clamp(0, 1)

    psnr = {}
    for n in names:
        d = os.path.join(a.dir, "triplets", n)
        gt, sk = rd(os.path.join(d, "frame2.png")), rd(os.path.join(d, "sketch.png"))
        if float(sk.mean(1).median()) < 0.5:  # amendment: a few works store light lines on dark paper; normalise to dark lines on white
            sk = 1.0 - sk
        out = {"sk_raw": tf(sk.mean(1, keepdim=True)), "sk_a2s": tf(sketch(sk)), "gt_a2s": tf(sketch(gt))}
        for c, v in out.items():
            os.makedirs(os.path.join(a.dir, "sketches", c), exist_ok=True)
            cv2.imwrite(os.path.join(a.dir, "sketches", c, f"{n}_trace.png"), (v[0, 0].clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8))
        g = tf(gt)[0].permute(1, 2, 0).cpu().numpy()
        am = ct[f"amt_{n}"].astype(np.float32) / 255.0
        psnr[n] = float(10 * np.log10(1.0 / max(np.mean((am - g) ** 2), 1e-10)))
    cut = np.percentile(list(psnr.values()), [100 / 3, 200 / 3])
    lv = {n: int(2 - np.searchsorted(cut, v, side="right")) for n, v in psnr.items()}  # low PSNR -> level 2 (hardest)
    json.dump(lv, open(os.path.join(a.dir, "levels_anita.json"), "w"), indent=1)
    print("AMT crop PSNR tertile cuts", np.round(cut, 2), "| per level", [sum(v == k for v in lv.values()) for k in (0, 1, 2)],
          "| mean AMT PSNR per level", [round(float(np.mean([psnr[n] for n in names if lv[n] == k])), 2) for k in (0, 1, 2)])


if __name__ == "__main__":
    main()
