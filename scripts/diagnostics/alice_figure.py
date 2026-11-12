"""Poster figure of the falling-Alice triplet (RESEARCH_LOG.md section 86c). Runs in the project venv. Output stays outside the repository (ATD-12K frames
are copyrighted; not to be published without checking the dataset terms).

Panels (ToonCrafter's 512x320 crop): key frame 0, key frame 1, AMT output, AMT's uncertainty U with the composite mask outline, the sketch, the median of
the three ToonCrafter samples, the final composite, the ground truth; PSNR on the output panels. Composite = the frozen section-85 pipeline
(t = 0.0293, d = 0.0206, median of seeds 123 / 7 / 2024).
usage: python -I scripts/diagnostics/alice_figure.py ATD12K_DATA --test_dir ../diag_e87/out --cache ../diag_e88/amt_test.npz --sketch ../diag_e90/alice_sketch.png --out ../diag_e90/alice_figure.png
"""
import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision import transforms  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from toon_composite import comp, drift, psnr, rd, soft, spread  # noqa: E402

NAME = "Disney_v4_20_044383_s2"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--test_dir", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--sketch", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name", default=NAME)
    p.add_argument("--t", type=float, default=0.0293)
    p.add_argument("--d", type=float, default=0.0206)
    a = p.parse_args()
    n = a.name
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    key = [tf(torch.from_numpy(rd(os.path.join(a.data, "datasets", "test_2k_540p", n, f"frame{i}.png"))).permute(2, 0, 1)).permute(1, 2, 0).numpy() for i in (1, 3)]
    ct = np.load(a.cache)
    am = ct[f"amt_{n}"].astype(np.float32) / 255.0
    u = ct[f"u_{n}"].astype(np.float32)
    g = rd(os.path.join(a.test_dir, n, "gt.png"))
    _, med = spread([rd(os.path.join(a.test_dir, n, f"a2s_clean{s}.png")) for s in ("", "_s7", "_s2024")])
    m = soft(u > a.t)
    if drift(med, am, m) > a.d:
        m = np.zeros_like(m)
    out = comp(med, am, m, False)
    sk = cv2.imread(a.sketch, cv2.IMREAD_GRAYSCALE)
    panels = [(key[0], "key frame 0"), (key[1], "key frame 1"), (am, f"AMT (ours) {psnr(am, g):.1f} dB"), (None, "AMT uncertainty + mask"),
              (sk, "animator's sketch (simulated)"), (med, f"ToonCrafter, median of 3  {psnr(med, g):.1f} dB"), (out, f"composite  {psnr(out, g):.1f} dB"), (g, "ground truth")]
    fig, ax = plt.subplots(2, 4, figsize=(16, 5.4))
    for k, (img, title) in enumerate(panels):
        x = ax.flat[k]
        if img is None:
            x.imshow(u / max(float(np.percentile(u, 99.5)), 1e-6), cmap="magma", vmin=0, vmax=1)
            x.contour(m, levels=[0.5], colors="cyan", linewidths=1.2)
        elif img.ndim == 2:
            x.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            x.imshow(np.clip(img, 0, 1))
        x.set_title(title, fontsize=11)
        x.axis("off")
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f"saved {a.out}; masked share {m.mean():.1%}; AMT {psnr(am, g):.2f}, median {psnr(med, g):.2f}, composite {psnr(out, g):.2f}")


if __name__ == "__main__":
    main()
