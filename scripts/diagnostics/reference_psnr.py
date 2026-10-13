"""No-learning reference PSNRs on the trainer's validation split (RESEARCH_LOG.md section 9).

usage: python scripts/diagnostics/reference_psnr.py VIMEO_ROOT CACHE

Reports PSNR of: avg(I0,I1), each splatted midpoint image, avg of both splatted images, and I0 alone, plus the
value ranges of the images and flows that the generator's first conv sees. Needs a CUDA GPU.
"""
import os
import sys

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root
from models.frame_interp.metrics import psnr
from models.frame_interp.splatting import midpoint_images
from models.frame_interp.vimeo90k import Vimeo, split_ids


def main():
    vimeo, cache = sys.argv[1], sys.argv[2]
    _, va = split_ids(vimeo, 2000)
    dl = DataLoader(Vimeo(vimeo, cache, va, False), 16, num_workers=4)
    dev = torch.device("cuda")
    names = ["avg(I0,I1)", "splat w0 only", "splat w1 only", "avg(w0,w1)", "I0 alone"]
    tot = {n: 0.0 for n in names}
    n_, first = 0, None
    with torch.no_grad():
        for b in dl:
            if first is None:
                first = {k: v.clone() for k, v in b.items()}
            b = {k: v.to(dev) for k, v in b.items()}
            w0, w1 = midpoint_images(b["i0"], b["i1"], b["f01"], b["f10"])
            preds = [0.5 * (b["i0"] + b["i1"]), w0, w1, 0.5 * (w0 + w1), b["i0"]]
            for n, p in zip(names, preds):
                tot[n] += psnr(p, b["gt"]).item() * len(p)
            n_ += len(b["gt"])
    print("validation triplets:", n_)
    for n in names:
        print(f"{n:16s} {tot[n] / n_:.3f} dB")
    for k in ("i0", "f01", "f10"):
        print(f"{k}: mean|x| {first[k].abs().mean():.3f}  std {first[k].std():.3f}  max|x| {first[k].abs().max():.1f}")


if __name__ == "__main__":  # required on Windows: DataLoader workers re-import this file
    main()
