"""Stage 1 of E2 / E3 (RESEARCH_LOG.md section 73): SEA-RAFT (TSKH432-M, scale 0) flows F(frame1 to frame3) and F(frame3 to frame1) for the 500 validation and 2,000 test triplets, stored at 1/4 resolution
(area average, values in full-resolution pixels) as float16 files `OUT/{val,test}/<index>.npy` with shape (4, H/4, W/4) = [F01x, F01y, F10x, F10y]. Separate process because SEA-RAFT and AMT both define a package called `utils`.
usage: python -I scripts/diagnostics/flow_cache_e73.py ATD12K_DATA --out DIR
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from animerun_check import HF_TSKH, SINTEL_M  # noqa: E402
from atd12k_check import load_rgb  # noqa: E402
from models.frame_interp.atd12k import Atd12k, split_atd  # noqa: E402
from models.frame_interp.searaft import estimate_flow, load_searaft  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    raft = load_searaft(dev, cfg=SINTEL_M, hf_id=HF_TSKH, scale=0)
    base = os.path.join(a.data, "datasets")
    _, va_names = split_atd(a.data, 500)
    va_ds = Atd12k(a.data, va_names, False)
    tnames = sorted(os.listdir(os.path.join(base, "test_2k_540p")))
    for split in ("val", "test"):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
    json.dump(dict(val=list(map(str, va_names)), test=tnames), open(os.path.join(a.out, "names.json"), "w"))

    def save(split, idx, i0, i1):
        with torch.no_grad():
            f01 = estimate_flow(raft, i0, i1)
            f10 = estimate_flow(raft, i1, i0)
            f = F.adaptive_avg_pool2d(torch.cat([f01, f10], 1), (f01.shape[-2] // 4, f01.shape[-1] // 4))
        np.save(os.path.join(a.out, split, f"{idx}.npy"), f[0].half().cpu().numpy())

    for i in range(len(va_names)):
        s = va_ds[i]
        save("val", i, s["i0"][None].to(dev), s["i1"][None].to(dev))
    print("validation flows done", flush=True)
    for i, n in enumerate(tnames):
        i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
        save("test", i, i0, i1)
        if (i + 1) % 500 == 0:
            print("test flows", i + 1, flush=True)
    print("done")


if __name__ == "__main__":
    main()
