"""[Section 74 variant of flow_cache_e73.py: the 9,500 TRAINING triplets, for fine-tuning with the external flow (E2b)]
Stage 1 of E2 / E3 (RESEARCH_LOG.md section 73): SEA-RAFT (TSKH432-M, scale 0) flows F(frame1 to frame3) and F(frame3 to frame1) for the 500 validation and 2,000 test triplets, stored at 1/4 resolution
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
    tr_names, _ = split_atd(a.data, 500)
    ds = Atd12k(a.data, tr_names, False)
    os.makedirs(os.path.join(a.out, "train"), exist_ok=True)
    json.dump(list(map(str, tr_names)), open(os.path.join(a.out, "train_names.json"), "w"))
    for i in range(len(tr_names)):
        path = os.path.join(a.out, "train", f"{i}.npy")
        if os.path.exists(path):
            continue
        s_ = ds[i]
        i0, i1 = s_["i0"][None].to(dev), s_["i1"][None].to(dev)
        with torch.no_grad():
            f01 = estimate_flow(raft, i0, i1)
            f10 = estimate_flow(raft, i1, i0)
            f = F.adaptive_avg_pool2d(torch.cat([f01, f10], 1), (f01.shape[-2] // 4, f01.shape[-1] // 4))
        np.save(path, f[0].half().cpu().numpy())
        if (i + 1) % 500 == 0:
            print("train flows", i + 1, flush=True)
    print("done")


if __name__ == "__main__":
    main()
