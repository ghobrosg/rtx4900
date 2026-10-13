"""Step 1: run frozen SEA-RAFT on endpoint frames (im1, im3) only and cache
float16 flows [F01, F10] as <cache>/<seq>/<clip>/flow.npy (4xHxW)."""
import argparse
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # repo root, so `models.frame_interp` resolves
from models.frame_interp.vimeo90k import flow_path, load_rgb, read_list, unc_path
from models.frame_interp.searaft import estimate_flow_unc, load_searaft


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vimeo_root", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--lists", nargs="+", default=["tri_trainlist.txt", "tri_testlist.txt"])
    p.add_argument("--ckpt", default=None, help="local .pth; default downloads from HuggingFace")
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--n_viz", type=int, default=20)
    p.add_argument("--limit", type=int, default=0, help="debug: only first N triplets")
    p.add_argument("--unc", action="store_true",
                   help="also cache SEA-RAFT uncertainty (log_b) as unc.npy; skips triplets that already have it "
                        "and never overwrites an existing flow.npy")
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_searaft(dev, ckpt=a.ckpt, scale=a.scale)
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "SEA-RAFT", "core")))
    from utils.flow_viz import flow_to_image

    ids = [t for l in a.lists for t in read_list(a.vimeo_root, l)]
    done = (lambda t: os.path.exists(unc_path(a.cache, t))) if a.unc else (lambda t: os.path.exists(flow_path(a.cache, t)))
    ids = [t for t in ids if not done(t)]
    if a.limit:
        ids = ids[: a.limit]
    viz_dir = os.path.join(a.cache, "_viz")
    os.makedirs(viz_dir, exist_ok=True)
    nviz = 0
    for s in range(0, len(ids), a.bs):
        chunk = ids[s : s + a.bs]
        load = lambda k: torch.stack([load_rgb(os.path.join(a.vimeo_root, "sequences", t, f"im{k}.png")) for t in chunk]).to(dev)
        i0, i1 = load(1), load(3)
        with torch.no_grad():
            (f01, u01), (f10, u10) = estimate_flow_unc(model, i0, i1), estimate_flow_unc(model, i1, i0)
        fl = torch.cat([f01, f10], 1).half().cpu().numpy()
        un = torch.cat([u01, u10], 1).half().cpu().numpy()
        for t, f, u in zip(chunk, fl, un):
            os.makedirs(os.path.dirname(flow_path(a.cache, t)), exist_ok=True)
            if a.unc:
                np.save(unc_path(a.cache, t), u)
            if os.path.exists(flow_path(a.cache, t)):  # --unc pass: keep the flow already cached
                continue
            np.save(flow_path(a.cache, t), f)
            if nviz < a.n_viz:
                v = np.concatenate([flow_to_image(f[:2].astype(np.float32).transpose(1, 2, 0), convert_to_bgr=True),
                                    flow_to_image(f[2:].astype(np.float32).transpose(1, 2, 0), convert_to_bgr=True)], 1)
                cv2.imwrite(os.path.join(viz_dir, t.replace("/", "_") + ".jpg"), v)
                nviz += 1
        print(f"{s + len(chunk)}/{len(ids)}", flush=True)


if __name__ == "__main__":
    main()
