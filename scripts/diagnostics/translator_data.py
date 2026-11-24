"""Data for the sketch translator (RESEARCH_LOG.md section 91). Runs in the project venv; Anime2Sketch code is imported from its folder (read before use).

Per triplet, at ToonCrafter's 512x320 crop (resize short side to 320, centre crop, as toon_sketch.py):
  amt      AMT's middle frame (RGB uint8)
  a2s_amt  Anime2Sketch of AMT's middle frame (uint8, 255 = white)
  a2s_gt   Anime2Sketch of the true middle frame (uint8): the translator's target (training) / the ceiling sketch (test)
Anime2Sketch runs on the whole frame first and is cropped afterwards, exactly like the a2s_clean sketch of toon_sketch.py.
--mode train: every train_10k triplet, frames scaled to 540 px high, AMT = the PUBLISHED AMT-S (never trained on ATD-12K; see section 91), written to
  uint8 memmaps in OUT/ plus names.json and val.json (the 500 split_atd validation triplets, the translator's validation set).
--mode test: test_2k_540p triplets from --names, AMT = --amt_ckpt (our fine-tuned model); writes OUT.npz.
usage: python -I scripts/diagnostics/translator_data.py ATD12K_DATA --mode train --amt_dir models/AMT --a2s ../external_dl/anime2sketch --out ../diag_e94/train
       python -I scripts/diagnostics/translator_data.py ATD12K_DATA --mode test --names N.json --amt_ckpt runs/AMT-S_crop512/last.pth --amt_dir models/AMT --a2s ../external_dl/anime2sketch --out ../diag_e94/test_hand.npz
"""
import argparse
import functools
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from external_baselines import load_amt  # noqa: E402
from models.frame_interp.atd12k import split_atd  # noqa: E402


def load_a2s(folder):
    sys.path.insert(0, os.path.abspath(folder))
    from model import UnetGenerator
    net = UnetGenerator(3, 1, 8, 64, norm_layer=functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False))
    net.load_state_dict({k.replace("module.", ""): v for k, v in torch.load(os.path.join(folder, "sketch_extractor.pth"), map_location="cpu", weights_only=True).items()})
    return net.cuda().eval()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--mode", choices=["train", "test"], required=True)
    p.add_argument("--names", default="")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--amt_ckpt", default="", help="test mode: our fine-tuned AMT; train mode uses the published weights")
    p.add_argument("--a2s", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    dev = torch.device("cuda")
    amt = load_amt(os.path.abspath(a.amt_dir), "S", dev)
    if a.mode == "test":
        amt.load_state_dict(torch.load(a.amt_ckpt, map_location="cpu", weights_only=True)); amt.eval()
    sys.path.insert(0, os.path.abspath(a.amt_dir))
    from utils.utils import InputPadder
    a2s = load_a2s(a.a2s)
    tf = transforms.Compose([transforms.Resize(320, antialias=True), transforms.CenterCrop((320, 512))])
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)

    def sketch(x):  # 1x3xHxW in [0,1] (whole frame) -> 1x1xHxW in [0,1], as a2s_sketch in toon_sketch.py
        y = F.interpolate(x, size=(512, 1024), mode="bicubic", align_corners=False) * 2 - 1
        return F.interpolate((a2s(y) + 1) / 2, size=x.shape[2:], mode="bilinear", align_corners=False).clamp(0, 1)

    def read(path, height):
        im = cv2.imread(path)
        if im.shape[0] != height:
            im = cv2.resize(im, (int(round(im.shape[1] * height / im.shape[0])), height), interpolation=cv2.INTER_AREA)
        im = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        return torch.from_numpy(im).permute(2, 0, 1)[None].to(dev)

    def one(f0, f1, f2):
        pd = InputPadder(f0.shape, 16)
        a0, a1 = pd.pad(f0, f1)
        am = pd.unpad(amt(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
        am = torch.round(am * 255) / 255  # the 8-bit frame ToonCrafter-side code would see
        to8 = lambda t: (t.clamp(0, 1) * 255 + 0.5).byte().cpu().numpy()
        return to8(tf(am)[0].permute(1, 2, 0)), to8(tf(sketch(am))[0, 0]), to8(tf(sketch(f2))[0, 0])

    t0 = time.time()
    with torch.no_grad():
        if a.mode == "train":
            tr, val = split_atd(a.data)
            names = sorted(tr + val)
            os.makedirs(a.out, exist_ok=True)
            json.dump(names, open(os.path.join(a.out, "names.json"), "w"))
            json.dump(val, open(os.path.join(a.out, "val.json"), "w"))
            N = len(names)
            mm = {k: np.lib.format.open_memmap(os.path.join(a.out, f"{k}.npy"), mode="w+", dtype=np.uint8, shape=s)
                  for k, s in (("amt", (N, 320, 512, 3)), ("a2s_amt", (N, 320, 512)), ("a2s_gt", (N, 320, 512)))}
            base = os.path.join(a.data, "datasets", "train_10k")
            for i, n in enumerate(names):
                f0, f2, f1 = (read(os.path.join(base, n, f"frame{k}.jpg"), 540) for k in (1, 2, 3))
                mm["amt"][i], mm["a2s_amt"][i], mm["a2s_gt"][i] = one(f0, f1, f2)
                if i % 500 == 0:
                    print(f"{i + 1}/{N} {n} {(time.time() - t0) / 60:.1f} min", flush=True)
            for v in mm.values():
                v.flush()
        else:
            names = json.load(open(a.names))
            base = os.path.join(a.data, "datasets", "test_2k_540p")
            res = {}
            for n in names:
                f0, f2, f1 = (read(os.path.join(base, n, f"frame{k}.png"), 540) for k in (1, 2, 3))
                res[f"amt_{n}"], res[f"a2s_amt_{n}"], res[f"a2s_gt_{n}"] = one(f0, f1, f2)
            np.savez_compressed(a.out, **res)
    print(f"done in {(time.time() - t0) / 60:.1f} min ->", a.out, flush=True)


if __name__ == "__main__":
    main()
