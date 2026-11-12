"""ToonCrafter with sketch guidance on ATD-12K test triplets (RESEARCH_LOG.md section 83). Runs in the separate ToonCrafter environment
(`CSC490/external_dl/toon/venv`, which reuses the project's torch) from the checkout of ToonCrafter_with_SketchGuidance (Apache-2.0; official ToonCrafter
weights `Doubiiu/ToonCrafter` model.ckpt and sketch_encoder.ckpt).

Settings as section 52 (`toon_baseline.py`): ToonCrafter's own resize (short side 320) and centre crop to 512x320, empty prompt, 50 DDIM steps, guidance 7.5,
eta 1.0, frame stride 10, seed 123; frames 0 and 15 are the inputs and frame 8 is compared with the true middle frame (same resize and crop). Sketch guidance:
16 control frames, all blank except frame 8, which carries the sketch (black lines on white, as the demo expects; ToonCrafter inverts it), control scale 0.6
(the demo default). Arms: none (no control input: plain ToonCrafter), clean (line map of the true middle frame), rough (amplitude 3 px, 30% of strokes deleted,
seeded with 100000 + the triplet's index in the sorted test list, as in `sketch_amt_eval.py`), wrong (control: line map of frame 1). The sketches come from
`models/frame_interp/sketch.py`, the same generator as the sketch-reading AMT model. Frames are written as lossless PNG; scoring is done separately.
usage (cwd = the ToonCrafter checkout, ToonCrafter venv): python scripts/diagnostics/toon_sketch.py ATD12K_DATA --names NAMES.json --repo RTX4900 --out DIR
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torchvision import transforms

ARMS = ("none", "a2s_rough", "rough", "wrong", "a2s_clean", "clean", "a2s_rough2", "a2s_part", "rough_a2s", "hand", "hand_thin", "hand_a2s")  # most important first (amendment: Anime2Sketch arms; section 85: a2s_rough2, a2s_part)


def read_rgb(path):
    return cv2.cvtColor(cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., :3], cv2.COLOR_BGR2RGB)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("--names", required=True)
    p.add_argument("--repo", required=True, help="path of the rtx4900 repository (for the shared sketch generator)")
    p.add_argument("--out", required=True)
    p.add_argument("--control_scale", type=float, default=0.6)
    p.add_argument("--arms", default=",".join(ARMS), help="comma list of arms to run (section 84b runs only 'rough' on validation triplets)")
    p.add_argument("--sakuga", default="", help="section 86d: Sakuga triplet folder (with --split sakuga; frames triplets/NAME/frame{1,2,3}.jpg)")
    p.add_argument("--ext", default="jpg", help="frame file extension for --split sakuga (png for the section-89 clip)")
    p.add_argument("--split", choices=["test", "val", "sakuga"], default="test", help="val: names are validation triplets (held-out training folders), read through the dataset class; rough-sketch seeds 200000 + index")
    p.add_argument("--a2s", default="", help="folder with Anime2Sketch's model.py and sketch_extractor.pth (ToonCrafter's own sketch extractor); enables the a2s_* arms")
    p.add_argument("--seed", type=int, default=123, help="ToonCrafter sampling seed; outputs of seeds other than 123 are saved as ARM_sSEED.png (section 85 sample selection)")
    p.add_argument("--hand_dir", default="", help="section 90: folder of hand-drawn sketches NAME_trace.png / NAME_keys.png at the 512x320 crop; arm 'hand'")
    p.add_argument("--masks", default="", help="section 85: npz with one 320x512 mask per triplet (key = triplet name); arm a2s_part keeps the a2s_clean sketch only inside it")
    a = p.parse_args()
    names = json.load(open(a.names))
    out, data = os.path.abspath(a.out), os.path.abspath(a.data)
    sys.path.insert(0, os.path.abspath(a.repo))
    from models.frame_interp.sketch import line_mask, roughen, roughen_grey
    masks = np.load(a.masks) if a.masks else None
    sys.path.insert(0, os.getcwd())
    import scripts.gradio.i2v_test_application as m
    cap, guides = {}, {}
    m.save_videos = lambda videos, path, filenames=None, fps=8: cap.__setitem__("v", videos.detach().float().cpu())
    m.extract_frames = lambda path: guides.get("frames", [])  # our in-memory control frames instead of reading a video file
    os.makedirs(out, exist_ok=True)  # ToonCrafter creates its temp folder with a single-level mkdir
    net = m.Image2Video(result_dir=os.path.join(out, "_tmp"), resolution="320_512")
    tf = transforms.Compose([transforms.Resize(320), transforms.CenterCrop((320, 512))])
    base = os.path.join(data, "datasets", "test_2k_540p")
    order = sorted(os.listdir(base))
    if a.split == "val":  # section 84b: validation triplets, same geometry as our evaluation (scaled to 540 px high)
        from models.frame_interp.atd12k import Atd12k
        va = Atd12k(data, names, False)
        to8 = lambda t: (t.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8)
    a2s = None
    if a.a2s:  # amendment (section 83): ToonCrafter's own sketch extractor, Anime2Sketch (MIT; model code read before use; weights loaded with weights_only)
        import functools
        import torch.nn as nn
        import torch.nn.functional as F
        sys.path.insert(0, os.path.abspath(a.a2s))
        from model import UnetGenerator
        a2s = UnetGenerator(3, 1, 8, 64, norm_layer=functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False))
        a2s.load_state_dict({k.replace("module.", ""): v for k, v in torch.load(os.path.join(a.a2s, "sketch_extractor.pth"), map_location="cpu", weights_only=True).items()})
        a2s = a2s.cuda().eval()

        def a2s_sketch(img):  # H x W x 3 uint8 RGB -> H x W float in [0, 1], 1 = white background, dark = lines
            x = torch.from_numpy(img).permute(2, 0, 1).float()[None].cuda() / 255.0
            x = F.interpolate(x, size=(512, 1024), mode="bicubic", align_corners=False) * 2 - 1
            with torch.no_grad():
                y = (a2s(x) + 1) / 2
            return F.interpolate(y, size=img.shape[:2], mode="bilinear", align_corners=False)[0, 0].clamp(0, 1).cpu().numpy()
    t_all = time.time()
    sfx = "" if a.seed == 123 else f"_s{a.seed}"
    cache = {}

    def prepare(n):  # frames and sketches of one triplet (recomputed per arm pass; cheap compared with a generation)
        if a.split == "val":
            it = va[names.index(n)]
            f1, f2, f3 = to8(it["i0"]), to8(it["gt"]), to8(it["i1"])
            seed = 200000 + names.index(n)
        elif a.split == "sakuga":
            f1, f2, f3 = (read_rgb(os.path.join(a.sakuga, "triplets", n, f"frame{i}.{a.ext}")) for i in (1, 2, 3))
            seed = 300000 + names.index(n)
        else:
            f1, f2, f3 = (read_rgb(os.path.join(base, n, f"frame{i}.png")) for i in (1, 2, 3))
            seed = 100000 + order.index(n)
        mm = line_mask(f2.astype(np.float32) / 255.0)
        sk = {"clean": mm, "rough": roughen(mm, np.random.RandomState(seed), 3.0, 0.3), "wrong": line_mask(f1.astype(np.float32) / 255.0)}
        grey = {}
        if a2s is not None:
            g = a2s_sketch(f2)
            grey["a2s_clean"] = g  # Anime2Sketch output as is (grey strokes)
            sk["a2s_rough"] = roughen(g < 0.5, np.random.RandomState(seed), 3.0, 0.3)  # binarised, then the same degradation and seed as "rough"
            grey["a2s_rough2"] = roughen_grey(g, np.random.RandomState(seed), 3.0, 0.3)  # section 85: grey strokes kept, same degradation and seed
            # section 85h: style adapter: our-style rough sketch (black lines on white) restyled by Anime2Sketch
            grey["rough_a2s"] = a2s_sketch(np.where(sk["rough"][..., None], 0, 255).astype(np.uint8).repeat(3, 2))
            if masks is not None and n in masks:  # section 85: sketch only inside the uncertainty mask (given at the 512x320 crop; mapped back to the frame)
                H, W = g.shape
                h2, w2 = (320, int(320 * W / H)) if H <= W else (int(320 * H / W), 320)  # torchvision Resize(320) sizes
                full = np.zeros((h2, w2), np.float32)
                y0, x0 = int(round((h2 - 320) / 2.0)), int(round((w2 - 512) / 2.0))  # torchvision CenterCrop offsets
                full[y0:y0 + 320, x0:x0 + 512] = masks[n]
                mk = cv2.resize(full, (W, H), interpolation=cv2.INTER_LINEAR)
                grey["a2s_part"] = 1.0 - (1.0 - g) * mk
        if a.hand_dir:  # section 90: hand-drawn sketch at the 512x320 crop, mapped back to frame size (white outside the crop)
            hp = [os.path.join(a.hand_dir, f"{n}_{k}.png") for k in ("trace", "keys")]
            hp = [x for x in hp if os.path.exists(x)]
            if hp:
                hs = cv2.imread(hp[0], cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
                H, W = f2.shape[:2]
                h2, w2 = (320, int(320 * W / H)) if H <= W else (int(320 * H / W), 320)
                full = np.ones((h2, w2), np.float32)
                y0, x0 = int(round((h2 - 320) / 2.0)), int(round((w2 - 512) / 2.0))
                full[y0:y0 + 320, x0:x0 + 512] = hs
                grey["hand"] = cv2.resize(full, (W, H), interpolation=cv2.INTER_AREA)
                # section 90b: two conversions toward Anime2Sketch's style (thin grey strokes)
                ink = (grey["hand"] < 0.5).astype(np.uint8)
                k3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
                skel, cur = np.zeros_like(ink), ink.copy()
                while cur.any():  # morphological skeleton
                    er = cv2.erode(cur, k3)
                    skel |= cur - cv2.dilate(er, k3)
                    cur = er
                thin = cv2.GaussianBlur(cv2.dilate(skel, k3).astype(np.float32), (0, 0), 0.8)
                grey["hand_thin"] = 1.0 - 0.7 * np.clip(thin / max(float(thin.max()), 1e-6), 0, 1)
                if a2s is not None:
                    grey["hand_a2s"] = a2s_sketch((np.repeat(grey["hand"][..., None], 3, 2) * 255 + 0.5).astype(np.uint8))
        return f1, f2, f3, sk, grey

    for arm in [x for x in ARMS if x in a.arms.split(",")]:  # arm-major: every triplet gets the most important arms first
        if (arm.startswith("a2s") and a2s is None) or (arm == "a2s_part" and masks is None) or (arm.startswith("hand") and not a.hand_dir) or (arm == "hand_a2s" and a2s is None):
            continue
        for k, n in enumerate(names):
            d = os.path.join(out, n)
            if os.path.exists(os.path.join(d, f"{arm}{sfx}.png")):
                continue
            f1, f2, f3, sk, grey = prepare(n)
            os.makedirs(d, exist_ok=True)
            if not os.path.exists(os.path.join(d, "gt.png")):
                gt = tf(torch.from_numpy(f2).permute(2, 0, 1).float() / 255.0)
                cv2.imwrite(os.path.join(d, "gt.png"), cv2.cvtColor((gt.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            t0 = time.time()
            if arm == "none":
                guides["frames"] = []
                net.get_image(f1, "", steps=50, cfg_scale=7.5, eta=1.0, fs=10, seed=a.seed, image2=f3, frame_guides=None, control_scale=a.control_scale)
            else:
                blank = np.full(f1.shape, 255, np.uint8)
                frame8 = (grey[arm][..., None] * 255 + 0.5).astype(np.uint8).repeat(3, 2) if arm in grey else np.where(sk[arm][..., None], 0, 255).astype(np.uint8).repeat(3, 2)
                guides["frames"] = [frame8 if t == 8 else blank for t in range(16)]
                net.get_image(f1, "", steps=50, cfg_scale=7.5, eta=1.0, fs=10, seed=a.seed, image2=f3, frame_guides="in-memory", control_scale=a.control_scale)
            v = ((cap["v"][0, 0] + 1) / 2).clamp(0, 1)  # c, t, h, w
            cv2.imwrite(os.path.join(d, f"{arm}{sfx}.png"), cv2.cvtColor((v[:, 8].permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
            print(f"{arm} {k + 1}/{len(names)} {n}: {time.time() - t0:.1f}s", flush=True)
        print(f"arm {arm} finished after {(time.time() - t_all) / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
