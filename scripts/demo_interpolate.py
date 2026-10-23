"""Frame-rate multiplier demo with a sharpness slider (RESEARCH_LOG.md section 72). Inference only, no training.

Takes a short clip, drops it to half its frame rate (every second frame, the way animation is often drawn "on twos"), and fills the missing frames with our AMT-S fine-tune: x2 (one new frame between each pair) and x4
(recursively). The result is written as H.264 videos. The SHARPNESS SLIDER moves the network weights between two evaluated models: alpha 0 = the perceptual-term fine-tune (smoother), alpha 1 = the model with the
adversarial term added (sharper by the edge metrics; people were mixed, section 71); intermediate values are weight interpolation (both models start from the same published weights), NOT separately evaluated.
Large motion: each frame pair is also run at half size and the two are blended per pixel with a motion map (section 70, parameters t0 = 12, w = 8).
The clip is real animation (Sakuga mirror, coursework only): the outputs must not be published. For the x2 case the dropped frames are known, so the script reports PSNR of the new frames against the real ones.

usage: python -I scripts/demo_interpolate.py --video CLIP.mp4 --amt_dir models/AMT --smooth runs/AMT-S_lpips_m1_lr4e-5_30k/last.pth --sharp runs/AMT-S_gan_a003/last.pth --out DIR [--frames 97] [--alphas 0,0.25,0.5,0.75,1]
"""
import argparse
import os
import sys

import cv2
import imageio
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "diagnostics"))
from external_baselines import load_amt  # noqa: E402

T0, W = 12.0, 8.0


def read_frames(path, start, n):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    for _ in range(n):
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    fps = cap.get(cv2.CAP_PROP_FPS)
    return out, fps


def find_segment(path, n, cut=22.0):
    """First start frame such that n consecutive frames contain no scene cut (mean abs difference of 160x90 grey frames above `cut`)."""
    cap = cv2.VideoCapture(path)
    prev, diffs = None, []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        diffs.append(0.0 if prev is None else float(np.abs(g - prev).mean()))
        prev = g
    d = np.array(diffs)
    for s in range(0, len(d) - n):
        if d[s + 1:s + n].max() < cut and d[s + 1:s + n].mean() > 2.0:  # no cut and some motion
            return s
    return 0


def write(path, frames, fps):
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=1, pixelformat="yuv420p")
    for f in frames:
        w.append_data(f)
    w.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--smooth", required=True)
    p.add_argument("--sharp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=97, help="number of real frames used (odd, so the dropped frames are the in-betweens)")
    p.add_argument("--start", type=int, default=-1, help="first frame; -1 = first cut-free window with motion")
    p.add_argument("--alphas", default="0,0.25,0.5,0.75,1")
    a = p.parse_args()
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    sm = torch.load(a.smooth, map_location="cpu", weights_only=True)
    sh = torch.load(a.sharp, map_location="cpu", weights_only=True)
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    start = find_segment(a.video, a.frames) if a.start < 0 else a.start
    real, fps = read_frames(a.video, start, a.frames)
    print(f"clip {os.path.basename(a.video)}: frames {start}..{start + len(real) - 1} at {fps:.1f} fps ({real[0].shape[1]}x{real[0].shape[0]})")
    os.makedirs(a.out, exist_ok=True)
    half = real[::2]  # the "input": half the frames
    write(os.path.join(a.out, "real_full_rate.mp4"), real, fps)
    write(os.path.join(a.out, "input_half_rate.mp4"), half, fps / 2)

    def mid(x0, x1):
        t0, t1 = (torch.from_numpy(x).permute(2, 0, 1).float()[None].to(dev) / 255.0 for x in (x0, x1))
        with torch.no_grad():
            p1 = InputPadder(t0.shape, 16)
            a0, a1 = p1.pad(t0, t1)
            o = model(a0, a1, emb, scale_factor=1.0, eval=False)
            pr1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
            mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
            p5 = InputPadder(t0.shape, 32)
            b0, b1 = p5.pad(t0, t1)
            pr5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
        k = int(6 * 8) | 1
        mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev)
        m = ((mag - T0) / W).clamp(0, 1)[None, None]
        out = ((1 - m) * pr1 + m * pr5)[0].permute(1, 2, 0).cpu().numpy()
        return (out * 255 + 0.5).clip(0, 255).astype(np.uint8)

    def upsample(frames):
        out = []
        for i in range(len(frames) - 1):
            out += [frames[i], mid(frames[i], frames[i + 1])]
        return out + [frames[-1]]

    for al in [float(x) for x in a.alphas.split(",")]:
        sd = {k: ((1 - al) * sm[k].float() + al * sh[k].float()).to(sm[k].dtype) if sm[k].is_floating_point() else sm[k] for k in sm}
        model.load_state_dict(sd)
        model.eval()
        x2 = upsample(half)  # 2 * len(half) - 1 frames, aligned with real[0 .. 2 * (len(half) - 1)]
        n = min(len(x2), len(real))
        ps = [10 * np.log10(255.0 ** 2 / np.mean((x2[i].astype(np.float64) - real[i].astype(np.float64)) ** 2)) for i in range(1, n, 2)]  # only the new (odd) frames
        print(f"alpha {al}: x2 new frames PSNR vs the real dropped frames {np.mean(ps):.2f} dB (n = {len(ps)})", flush=True)
        write(os.path.join(a.out, f"x2_alpha{al:g}.mp4"), x2, fps)
        x4 = upsample(x2)
        write(os.path.join(a.out, f"x4_alpha{al:g}.mp4"), x4, fps * 2)
    # for the comparison: the plain average of neighbours (what a naive frame doubler does)
    avg = []
    for i in range(len(half) - 1):
        avg += [half[i], ((half[i].astype(np.float32) + half[i + 1].astype(np.float32)) / 2).astype(np.uint8)]
    avg += [half[-1]]
    n = min(len(avg), len(real))
    ps = [10 * np.log10(255.0 ** 2 / np.mean((avg[i].astype(np.float64) - real[i].astype(np.float64)) ** 2)) for i in range(1, n, 2)]
    print(f"frame average (naive doubler): new frames PSNR {np.mean(ps):.2f} dB")
    write(os.path.join(a.out, "x2_frame_average.mp4"), avg, fps)
    print("written to", a.out)


if __name__ == "__main__":
    main()
