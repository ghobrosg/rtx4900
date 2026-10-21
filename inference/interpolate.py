"""Predict middle frames (and frame-rate multiples) with a trained Model A, B or C checkpoint.

  # one pair -> middle frame + side-by-side strip (frame0 | predicted | frame1)
  python inference/interpolate.py --ckpt runs/B/best.pth --frames f0.png f1.png
  # folder of frames -> folder with a new frame between every pair (2x frame rate)
  python inference/interpolate.py --ckpt runs/B/best.pth --input_dir clip/
  # video -> video at 2x fps
  python inference/interpolate.py --ckpt runs/B/best.pth --video in.mp4
  # frame-rate multiplier: 2, 4, 8 or 16 (powers of two; each extra level re-applies the midpoint model to its own output)
  python inference/interpolate.py --ckpt runs/B/best.pth --video in.mp4 --multiplier 4

Results go to inference/results/interpolate_<timestamp>/ unless --out/--out_dir
is given.

The model type (A or B) is read from the checkpoint. Model B downloads the
SEA-RAFT weights from HuggingFace on first use. Runs on CUDA, Apple MPS or CPU.
"""
import argparse
import os
import time

import cv2
import torch
from tqdm import tqdm

from common import Interpolator, from_bgr, pick_device, read_image, run_dir, sync, to_bgr, write_image

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def between(interp, a, b, levels):
    """The 2**levels - 1 frames strictly between a and b, in time order: recursively the midpoint of the pair, then of each half."""
    if levels == 0:
        return
    m = interp(a[None], b[None])[0]
    yield from between(interp, a, m, levels - 1)
    yield m
    yield from between(interp, m, b, levels - 1)


def expanded(interp, frames, levels=1):
    """Yield f0, <2**levels - 1 new frames>, f1, <new frames>, f2, ... (frames: iterable of 3xHxW tensors).
    levels=1 is the original 2x behaviour."""
    prev = None
    for f in frames:
        f = f.to(interp.device)
        if prev is not None:
            yield from between(interp, prev, f, levels)
        yield f
        prev = f


def doubled(interp, frames):
    """Yield f0, mid(f0,f1), f1, mid(f1,f2), f2, ... (kept for compatibility)."""
    return expanded(interp, frames, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True, help="best.pth from train_generator.py")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--frames", nargs=2, metavar=("FRAME0", "FRAME1"))
    src.add_argument("--input_dir", help="folder of frames, sorted by filename")
    src.add_argument("--video")
    p.add_argument("--out", help="output image (--frames) or video (--video); default inference/results/...")
    p.add_argument("--out_dir", help="output folder (--input_dir); default inference/results/...")
    p.add_argument("--multiplier", type=int, default=2,
                   help="frame-rate multiplier: 2, 4, 8 or 16 (powers of two only). The model predicts the exact midpoint, so larger "
                        "multipliers feed generated frames back in and errors can accumulate; other multipliers (3, 5, 2.5...) need a "
                        "model that predicts arbitrary times, which is not implemented")
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--raft_scale", type=int, default=1,
                   help="SEA-RAFT upsamples input by 2**scale before flow; 1 suits Vimeo-sized "
                        "frames, use 0 or -1 for 720p/1080p to save memory")
    a = p.parse_args()

    if a.multiplier < 2 or a.multiplier & (a.multiplier - 1):
        p.error(f"--multiplier must be a power of two (2, 4, 8, 16); got {a.multiplier}. Other values need a time-conditioned model (not implemented).")
    levels = a.multiplier.bit_length() - 1
    dev = pick_device(a.device)
    interp = Interpolator(a.ckpt, dev, raft_scale=a.raft_scale)
    print(f"Model {interp.model_type} on {dev}")

    if a.frames:
        i0, i1 = (read_image(f).to(dev) for f in a.frames)
        if i0.shape != i1.shape:
            p.error(f"frames differ in size: {tuple(i0.shape)} vs {tuple(i1.shape)}")
        interp(i0[None], i1[None])  # warm-up, so the timing below excludes one-off setup
        sync(dev)
        t = time.perf_counter()
        mid = interp(i0[None], i1[None])[0]
        sync(dev)
        ms = (time.perf_counter() - t) * 1000
        if levels > 1:  # several new frames between the pair: write them all, in time order, plus a strip
            seq = [i0, *between(interp, i0, i1, levels), i1]
            d = os.path.dirname(os.path.abspath(a.out)) if a.out else run_dir("interpolate")
            for k, img in enumerate(seq):
                write_image(os.path.join(d, f"frame_{k:02d}.png"), img)
            gap = torch.ones(3, i0.shape[1], 8, device=dev)
            strip = seq[0]
            for img in seq[1:]:
                strip = torch.cat([strip, gap, img], 2)
            write_image(os.path.join(d, "strip.png"), strip)
            print(f"wrote {len(seq)} frames ({a.multiplier}x) and strip.png to {d}")
        elif a.out:
            write_image(a.out, mid)
            print(f"wrote {a.out} ({ms:.1f} ms)")
        else:
            d = run_dir("interpolate")
            write_image(os.path.join(d, "frame0.png"), i0)
            write_image(os.path.join(d, "predicted_middle.png"), mid)
            write_image(os.path.join(d, "frame1.png"), i1)
            gap = torch.ones(3, i0.shape[1], 8, device=dev)
            write_image(os.path.join(d, "side_by_side.png"), torch.cat([i0, gap, mid, gap, i1], 2))
            print(f"wrote results to {d} ({ms:.1f} ms)")

    elif a.input_dir:
        out_dir = a.out_dir or os.path.join(run_dir("interpolate"), "frames")
        names = sorted(n for n in os.listdir(a.input_dir) if n.lower().endswith(IMG_EXT))
        if len(names) < 2:
            p.error(f"need at least 2 images in {a.input_dir}")
        frames = (read_image(os.path.join(a.input_dir, n)) for n in names)
        total = (len(names) - 1) * a.multiplier + 1
        for k, img in enumerate(tqdm(expanded(interp, frames, levels), total=total)):
            write_image(os.path.join(out_dir, f"frame_{k:06d}.png"), img)
        print(f"wrote {total} frames to {out_dir}")

    else:
        out = a.out or os.path.join(run_dir("interpolate"),
                                    os.path.splitext(os.path.basename(a.video))[0] + f"_{a.multiplier}x.mp4")
        cap = cv2.VideoCapture(a.video)
        if not cap.isOpened():
            p.error(f"could not open video: {a.video}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), a.multiplier * fps, (W, H))

        def read():
            while True:
                ok, bgr = cap.read()
                if not ok:
                    return
                yield from_bgr(bgr)

        for img in tqdm(expanded(interp, read(), levels), total=n and (n - 1) * a.multiplier + 1):
            writer.write(to_bgr(img))
        cap.release()
        writer.release()
        print(f"wrote {out} at {a.multiplier * fps:g} fps ({a.multiplier}x)")


if __name__ == "__main__":
    main()
