"""Write the x2 triplets of a video clip as folders NAME/frame{1,2,3}.png (RESEARCH_LOG.md section 89: video demo of the compositing pipeline).
Same window as the presentation demo (`demo_interpolate.py`: first cut-free window with motion, 97 frames); triplet k = real frames (2k, 2k+1, 2k+2),
the middle one is the dropped frame. Writes names.json (in order) and levels.json (all level 0; levels are not used for the clip).
usage: python -I scripts/diagnostics/clip_triplets.py --video ../sakuga_data/videos/111170.mp4 --out ../diag_e92/clip [--frames 97]"""
import argparse, json, os, sys
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from demo_interpolate import find_segment, read_frames
p = argparse.ArgumentParser(); p.add_argument("--video", required=True); p.add_argument("--out", required=True); p.add_argument("--frames", type=int, default=97)
a = p.parse_args()
s = find_segment(a.video, a.frames)
fr, fps = read_frames(a.video, s, a.frames)
h, w = fr[0].shape[:2]
if w / h < 1.6:  # centre-crop to 16:10 so ToonCrafter's 512x320 crop needs no padding
    hh = int(round(w / 1.6)); y0 = (h - hh) // 2; fr = [f[y0:y0 + hh] for f in fr]
names = []
for k in range((len(fr) - 1) // 2):
    n = f"t{k:03d}"; d = os.path.join(a.out, "triplets", n); os.makedirs(d, exist_ok=True)
    for j in range(3):
        cv2.imwrite(os.path.join(d, f"frame{j + 1}.png"), cv2.cvtColor(fr[2 * k + j], cv2.COLOR_RGB2BGR))
    names.append(n)
json.dump(names, open(os.path.join(a.out, "names.json"), "w")); json.dump({n: 0 for n in names}, open(os.path.join(a.out, "levels.json"), "w"))
print(f"start {s}, {len(fr)} frames at {fps} fps, {fr[0].shape[1]}x{fr[0].shape[0]}, {len(names)} triplets")
