"""Build frame triplets from the extracted Sakuga videos (RESEARCH_LOG.md sections 45-46).

Per scene (rows of the filtered metadata slice): decode the scene's frames, split at scene cuts (large frame difference), DROP near-duplicate frames (a drawing held for two
or more video frames is kept once), then cut triplets from three consecutive DISTINCT drawings. Triplets whose endpoints barely differ (static) or differ hugely (cut) are
rejected. Frames are stored as JPEG (quality 95) at their native height (480). The split is by SOURCE VIDEO (hash of the post id), because the official splits are by scene
and the same video occurs in train, validation and test scenes; splitting by video prevents leakage of characters and style.

usage: python -I scripts/sakuga_build_triplets.py VIDEO_DIR SLICE_PARQUET OUT_DIR [--per_scene 10] [--workers 8]
"""
import argparse
import csv
import hashlib
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

CUT = 40.0       # mean abs gray difference (0-255, half resolution) between consecutive frames above which a scene cut is assumed
DUP = 1.5        # below this the frame counts as a held duplicate of the last kept drawing
END_MIN, END_MAX = 4.0, 45.0  # allowed mean abs difference between the two endpoint drawings of a triplet
MAX_FRAMES = 150


def ts(s):
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def split_of(post):
    v = int(hashlib.md5(str(post).encode()).hexdigest(), 16) % 100
    return "test" if v < 8 else ("val" if v < 12 else "train")


def small(fr):
    g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32)


def process(job):
    vdir, out, post, scenes, per_scene = job
    path = next((os.path.join(vdir, f) for f in os.listdir(vdir) if f.split(".")[0] == post and f.endswith((".mp4", ".webm"))), None)
    if path is None:
        return []
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    rng = np.random.RandomState(int(post) % 2**31)
    rows = []
    for sid, a, b in scenes:
        s0, s1 = int(round(ts(a) * fps)), int(round(ts(b) * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, s0)
        segs, cur, last_raw, last_kept = [], [], None, None
        for _ in range(min(max(s1 - s0, 3), MAX_FRAMES)):
            ok, fr = cap.read()
            if not ok:
                break
            if fr.shape[0] < 480:
                break
            if fr.shape[0] != 480:
                fr = cv2.resize(fr, (int(round(fr.shape[1] * 480 / fr.shape[0])), 480), interpolation=cv2.INTER_AREA)
            g = small(fr)
            if last_raw is not None and np.abs(g - last_raw).mean() > CUT:
                if len(cur) >= 3:
                    segs.append(cur)
                cur, last_kept = [], None
            last_raw = g
            if last_kept is None or np.abs(g - last_kept).mean() >= DUP:
                cur.append((fr, g))
                last_kept = g
        if len(cur) >= 3:
            segs.append(cur)
        cands = []
        for seg in segs:
            for i in range(0, len(seg) - 2, 3):
                e = float(np.abs(seg[i][1] - seg[i + 2][1]).mean())
                if END_MIN <= e <= END_MAX:
                    cands.append((seg[i][0], seg[i + 1][0], seg[i + 2][0], e))
        if not cands:
            continue
        pick = rng.permutation(len(cands))[:per_scene]
        for k, ci in enumerate(pick):
            f1, f2, f3, e = cands[ci]
            name = f"{post}_{sid}_{k}"
            d = os.path.join(out, "triplets", name)
            os.makedirs(d, exist_ok=True)
            for j, fr in enumerate((f1, f2, f3), 1):
                cv2.imwrite(os.path.join(d, f"frame{j}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            rows.append((name, post, sid, split_of(post), fr.shape[1], round(e, 2)))
    cap.release()
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos")
    p.add_argument("slice")
    p.add_argument("out")
    p.add_argument("--per_scene", type=int, default=10)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    df = pd.read_parquet(a.slice)
    for c in ("aesthetic_score", "dynamic_score", "text_prob", "height", "fps", "frame_number"):
        df[c] = df[c].astype(float)
    g = df[(df.rating == "general") & (df.height >= 480) & df.fps.between(23, 30) & (df.text_prob < 0.1) & (df.dynamic_score >= 0.3) & (df.aesthetic_score >= 0.5) & (df.frame_number >= 12)]
    jobs = [(a.videos, a.out, post, [(r.identifier.split(":")[1], r.scene_start_time, r.scene_end_time) for r in grp.itertuples()], a.per_scene) for post, grp in g.groupby("post")]
    print(f"{len(g)} scenes in {len(jobs)} videos", flush=True)
    os.makedirs(os.path.join(a.out, "triplets"), exist_ok=True)
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2), 1):
            rows += r
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} videos, {len(rows)} triplets", flush=True)
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["triplet", "post", "scene", "split", "width", "endpoint_diff"])
        w.writerows(rows)
    sp = pd.Series([r[3] for r in rows]).value_counts().to_dict()
    print(f"{len(rows)} triplets from {len({r[1] for r in rows})} videos; by split: {sp}")


if __name__ == "__main__":
    main()
