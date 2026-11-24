"""Triplets with the animator's sketch of the middle drawing, from the Anita dataset (RESEARCH_LOG.md section 92). Runs in the project venv.

Rule (pre-registered): within a scene, three consecutive entries of the sorted colour list whose middle drawing has its sketch (same file name);
transparent backgrounds composited on white; frames scaled to 540 px high; aspect >= 1.6; the middle frame differs from both neighbours (mean absolute
difference > 1/255). Draw N triplets with numpy RandomState(seed), at most 3 per scene. Writes OUT/triplets/NAME/frame{1,2,3}.png and sketch.png
(540 px high, same geometry), OUT/names_anita.json and OUT/sources_anita.json (scene, file names, licence-relevant work name).
usage: python -I scripts/diagnostics/anita_triplets.py ../external_dl/anita/data --out ../diag_e95
"""
import argparse
import json
import os

import cv2
import numpy as np


def read_white(path, height=540):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        a = im[..., 3:].astype(np.float32) / 255.0
        im = (im[..., :3].astype(np.float32) * a + 255.0 * (1 - a) + 0.5).astype(np.uint8)
    if im.shape[0] != height:
        im = cv2.resize(im, (int(round(im.shape[1] * height / im.shape[0])), height), interpolation=cv2.INTER_AREA)
    return im


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=90)
    p.add_argument("--per_scene", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261123)
    a = p.parse_args()
    cand = []
    for work in sorted(os.listdir(a.root)):
        co, sk = os.path.join(a.root, work, "color"), os.path.join(a.root, work, "sketch")
        if not (os.path.isdir(co) and os.path.isdir(sk)):
            continue
        for scene in sorted(set(os.listdir(co)) & set(os.listdir(sk))):
            cl = sorted(os.listdir(os.path.join(co, scene)))
            sks = set(os.listdir(os.path.join(sk, scene)))
            for i in range(1, len(cl) - 1):
                if cl[i] in sks:
                    cand.append((work, scene, cl[i - 1], cl[i], cl[i + 1]))
    print(f"{len(cand)} candidate triplets (sketch of the middle drawing present)")
    rng = np.random.RandomState(a.seed)
    order = rng.permutation(len(cand))
    per, names, src = {}, [], {}
    os.makedirs(os.path.join(a.out, "triplets"), exist_ok=True)
    rejected = {"aspect": 0, "held": 0, "size": 0}
    for k in order:
        if len(names) == a.n:
            break
        work, scene, f0, f1, f2 = cand[k]
        if per.get((work, scene), 0) >= a.per_scene:
            continue
        fr = [read_white(os.path.join(a.root, work, "color", scene, f)) for f in (f0, f1, f2)]
        if len({x.shape for x in fr}) > 1:
            rejected["size"] += 1; continue
        if fr[0].shape[1] / fr[0].shape[0] < 1.6:
            rejected["aspect"] += 1; continue
        d = lambda x, y: float(np.abs(x.astype(np.int16) - y.astype(np.int16)).mean())
        if min(d(fr[1], fr[0]), d(fr[1], fr[2])) <= 1.0:
            rejected["held"] += 1; continue
        s = read_white(os.path.join(a.root, work, "sketch", scene, f1))
        if s.shape != fr[1].shape:
            s = cv2.resize(s, (fr[1].shape[1], fr[1].shape[0]), interpolation=cv2.INTER_AREA)
        n = f"{work}_{scene}_{os.path.splitext(f1)[0]}"
        dd = os.path.join(a.out, "triplets", n)
        os.makedirs(dd, exist_ok=True)
        for j, x in enumerate(fr):
            cv2.imwrite(os.path.join(dd, f"frame{j + 1}.png"), x)
        cv2.imwrite(os.path.join(dd, "sketch.png"), s)
        names.append(n); src[n] = dict(work=work, scene=scene, frames=[f0, f1, f2])
        per[(work, scene)] = per.get((work, scene), 0) + 1
    json.dump(names, open(os.path.join(a.out, "names_anita.json"), "w"), indent=1)
    json.dump(src, open(os.path.join(a.out, "sources_anita.json"), "w"), indent=1)
    works = {}
    for n in names:
        works[src[n]["work"]] = works.get(src[n]["work"], 0) + 1
    print(f"drew {len(names)} triplets; rejected while drawing: {rejected}; per work: {works}")


if __name__ == "__main__":
    main()
