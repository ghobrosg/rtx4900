"""Version 3 of the blind rating page (RESEARCH_LOG.md section 75). Same design as version 2 (section 71); the FINAL pipeline is now the AMT-S fine-tuned with 512 px crops plus the spatially adaptive half-size blend (no adversarial term), and the visible-difference group is chosen with that model (scale 1) as the proxy.

Version 2 notes (still valid): Outputs go OUTSIDE the repository (the frames are copyrighted).

Changes from version 1 (section 61), decided after the first rater (a team member) reported that most pairs looked identical:
 - the compared models are the published AMT-S, the headline LPIPS fine-tune and the FINAL pipeline (AMT-S + adversarial 0.03 term + spatially adaptive half-size blend of section 70);
 - pairs are drawn from two groups, reported separately: group H = the test triplets where the metrics predict a visible difference (largest DISTS gap, published minus final; for the
   headline comparison the largest gap headline minus final) and group R = seeded random test triplets;
 - "no difference" is stated to be a normal answer; crops are centred on the annotated motion region (192x108 px, shown 3x); catch trials as before (real frame vs a blurred copy).
Pair types: final_vs_published_H, final_vs_published_R, final_vs_headline_H, final_vs_headline_R, catch. Model identities hidden, left/right randomised per rater.

usage: python -I scripts/human_check/make_rating_page_v2.py ATD12K_DATA OUT_DIR --amt_dir models/AMT --headline CKPT --final CKPT --eval_csv ../diag_eval3/eval_atd_S.csv [--per_rater 30]
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "diagnostics"))
import make_rating_page as v1  # noqa: E402
from atd12k_check import load_rgb  # noqa: E402
from external_baselines import load_amt  # noqa: E402

CW, CH = v1.CW, v1.CH
T0, W = 24.0, 8.0  # blend parameters chosen on validation for the crop-512 model (section 75, diag_e75_crop512)
NOTE = "If you really cannot tell, choose <i>no difference</i>. There are no right answers; it takes about five minutes."
NOTE2 = ("Many pairs will look almost identical, and <i>no difference</i> is a perfectly normal answer; please do not guess when you see nothing. "
         "There are no right answers; it takes about five minutes.")


def final_pred(model, emb, padder_cls, i0, i1, dev):
    with torch.no_grad():
        p1 = padder_cls(i0.shape, 16)
        a0, a1 = p1.pad(i0, i1)
        o = model(a0, a1, emb, scale_factor=1.0, eval=False)
        pr1 = p1.unpad(o["imgt_pred"]).clamp(0, 1)
        mag = p1.unpad(o["flow0_pred"][0].norm(dim=2).mean(1)[:, None])[0, 0]
        p5 = padder_cls(i0.shape, 32)
        b0, b1 = p5.pad(i0, i1)
        pr5 = p5.unpad(model(b0, b1, emb, scale_factor=0.5, eval=True)["imgt_pred"]).clamp(0, 1)
    k = int(6 * 8) | 1
    mag = torch.from_numpy(cv2.GaussianBlur(mag.cpu().numpy(), (k, k), 8)).to(dev)
    m = ((mag - T0) / W).clamp(0, 1)[None, None]
    return (1 - m) * pr1 + m * pr5


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data")
    p.add_argument("out")
    p.add_argument("--amt_dir", required=True)
    p.add_argument("--headline", required=True)
    p.add_argument("--final", required=True)
    p.add_argument("--eval_csv", required=True, help="per-triplet CSV of eval_models.py with columns published|dists, head_s0|dists and <proxy>|dists")
    p.add_argument("--proxy", default="crop512", help="model name in the CSV used to choose the visible-difference pairs (the final model at scale 1)")
    p.add_argument("--per_rater", type=int, default=30)
    p.add_argument("--seed", type=int, default=2)
    a = p.parse_args()
    dev = torch.device("cuda")
    amt_dir = os.path.abspath(a.amt_dir)
    model = load_amt(amt_dir, "S", dev)
    zs = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sys.path.insert(0, amt_dir)
    from utils.utils import InputPadder
    base = os.path.join(a.data, "datasets")
    rows = {r["triplet"]: r for r in csv.DictReader(open(a.eval_csv))}
    names = sorted(rows)
    gap_pub = {n: float(rows[n]["published|dists"]) - float(rows[n][f"{a.proxy}|dists"]) for n in names}
    gap_head = {n: float(rows[n]["head_s0|dists"]) - float(rows[n][f"{a.proxy}|dists"]) for n in names}
    rng = np.random.RandomState(a.seed)
    H_pub = sorted(names, key=lambda n: -gap_pub[n])[:24]
    rest = [n for n in names if n not in H_pub]
    R_pub = [str(x) for x in rng.choice(rest, 24, replace=False)]
    rest = [n for n in rest if n not in R_pub]
    H_head = [n for n in sorted(rest, key=lambda n: -gap_head[n])[:16]]
    rest = [n for n in rest if n not in H_head]
    R_head = [str(x) for x in rng.choice(rest, 16, replace=False)]
    rest = [n for n in rest if n not in R_head]
    catch = [str(x) for x in rng.choice(rest, 4, replace=False)]
    sel = H_pub + R_pub + H_head + R_head + catch
    os.makedirs(os.path.join(a.out, "img"), exist_ok=True)
    emb = torch.tensor(0.5).float().view(1, 1, 1, 1).to(dev)
    preds = {"published": {}, "headline": {}, "final": {}}
    gts, rois = {}, {}
    for n in sel:
        ann = json.load(open(os.path.join(base, "test_2k_annotations", n, n + ".json")))
        r = ann["motion_RoI"]
        rois[n] = (r["x"] / 2 + r["width"] / 4, r["y"] / 2 + r["height"] / 4)
        gts[n] = load_rgb(os.path.join(base, "test_2k_540p", n, "frame2.png")).permute(1, 2, 0).numpy()
    for mname, sd in (("published", zs), ("headline", torch.load(a.headline, map_location="cpu", weights_only=True)), ("final", torch.load(a.final, map_location="cpu", weights_only=True))):
        model.load_state_dict(sd)
        model.eval()
        for n in sel:
            i0, i1 = (load_rgb(os.path.join(base, "test_2k_540p", n, f"frame{k}.png"))[None].to(dev) for k in (1, 3))
            if mname == "final":
                out = final_pred(model, emb, InputPadder, i0, i1, dev)
            else:
                padder = InputPadder(i0.shape, 16)
                a0, a1 = padder.pad(i0, i1)
                with torch.no_grad():
                    out = padder.unpad(model(a0, a1, emb, scale_factor=1.0, eval=True)["imgt_pred"]).clamp(0, 1)
            preds[mname][n] = out[0].permute(1, 2, 0).cpu().numpy()
    pairs = []

    def add(pid, ptype, n, xm, ym, xf, yf, reff):
        pairs.append(dict(id=pid, type=ptype, triplet=n, x_model=xm, y_model=ym, x=xf, y=yf, ref=reff))

    for n in sel:
        cx, cy = rois[n]
        t = n.replace("/", "_")
        for k, arr in (("ref", gts[n]), ("pub", preds["published"][n]), ("head", preds["headline"][n]), ("final", preds["final"][n])):
            v1.save(os.path.join(a.out, "img", f"{t}_{k}.png"), v1.crop(arr, cx, cy))
        v1.save(os.path.join(a.out, "img", f"{t}_blur.png"), cv2.GaussianBlur(v1.crop(gts[n], cx, cy), (0, 0), 2.5))
    for group, ptype, other, oname in ((H_pub, "final_vs_published_H", "pub", "published"), (R_pub, "final_vs_published_R", "pub", "published"),
                                       (H_head, "final_vs_headline_H", "head", "headline"), (R_head, "final_vs_headline_R", "head", "headline")):
        for n in group:
            t = n.replace("/", "_")
            add(f"{ptype}_{t}", ptype, n, "final", oname, f"img/{t}_final.png", f"img/{t}_{other}.png", f"img/{t}_ref.png")
    for n in catch:
        t = n.replace("/", "_")
        add(f"catch_{t}", "catch", n, "real", "blurred", f"img/{t}_ref.png", f"img/{t}_blur.png", f"img/{t}_ref.png")
    page = v1.PAGE.replace(NOTE, NOTE2)
    assert NOTE2 in page
    meta = dict(pairs=pairs, per_rater=a.per_rater, seed=a.seed, models=dict(headline=a.headline, final=a.final, blend=[T0, W]),
                groups=dict(H_pub=H_pub, R_pub=R_pub, H_head=H_head, R_head=R_head, catch=catch))
    open(os.path.join(a.out, "index.html"), "w", encoding="utf-8").write(page.replace("__PAIRS__", json.dumps(meta)))
    json.dump(meta, open(os.path.join(a.out, "pairs.json"), "w"), indent=1)
    print(f"wrote {len(pairs)} pairs (24 H + 24 R final-vs-published, 16 H + 16 R final-vs-headline, 4 catch) to {a.out}/index.html; each rater sees {a.per_rater}")


if __name__ == "__main__":
    main()
