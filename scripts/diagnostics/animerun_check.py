"""Zero-shot evaluation on AnimeRun test scenes (RESEARCH_LOG.md section 20). No training.

usage: python -I scripts/diagnostics/animerun_check.py {flow,interp,oracle} ANIMERUN_TEST_DIR [--runs runs] [--n 300] [--out OUT_DIR]
  ANIMERUN_TEST_DIR = .../AnimeRun_v2/test containing Frame_Anime/<scene>/original, contour/<scene>, Flow/<scene>/{forward,backward}.

Modalities: "colour" (Frame_Anime/<scene>/original) and "contour" (line-art frames). Frames: 8- or 16-bit PNG, alpha (fully opaque) ignored.
Flow files are named by their source frame: forward/<k>.flo maps frame k to k+1 (verified with a warp test, section 19).

flow  : endpoint error of SEA-RAFT variants against the ground-truth forward flow, on up to --n evenly spaced pairs per modality, at native size.
interp: PSNR / SSIM / LPIPS of interpolation methods on up to --n evenly spaced consecutive triplets (t, t+1, t+2; target t+1) per modality,
        with paired bootstrap CIs and a per-film breakdown. Per-triplet values are written to OUT_DIR/interp_per_triplet.csv.
oracle: per-block best-of-two-models PSNR (non-causal upper bound for a spatial selector) between the image-only A and flow-guided models, on the same
        triplets, with same-run best-vs-last controls; block sizes 8/16/32/64 and the whole image (cf. RESEARCH_LOG.md section 14).
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "inference"))
from models.frame_interp.metrics import psnr, ssim  # noqa: E402
from models.frame_interp.searaft import estimate_flow, load_searaft  # noqa: E402
from models.frame_interp.splatting import midpoint_images  # noqa: E402

HF_TSKH, HF_SPRING = "MemorySlices/Tartan-C-T-TSKH432x960-M", "MemorySlices/Tartan-C-T-TSKH-spring540x960-M"
SINTEL_M, SPRING_M = "config/eval/sintel-M.json", "config/eval/spring-M.json"
MODS = ("colour", "contour")


def prefix(scene):
    return "Image" if scene.startswith("agent") else ""


def film(scene):
    return scene.split("_")[0]


def frames_of(root, scene):
    return sorted(int(f.split(".")[0].replace("Image", "")) for f in os.listdir(os.path.join(root, "Frame_Anime", scene, "original")))


def load_img(root, scene, mod, k):
    p = (os.path.join(root, "Frame_Anime", scene, "original") if mod == "colour" else os.path.join(root, "contour", scene))
    a = cv2.imread(os.path.join(p, f"{prefix(scene)}{k:04d}.png"), cv2.IMREAD_UNCHANGED)
    a = a[..., :3].astype(np.float32) / (65535.0 if a.dtype == np.uint16 else 255.0)
    return torch.from_numpy(cv2.cvtColor(a, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def read_flo(path):
    with open(path, "rb") as f:
        assert np.fromfile(f, np.float32, 1)[0] == 202021.25, "bad .flo magic"
        w, h = np.fromfile(f, np.int32, 2)
        return np.fromfile(f, np.float32, w * h * 2).reshape(h, w, 2)


def sample(items, n):
    idx = np.linspace(0, len(items) - 1, min(n, len(items))).round().astype(int)
    return [items[i] for i in idx]


def raft_variants(runs):
    v = {
        "TSKH432-M original, s0": dict(cfg=SINTEL_M, hf=HF_TSKH, scale=0),
        "Model C SEA-RAFT (tuned), s0": dict(cfg=SINTEL_M, hf=HF_TSKH, scale=0, ckpt=os.path.join(runs, "C_tskh432", "raft_best.pth")),
        "spring540-M, s1 (our pipeline)": dict(cfg=SPRING_M, hf=HF_SPRING, scale=1),
        "spring540-M, s0": dict(cfg=SPRING_M, hf=HF_SPRING, scale=0),
    }
    for nm in ("B_atd_all", "B_atd_enc", "B_atd_heads"):  # SEA-RAFTs tuned in the animation stage (section 26), when they exist
        ck = os.path.join(runs, nm, "raft_best.pth")
        if os.path.exists(ck):
            v[f"{nm} SEA-RAFT (tuned on ATD), s0"] = dict(cfg=SINTEL_M, hf=HF_TSKH, scale=0, ckpt=ck)
    return v


def run_flow(a, dev):
    pairs = [(s, k) for s in sorted(os.listdir(os.path.join(a.root, "Flow"))) for k in frames_of(a.root, s)[:-1]]
    pairs = sample(pairs, a.n)
    print(f"{len(pairs)} evenly spaced forward pairs (of all test pairs)\n")
    out = {}
    for name, kw in raft_variants(a.runs).items():
        raft = load_searaft(dev, cfg=kw["cfg"], hf_id=kw["hf"], ckpt=kw.get("ckpt"), scale=kw["scale"])
        for mod in MODS:
            rows = []
            for s, k in pairs:
                i0, i1 = (load_img(a.root, s, mod, j)[None].to(dev) for j in (k, k + 1))
                with torch.no_grad():
                    f = estimate_flow(raft, i0, i1)[0].cpu()
                gt = torch.from_numpy(read_flo(os.path.join(a.root, "Flow", s, "forward", f"{prefix(s)}{k:04d}.flo"))).permute(2, 0, 1)
                e = (f - gt).norm(dim=0).flatten().numpy()
                rows.append((film(s), e.mean(), (e > 1).mean() * 100, (e > 3).mean() * 100))
            out[(name, mod)] = rows
            r = np.array([x[1:] for x in rows])
            per = {fm: np.mean([x[1] for x in rows if x[0] == fm]) for fm in ("agent", "cami", "sprite")}
            print(f"{name:34s} {mod:8s} EPE {r[:, 0].mean():6.3f} px | >1px {r[:, 1].mean():5.1f}% >3px {r[:, 2].mean():5.1f}% | by film "
                  + " ".join(f"{fm} {v:.2f}" for fm, v in per.items()), flush=True)
        del raft
        torch.cuda.empty_cache()
    gts = []
    for s, k in pairs:
        gts.append(np.linalg.norm(read_flo(os.path.join(a.root, "Flow", s, "forward", f"{prefix(s)}{k:04d}.flo")), axis=2).mean())
    print(f"\nmean ground-truth motion magnitude over these pairs: {np.mean(gts):.2f} px")


def boot(d, rng, n=2000):
    idx = rng.randint(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def run_interp(a, dev):
    import lpips
    from common import Interpolator
    triplets = [(s, k) for s in sorted(os.listdir(os.path.join(a.root, "Flow"))) for k in frames_of(a.root, s)[:-2]]
    triplets = sample(triplets, a.n)
    print(f"{len(triplets)} evenly spaced consecutive triplets per modality\n")
    lp = lpips.LPIPS(net="alex", verbose=False).to(dev).eval()
    wanted = ("TSKH432-M original, s0", "spring540-M, s1 (our pipeline)")  # flow sources of the two training-free warp blends
    variants = raft_variants(a.runs)
    rafts = {n: load_searaft(dev, cfg=variants[n]["cfg"], hf_id=variants[n]["hf"], scale=variants[n]["scale"]) for n in wanted}
    gens = {"A": os.path.join(a.runs, "A", "best.pth"), "B_flow20_aug (spring flow)": os.path.join(a.runs, "B_flow20_aug", "best.pth"),
            "Control (TSKH432-M frozen)": os.path.join(a.runs, "C_control_tskh432", "best.pth"),
            "Model C (TSKH432-M tuned)": os.path.join(a.runs, "C_tskh432", "best.pth")}
    interps = {n: Interpolator(p, dev) for n, p in gens.items()}
    methods = ["Average", "Warp blend TSKH432-M", "Warp blend spring540-M", *gens]
    res = {m: {md: {"psnr": [], "ssim": [], "lpips": []} for md in MODS} for m in methods}
    meta = {md: [] for md in MODS}
    for md in MODS:
        for s, k in triplets:
            i0, gt, i1 = (load_img(a.root, s, md, j)[None].to(dev) for j in (k, k + 1, k + 2))
            preds = {"Average": 0.5 * (i0 + i1)}
            with torch.no_grad():
                for nm, key in (("Warp blend TSKH432-M", "TSKH432-M original, s0"), ("Warp blend spring540-M", "spring540-M, s1 (our pipeline)")):
                    f01, f10 = estimate_flow(rafts[key], i0, i1), estimate_flow(rafts[key], i1, i0)
                    w0, w1 = midpoint_images(i0, i1, f01, f10)
                    preds[nm] = (0.5 * (w0 + w1)).clamp(0, 1)
                for nm, it in interps.items():
                    preds[nm] = it(i0, i1)
                for nm, p in preds.items():
                    res[nm][md]["psnr"].append(psnr(p, gt, reduce=False).item())
                    res[nm][md]["ssim"].append(ssim(p, gt, reduce=False).item())
                    res[nm][md]["lpips"].append(lp(p * 2 - 1, gt * 2 - 1).item())
            meta[md].append((s, k))
    out_dir = a.out
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "interp_per_triplet.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["modality", "scene", "frame"] + [f"{m}|{q}" for m in methods for q in ("psnr", "ssim", "lpips")])
        for md in MODS:
            for i, (s, k) in enumerate(meta[md]):
                w.writerow([md, s, k] + [res[m][md][q][i] for m in methods for q in ("psnr", "ssim", "lpips")])
    rng = np.random.RandomState(0)
    for md in MODS:
        print(f"\n===== {md}: mean over triplets")
        print(f"{'method':30s} {'PSNR':>7s} {'SSIM':>7s} {'LPIPS':>7s} | PSNR by film: agent / cami / sprite")
        fl = np.array([film(s) for s, _ in meta[md]])
        for m in methods:
            p = np.array(res[m][md]["psnr"])
            print(f"{m:30s} {p.mean():7.3f} {np.mean(res[m][md]['ssim']):7.4f} {np.mean(res[m][md]['lpips']):7.4f} | "
                  + " / ".join(f"{p[fl == fm].mean():.2f}" for fm in ("agent", "cami", "sprite")))
        print("paired differences (first minus second; PSNR dB / LPIPS, 95% bootstrap CI over triplets, win = first better):")
        for x, y in [("Model C (TSKH432-M tuned)", "Warp blend TSKH432-M"), ("Model C (TSKH432-M tuned)", "Warp blend spring540-M"),
                     ("Model C (TSKH432-M tuned)", "A"), ("Model C (TSKH432-M tuned)", "Control (TSKH432-M frozen)"),
                     ("B_flow20_aug (spring flow)", "Model C (TSKH432-M tuned)"), ("B_flow20_aug (spring flow)", "A")]:
            dp = np.array(res[x][md]["psnr"]) - np.array(res[y][md]["psnr"])
            dl = np.array(res[x][md]["lpips"]) - np.array(res[y][md]["lpips"])
            lo, hi = boot(dp, rng)
            llo, lhi = boot(dl, rng)
            print(f"  {x} - {y}: PSNR {dp.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] win {100 * (dp > 0).mean():.0f}% | LPIPS {dl.mean():+.4f} [{llo:+.4f}, {lhi:+.4f}]")


def run_oracle(a, dev):
    import torch.nn.functional as F
    from common import Interpolator
    triplets = sample([(s, k) for s in sorted(os.listdir(os.path.join(a.root, "Flow"))) for k in frames_of(a.root, s)[:-2]], a.n)
    gens = {"A": "A/best.pth", "A_last": "A/last.pth", "aug": "B_flow20_aug/best.pth",
            "C": "C_tskh432/best.pth", "C_last": "C_tskh432/last.pth"}
    interps = {n: Interpolator(os.path.join(a.runs, p), dev) for n, p in gens.items()}
    pairs = [("C", "A"), ("aug", "A"), ("aug", "C"), ("C", "C_last"), ("A", "A_last")]
    gs = [8, 16, 32, 64, None]
    mse2psnr = lambda m: float(-10 * np.log10(max(float(m), 1e-10)))
    for md in MODS:
        single = {n: [] for n in gens}
        orc = {(pr, g): [] for pr in pairs for g in gs}
        for s, k in triplets:
            i0, gt, i1 = (load_img(a.root, s, md, j)[None].to(dev) for j in (k, k + 1, k + 2))
            with torch.no_grad():
                err = {n: ((it(i0, i1) - gt) ** 2).mean(1, keepdim=True) for n, it in interps.items()}
            H, W = err["A"].shape[-2:]
            err = {n: e[..., : H // 64 * 64, : W // 64 * 64] for n, e in err.items()}  # same region for every number
            for n, e in err.items():
                single[n].append(mse2psnr(e.mean()))
            blk = lambda e, g: e.mean((2, 3), keepdim=True) if g is None else F.avg_pool2d(e, g)
            for pr in pairs:
                for g in gs:
                    orc[(pr, g)].append(mse2psnr(torch.minimum(blk(err[pr[0]], g), blk(err[pr[1]], g)).mean()))
        print(f"\n===== {md}: {len(triplets)} triplets; single-model mean PSNR " + ", ".join(f"{n} {np.mean(v):.3f}" for n, v in single.items()))
        print("oracle headroom over the better single model (dB); controls = same run, best vs last checkpoint")
        print(f"{'pair':16s} " + " ".join(f"{('image' if g is None else f'{g}x{g}'):>8s}" for g in gs))
        for pr in pairs:
            base = max(np.mean(single[pr[0]]), np.mean(single[pr[1]]))
            print(f"{pr[0] + ' / ' + pr[1]:16s} " + " ".join(f"{np.mean(orc[(pr, g)]) - base:+8.3f}" for g in gs))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("part", choices=["flow", "interp", "oracle"])
    p.add_argument("root")
    p.add_argument("--runs", default="runs")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", default="animerun_out")
    a = p.parse_args()
    dev = torch.device("cuda")
    {"flow": run_flow, "interp": run_interp, "oracle": run_oracle}[a.part](a, dev)


if __name__ == "__main__":
    main()
