"""Write MODELS.md: a registry of every checkpoint we trained or used, with its origin, size and SHA-256 (the weights themselves are not stored in git).

usage: python -I scripts/make_model_registry.py [--runs runs] [--out MODELS.md]
Re-run after new training runs finish. Descriptions come from the run-name rules below; a run whose name matches no rule is listed as "unclassified" so it cannot be missed.
"""
import argparse
import hashlib
import json
import os
import re

RULES = [
    (r"^AMT-S_freeze_(motion|rest)(_s\d)?$", "AMT-S with only the motion modules (feat_encoder, update2-4, decoder4) or only the rest trained (frozen-module study, sections 53 and 55)"),
    (r"^AMT-S_hard_(over|w|sak)$", "AMT-S + LPIPS with hard-case oversampling / loss weighting / Sakuga mixing (negative, section 50)"),
    (r"^AMT-S_lpips_m(05|1)(_30k|_s\d|_lr[0-9e-]+)?$", "AMT-S + LPIPS term: weight 0.5 / 1, learning-rate, length or seed variants of the loss study (sections 43, 47, 49)"),
    (r"^AMT-S_lpips_m1_lr4e-5_30k$", "AMT-S headline fine-tune: Charbonnier + ternary + LPIPS-VGG x1, lr 4e-5, 30,000 steps, seed 0 (RESEARCH_LOG sections 49 and 56); evaluated at last.pth"),
    (r"^AMT-S_head_s\d$", "AMT-S headline recipe, seeds 1 and 2 (section 56); evaluated at last.pth"),
    (r"^AMT-[LG]_head_s\d$", "AMT-L / AMT-G, headline recipe (lr 4e-5, 30,000 steps, LPIPS x1) (section 57); evaluated at last.pth"),
    (r"^AMT-[LG]_lpips_s\d$", "AMT-L / AMT-G, LPIPS term, lr 2e-5, 15,000 steps, seeds 0 to 2 (sections 51 and 57); evaluated at last.pth"),
    (r"^AMT-[SLG]_gan_a0\d+(_s\d)?$", "AMT fine-tune with the headline recipe plus an adversarial (PatchGAN) term, weight in the name (a001 = 0.01, a003 = 0.03, a010 = 0.1) (sections 62, 63, 65); evaluated at last.pth"),
    (r"^AMT-S_dists$", "AMT-S headline recipe with DISTS as the perceptual term (section 63); evaluated at last.pth"),
    (r"^AMT-S_lpips_edge$", "AMT-S headline recipe with LPIPS + Sobel edge term (section 63, negative); evaluated at last.pth"),
    (r"^AMT-S_scaleaug$", "AMT-S headline recipe with scale augmentation (section 64, negative); evaluated at last.pth"),
    (r"^AMT-S_soup$", "AMT-S: average of the weights of the three headline seeds (section 64); evaluated as is"),
    (r"^AMT-S_flow$", "AMT-S fine-tuned with SEA-RAFT flow mixed in after the coarsest decoder (E2b, section 74); needs the external flow at inference; evaluated at best.pth (validation)"),
    (r"^AMT-S_flow_s\d$", "AMT-S_flow (E2b) with seeds 1 and 2 (section 75 R1/R2); evaluated at best.pth"),
    (r"^AMT-S_crop384(_s\d)?$", "AMT-S headline recipe with 384 px training crops, seeds 0-2 (section 75 R3/round 4); evaluated at last.pth"),
    (r"^AMT-S_bs(18|32)c256$", "AMT-S headline recipe, larger batch with 256 crops: pixels-per-step control for the crop study (section 75 round 4); evaluated at last.pth"),
    (r"^AMT-S_crop512(_s\d)?$", "AMT-S headline recipe with 512 px training crops, seeds 0-2 (section 75); seed 0 (last.pth) is the INTERPOLATOR OF THE FINAL COMPOSITING PIPELINE (sections 85-92)"),
    (r"^AMT-S_crop512_PARTIAL", "aborted run, killed at step 2,500; DO NOT USE"),
    (r"^AMT-L_crop512$", "AMT-L headline recipe with 512 px crops, one seed (section 75); evaluated at last.pth"),
    (r"^AMT-S_flow_crop512(_s\d)?$", "AMT-S with SEA-RAFT flow (E2b) and 512 px crops, seeds 0-2 (section 75); evaluated at best.pth"),
    (r"^AMT-S_gan_warm$", "AMT-S adversarial term warm-started from the headline, 8,000 steps (section 75 R4); evaluated at last.pth"),
    (r"^AMT-S_(lp|adv)_stray\d$", "AMT-S stray-edge penalty arms, with or without the adversarial term (section 75 round 7, negative); evaluated at last.pth"),
    (r"^AMT-S_sketch2$", "AMT-S trained to read an inbetween sketch (section 82, negative)"),
    (r"^AMT-S_sketch_v1_STOPPED", "first sketch-reading run, stopped at step ~4,500, not used anywhere (section 82)"),
    (r"^RIFE426_lpips$", "RIFE 4.26 fine-tuned with our recipe (LPIPS term); the second interpolator of section 86; evaluated at best.pth"),
    (r"^RIFE426_base$", "RIFE 4.26 fine-tuned without the perceptual term (control, section 80)"),
    (r"^A(_s\d)?$", "A: image-only U-Net, Vimeo-90K (stage 1)"),
    (r"^B$", "B: flow-guided U-Net, Vimeo-90K, SEA-RAFT flow, first version (flow not rescaled)"),
    (r"^B_flow20(_s\d)?$", "B: flow-guided U-Net, Vimeo-90K, flow input divided by 20"),
    (r"^B_flow20_aug(_s\d)?$", "B: as B_flow20 plus flow-corruption augmentation (headline Vimeo model)"),
    (r"^C_probe_tskh432$", "Model C pilot (short run), SEA-RAFT TSKH432-M fine-tuned jointly"),
    (r"^C_control_tskh432$", "Model C control: same recipe as C but SEA-RAFT TSKH432-M frozen"),
    (r"^C_tskh432$", "Model C: SEA-RAFT TSKH432-M fine-tuned jointly with the generator (Vimeo-90K)"),
    (r"^A_atd(_s\d)?$", "A_atd: image-only U-Net, animation stage on ATD-12K (init from A)"),
    (r"^B_atd_frozen(_s\d)?$", "B_atd_frozen: flow-guided U-Net, animation stage on ATD-12K, SEA-RAFT frozen (init from C_control_tskh432)"),
    (r"^B_atd_(all|enc|heads)$", "SEA-RAFT unfreezing arm on ATD-12K (all parameters / encoders only / heads only)"),
    (r"^AMT-[SLG]_atd$", "Pretrained AMT fine-tuned on ATD-12K (Charbonnier + ternary loss)"),
    (r"^AMT-[SLG]_(edge|lpips|line)_m\d$", "Pretrained AMT-S fine-tuned on ATD-12K with an extra loss term (loss study, RESEARCH_LOG section 43)"),
    (r"^AMT-[SLG]_base_s\d$", "Pretrained AMT fine-tuned on ATD-12K, base loss, seed study on the rented GPU (RESEARCH_LOG section 47)"),
]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="MODELS.md")
    a = p.parse_args()
    rows = []
    roots = [a.runs, "../remote_results/runs"]  # the second folder holds the runs of the rented machine
    names = sorted({n for r in roots if os.path.isdir(r) for n in os.listdir(r)})
    for n in names:
        d = next((os.path.join(r, n) for r in roots if os.path.isdir(os.path.join(r, n))), None)
        last_rule = re.match(r"^AMT-[SLG]_(lpips_m1_lr4e-5_30k|head|gan|dists|lpips_edge|scaleaug|lpips_s|soup|crop|bs\d|lp_stray|adv_stray)", n) is not None
        main_file = "last.pth" if last_rule and not n.startswith("AMT-S_flow") else "best.pth"
        if d is None or not os.path.exists(os.path.join(d, main_file)):
            continue
        desc = next((t for pat, t in RULES if re.match(pat, n)), "unclassified")
        cfg = {}
        if os.path.exists(os.path.join(d, "config.json")):
            try:
                cfg = json.load(open(os.path.join(d, "config.json")))
            except Exception:
                pass
        files = [f for f in (main_file, "raft_best.pth") if os.path.exists(os.path.join(d, f))]
        size = sum(os.path.getsize(os.path.join(d, f)) for f in files) / 2**20
        sig = ", ".join(f"{f[:-4]}:{sha(os.path.join(d, f))}" for f in files)
        extra = f"seed {cfg['seed']}, steps {cfg['steps']}" if "seed" in cfg and "steps" in cfg else ""
        inrepo = "yes" if os.path.exists(os.path.join("checkpoints", n, main_file)) else ("no (123 MB, over the GitHub limit)" if n == "AMT-G_head_s0" else "no (regenerate with its script)")
        rows.append((n, desc, extra, f"{size:.0f} MB", sig, inrepo))
    lines = [
        "# Model registry",
        "",
        "Generated by `scripts/make_model_registry.py`. The checkpoints cited in the report are committed under `checkpoints/` (`scripts/export_checkpoints.py`) so they can be run directly. The AMT-derived weights are released under AMT's licence, CC BY-NC 4.0 (non-commercial use only, with credit to AMT). No committed checkpoint was trained on the Sakuga mirror.",
        "Checkpoints are `runs/<name>/best.pth` (generator or AMT state dict) and, for models with a SEA-RAFT, `runs/<name>/raft_best.pth`; `config.json` next to them holds the exact arguments.",
        "The SHA-256 prefixes let a teammate verify that a copied checkpoint is the same file. Checkpoints marked \"no\" in the last column are not committed; regenerate them with their scripts.",
        "",
        "## Third-party weights we load (not ours, not copied)",
        "",
        "| What | Source | Licence / note |",
        "|---|---|---|",
        "| SEA-RAFT (12 checkpoints, we use `MemorySlices/Tartan-C-T-TSKH432x960-M` scale 0 and `spring540-M` scale 1) | Hugging Face `MemorySlices/*`, code in `models/SEA-RAFT` | see the SEA-RAFT repository |",
        "| AMT-S / AMT-L / AMT-G (published, Vimeo-90K) | Hugging Face `lalala125/AMT`, code in `external/AMT` (not in git) | CC BY-NC 4.0, non-commercial; fine-tunes of AMT inherit this |",
        "| LPIPS (AlexNet for evaluation, VGG for the LPIPS loss) | `lpips` package, torchvision backbones | BSD-2 (lpips) |",
        "",
        "## Our checkpoints",
        "",
        "| Run | What it is | Training | Size | SHA-256 (first 16 hex) | In `checkpoints/` |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| `{n}` | {d} | {e} | {s} | {h} | {r} |" for n, d, e, s, h, r in rows]
    lines += ["", f"{len(rows)} checkpoints listed; `unclassified` rows need a rule in the script."]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"wrote {a.out} with {len(rows)} models; unclassified: {[r[0] for r in rows if r[1] == 'unclassified']}")


if __name__ == "__main__":
    main()
