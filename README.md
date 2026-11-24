# rtx4900: frame interpolation for hand-drawn animation

**CSC490 capstone · Group: next flow** · George, Lehshak, Adriana, Rahul · repository: https://github.com/ghobrosg/rtx4900 (private)

Given two key frames of a hand-drawn animation, we predict the drawing in between. We start from a published interpolator (AMT, CVPR 2023) and ask what actually improves it for animation, testing each idea with predictions written down before the run, several seeds and paired confidence intervals.

## Results in one screen

Full table with intervals and evidence files: **[RESULTS.md](RESULTS.md)**.

1. **Final method: the interpolator flags its own failures, and a sketch repairs only those regions.**
   - AMT's two single-frame candidates disagree where it fails, which gives an uncertainty map with no training and no ground truth.
   - There, and only there, we paste ToonCrafter's frame guided by a sketch of the middle drawing. A drift gate falls back to AMT when the generator redraws the scene.
   - **Untouched test set: +2.29 dB [+1.59, +3.02] on the hardest motion class**, +1.51 on the middle class, no measurable cost on easy frames. DISTS is also better.
   - It transfers to a second interpolator (RIFE: +2.47 dB).
2. **It works with real animators' sketches.** On 90 professional line-art keyframes (Anita dataset, unseen by every model), it gains +1.28 dB [+0.41, +2.19] on the hardest third with the raw sketch.
   - Our own quick tracings did not work, even through a learned sketch translator. This is reported as a negative result.
3. **Fine-tuning AMT on animation silently blurs lines, and PSNR hides it.** A perceptual (LPIPS) term fixes this and beats the published model on PSNR, LPIPS and line distance, in 3 of 3 seeds.
   - Larger training crops and external SEA-RAFT flow improve large motion, each replicated in 3 seeds.
4. **Negative results are kept**, for example several losses, hard-case training, test-time tricks and the stray-edge penalty. See RESULTS.md and the log.

## Where things are

| Read this | For |
|---|---|
| [RESULTS.md](RESULTS.md) | every final claim, its interval, log section and evidence file |
| [RESEARCH_LOG.md](RESEARCH_LOG.md) | the full dated record (contents list at the top); sections 85–92 are the final method |
| [docs/STRUCTURE.md](docs/STRUCTURE.md) | folder map, which script does what, data layout |
| [MODELS.md](MODELS.md) | every checkpoint with SHA-256; the cited ones are in `checkpoints/` |
| [CHANGES.md](CHANGES.md) | code and file-format changes |
| [docs/PROPOSAL_README.md](docs/PROPOSAL_README.md) | the original proposal README (stage 1: Vimeo-90K, Models A/B/C) |

## Setup

Python 3.10–3.12. For RTX 50-series GPUs install the CUDA 12.8 build of PyTorch first.

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Data** is not in the repository (licences). Put it next to the repository; the layout is in [docs/STRUCTURE.md](docs/STRUCTURE.md#data-outside-the-repository).
- ATD-12K (`../atd12k_data`): the main dataset.
- Vimeo-90K: stage 1 only.
- Sakuga triplets: second source, built with `scripts/sakuga_*.py`.
- Anita dataset (`../external_dl/anita`): https://github.com/zhenglinpan/AnitaDataset, CC BY / CC BY-NC-SA 4.0. Credit each work when showing its frames; the work of each triplet is in `results/final/92_anita_real_sketches/sources_anita.json`.

**Weights.**
- Our fine-tunes are in `checkpoints/`.
- The published AMT weights download at run time (Hugging Face `lalala125/AMT`, CC BY-NC 4.0). Fine-tunes of AMT inherit that licence, so keep this repository private.

**ToonCrafter (final method only)** runs in its own environment:
- Code: a checkout of https://github.com/mattyamonaca/ToonCrafter_with_SketchGuidance (Apache-2.0).
- Weights: from Hugging Face `Doubiiu/ToonCrafter`:
  - `checkpoints/tooncrafter_512_interp_v1/model.ckpt`
  - `control_models/sketch_encoder.ckpt`
  - `sketch_extractor.pth`, the Anime2Sketch weights. Anime2Sketch's `model.py` comes from `Mukosame/Anime2Sketch` (MIT).
- On our machine these live in `../external_dl/toon/` with a venv in `../external_dl/toon/venv`.

## Reproduce the final method on a list of ATD-12K test triplets

```bash
# 1. AMT output and its uncertainty map at ToonCrafter's 512x320 crop (project venv)
python -I scripts/diagnostics/amt_uncertainty_cache.py ../atd12k_data --names NAMES.json \
    --amt_dir models/AMT --amt_ckpt checkpoints/AMT-S_crop512/last.pth --out OUT/amt.npz

# 2. ToonCrafter + sketch, three seeds (ToonCrafter venv, run from the ToonCrafter checkout)
for SD in 123 7 2024; do
  python -W ignore scripts/diagnostics/toon_sketch.py ../atd12k_data --names NAMES.json \
      --repo /path/to/rtx4900 --a2s /path/to/anime2sketch --arms a2s_clean --seed $SD --out OUT/toon
done

# 3. Composite + drift gate + scores with paired CIs against AMT (project venv; thresholds frozen on 12 Nov)
python -I scripts/diagnostics/toon_composite.py ../atd12k_data --arm a2s_clean --test_dir OUT/toon \
    --names NAMES.json --cache_test OUT/amt.npz --drift_gate --samples _s7,_s2024 --two_sided \
    --t 0.0293 --d 0.0206 --s inf
```

- With your own sketches, use `--arms hand --hand_dir DIR` in step 2, where `DIR` holds `NAME_trace.png`, and `--arm hand` in step 3.
- `--a2s` points to a folder holding Anime2Sketch's `model.py` and `sketch_extractor.pth`. It makes the simulated sketch, and is not needed with `--arms hand`.
- Other datasets: `--split sakuga --sakuga DIR --ext png` in steps 1 and 2 (`DIR/triplets/NAME/frame{1,2,3}.png`), and `--levels LEVELS.json` in step 3.
- Each run takes about 20 s per triplet and seed on an RTX-class GPU.
- The exact commands of every reported run are in `experiments/drivers/`. They contain the absolute paths of the machine they ran on.

**Check the numbers without a GPU:** the score files behind every final claim are in `results/final/`, and RESULTS.md says which file backs which number.

**Check a checkpoint:** compare its SHA-256 prefix with MODELS.md.

## Stage 1 (proposal scope)

The Vimeo-90K study is complete and documented in [docs/PROPOSAL_README.md](docs/PROPOSAL_README.md), with its commands. It compares an image-only U-Net (A) with a SEA-RAFT-flow-guided U-Net (B) and joint flow fine-tuning (C): flow guidance gives +1.04 dB with flow-corruption augmentation, 3 seeds.

## Not in the repository, on purpose

- Datasets.
- Any image or video made from ATD-12K or Sakuga frames (copyrighted): rating pages, figures, demo clips.
- Flow and AMT caches.
- Talk and poster files.
- AMT-G_head_s0 (123 MB, over GitHub's limit; regenerate with its driver).

## References

AMT (Li et al., CVPR 2023) · SEA-RAFT (Wang et al., ECCV 2024) · ToonCrafter (Xing et al., SIGGRAPH Asia 2024) · Anime2Sketch (Xiang et al.) · ATD-12K / AnimeInterp (Siyao et al., CVPR 2021) · Anita dataset (Pan et al.) · RIFE (Huang et al., ECCV 2022) · DISTS (Ding et al., TPAMI 2020) · LPIPS (Zhang et al., CVPR 2018) · Plack et al., CVPR 2023 (uncertainty guidance, closest prior work). Full reference list: [docs/PROPOSAL_README.md](docs/PROPOSAL_README.md#references) and the log.
