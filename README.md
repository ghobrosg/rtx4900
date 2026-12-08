# rtx4900: Sketch Where It Fails

**Uncertainty-guided repair of frame interpolation for hand-drawn animation**

CSC490H5 Machine Learning for Vision, University of Toronto Mississauga, Fall 2026 · **Group 1** (next flow)
Lehshak Teelockchand · Rahul Guru Kiran · George Ghobros · Adriana Gaydov
Repository: https://github.com/ghobrosg/rtx4900 (private; the instructor and TAs have access)

**Final report:** [`docs/report/neurips_2026.tex`](docs/report/neurips_2026.tex). The PDF is on Quercus. See [docs/report/README.md](docs/report/README.md) to build it.

## The problem

Given two key frames of a hand-drawn animation, predict the drawing in between.
- **Input:** two RGB frames, and for the final method a line sketch of the middle frame.
- **Output:** the middle RGB frame.

Interpolators trained on real video fail here for three reasons:
- motion is large and not physical;
- flat colours and thin lines give optical flow little texture to match, so lines blur;
- the in-between pose is often in neither key frame, so no warp of the inputs can produce it.

Generative models can draw new content, but they also redraw pixels that the interpolator already got right.

## What we did

1. **Adapted a published interpolator, AMT (CVPR 2023), to animation.**
   - Plain fine-tuning raises PSNR but blurs lines.
   - Adding an LPIPS term fixes that: the result beats the published model on PSNR, LPIPS and line distance in 3 of 3 seeds.
   - Larger crops and external SEA-RAFT flow help large motion.
2. **New method: the interpolator flags its own failures, and a sketch repairs only those pixels.**
   - AMT's two single-frame candidates disagree where it fails. That disagreement is an uncertainty map, with no training and no ground truth.
   - Inside that map only, we paste ToonCrafter's frame, guided by a sketch of the middle drawing. We use the per-pixel median of 3 samples.
   - A drift gate falls back to AMT when the generator redraws the scene.
3. **Evaluated it carefully.**
   - Every experiment was pre-registered in [RESEARCH_LOG.md](RESEARCH_LOG.md) with predictions and a decision rule.
   - All results use paired 95% bootstrap confidence intervals.
   - Thresholds were chosen on held-out training triplets, then frozen and tested once on untouched test sets.
   - Negative results are kept.

## Results

Every number below is backed by a score file listed in **[RESULTS.md](RESULTS.md)**. All are on ATD-12K, at 512×320, unless stated otherwise.

| Claim | Result |
|---|---|
| Final method vs our fine-tuned AMT, hardest motion class, **untouched test set 2** | **+2.29 dB [+1.59, +3.02]**; medium class +1.51; easy class no measurable cost; DISTS better |
| Same, **replicated on fresh test set 3** (drawn 27 Nov) | **+2.02 dB [+1.50, +2.58]**; DISTS better |
| With **real animators' sketches** (Anita, 90 triplets, unseen by any model) | +1.28 dB [+0.41, +2.19] on the hardest third |
| On a second interpolator (RIFE 4.26 + our recipe) | +2.47 dB [+1.70, +3.23] |
| Fine-tuned AMT vs published AMT-S (2,000 test triplets) | 29.61 vs 28.88 dB PSNR; LPIPS 0.052 vs 0.0725; better on DISTS, which was never used in training |
| Speed | AMT: one feed-forward pass. ToonCrafter: about 20 s per sample, so about 1 min per frame with 3 samples. It runs only when the mask is non-empty. |

**Limitations:**
- Our own quick tracings hurt (−1.8 dB), because ToonCrafter expects Anime2Sketch-style lines.
- It only runs at 512×320.
- The drift gate is too strict on Sakuga.
- The human check is a team-only pilot, so we make no preference claim.

Two post-freeze changes were tried and were not significant on test set 3: +0.27 dB [−0.04, +0.61].

## Where things are

| Read this | For |
|---|---|
| [docs/report/](docs/report/) | final report (NeurIPS 2026 format) and how to build it |
| [RESULTS.md](RESULTS.md) | every final claim: its interval, log section and evidence file |
| [RESEARCH_LOG.md](RESEARCH_LOG.md) | the full dated record, with pre-registrations (contents list at the top); sections 85–94 are the final method |
| [docs/STRUCTURE.md](docs/STRUCTURE.md) | folder map, which script does what, data layout |
| [MODELS.md](MODELS.md) | every checkpoint with SHA-256; the cited ones are in `checkpoints/` |
| [CHANGES.md](CHANGES.md) | code and file-format changes |
| [docs/PROPOSAL_README.md](docs/PROPOSAL_README.md) | the original proposal README (stage 1: Vimeo-90K, Models A/B/C) |
| `docs/Metrics_and_Sketch_Research_Report*.pdf` | literature reports on interpolation metrics and sketch-guided interpolation |

## Setup

Python 3.10–3.12. For RTX 50-series GPUs, install the CUDA 12.8 build of PyTorch first.

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

**Data is not in the repository** because of the dataset licences. Put it next to the repository; the layout is in [docs/STRUCTURE.md](docs/STRUCTURE.md#data-outside-the-repository).
- **ATD-12K** (`../atd12k_data`): the main dataset. 10,000 training and 2,000 test triplets, with motion-difficulty labels.
- **Vimeo-90K:** stage 1 only.
- **Sakuga triplets:** a second source, built with `scripts/sakuga_*.py`.
- **Anita** (`../external_dl/anita`): https://github.com/zhenglinpan/AnitaDataset, CC BY / CC BY-NC-SA 4.0. Credit each work when showing its frames; `results/final/92_anita_real_sketches/sources_anita.json` lists the work behind each triplet.

**Weights.**
- Our fine-tunes are in `checkpoints/`.
- The published AMT weights download at run time from Hugging Face (`lalala125/AMT`, CC BY-NC 4.0). Our fine-tunes of AMT inherit that licence, which is why this repository is private.

**ToonCrafter** is needed for the final method only, and runs in its own environment:
- Code: a checkout of https://github.com/mattyamonaca/ToonCrafter_with_SketchGuidance (Apache-2.0).
- Weights, from Hugging Face `Doubiiu/ToonCrafter`:
  - `checkpoints/tooncrafter_512_interp_v1/model.ckpt`
  - `control_models/sketch_encoder.ckpt`
  - `sketch_extractor.pth`: the Anime2Sketch weights. Anime2Sketch's `model.py` comes from `Mukosame/Anime2Sketch` (MIT).
- On our machine these live in `../external_dl/toon/`, with a venv in `../external_dl/toon/venv`.

## Training

All training is supervised and end to end, against the true middle frame.

- **Stage 1 (Vimeo-90K):** U-Nets trained from scratch. Image-only (A) vs SEA-RAFT-flow-guided (B): +1.04 dB with flow guidance, 3 seeds. Commands are in [docs/PROPOSAL_README.md](docs/PROPOSAL_README.md).
- **Stage 2 (ATD-12K):** fine-tune the released AMT-S with `scripts/finetune_amt.py`:
  - loss: Charbonnier + ternary + λ·LPIPS;
  - optimiser: AdamW, learning rate 4e-5 with a cosine schedule;
  - batch 8, 30k steps;
  - crops 512×512 for the final checkpoint;
  - validation every 2,000 steps on 500 held-out training triplets.

  The exact command of each checkpoint is in its `config.json` and in `experiments/drivers/`.

ToonCrafter and Anime2Sketch are used as released, without training.

## Inference: reproduce the final method on a list of ATD-12K test triplets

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

- **Your own sketches:** use `--arms hand --hand_dir DIR` in step 2, where `DIR` holds `NAME_trace.png` files, and `--arm hand` in step 3.
- **`--a2s`** points to a folder holding Anime2Sketch's `model.py` and `sketch_extractor.pth`. It makes the simulated sketch, and isn't needed with `--arms hand`.
- **Other datasets:** use `--split sakuga --sakuga DIR --ext png` in steps 1 and 2 (`DIR/triplets/NAME/frame{1,2,3}.png`), and `--levels LEVELS.json` in step 3.
- **The test sets** are `results/final/85_confirmation_test2/names_test2.json` and `results/final/94_test3/names_test3.json`.
- **Exact commands:** every reported run's command is in `experiments/drivers/`. Those scripts contain the absolute paths of the machine they ran on.

**Check the numbers without a GPU:** the score files behind every final claim are in `results/final/`, and RESULTS.md says which file backs which number.

**Check a checkpoint:** compare its SHA-256 prefix with MODELS.md.

## Individual contributions

All members took part in planning, reviewing results and the poster talks.
- **Lehshak Teelockchand:**
  - dataset access, splits and preprocessing;
  - the stage-1 inference and model-comparison tools (`inference/`);
  - the poster frame gallery.
- **Rahul Guru Kiran:**
  - compared the 12 SEA-RAFT checkpoints on Sintel and chose the motion estimator;
  - the evaluation plan, metrics and related work for the proposal;
  - an independent reproduction of the stage-1 baseline;
  - the post-freeze inference-only trials (section 93);
  - the final report draft.
- **George Ghobros:**
  - repository setup, integration and README;
  - the SEA-RAFT smoke test;
  - research reports on interpolation metrics and sketch-guided interpolation;
  - reviewing merged code.
- **Adriana Gaydov:**
  - environment, data download and the SEA-RAFT flow cache;
  - the stage-1 models;
  - most of the stage 2–4 training and evaluation experiments, including the final compositing pipeline and its confirmation runs;
  - the research log.

## Use of AI tools

The course allows AI tools if their use is disclosed. Claude Code (Anthropic) was used as a coding and research assistant for:
- writing and debugging the training, evaluation and diagnostic scripts;
- drafting pre-registrations in the research log before each run;
- running and monitoring experiments;
- computing confidence intervals;
- checking claims against score files;
- preparing figures, slides and the poster;
- porting the report to the NeurIPS template.

Every reported number comes from a score file produced by the code in this repository. Details are in the report's appendix, "Use of AI tools".

## Not in the repository, on purpose

- **Datasets, and any image or video made from ATD-12K or Sakuga frames**, because those are copyrighted. That includes rating pages, report and poster figures, demo clips, and the built report PDF.
- **Flow and AMT caches**, which can be regenerated.
- **Talk and poster files.**
- **AMT-G_head_s0**: 123 MB, over GitHub's file-size limit. Regenerate it with its driver.

## References

- AMT (Li et al., CVPR 2023)
- SEA-RAFT (Wang et al., ECCV 2024)
- ToonCrafter (Xing et al., SIGGRAPH Asia 2024)
- Anime2Sketch (Xiang et al., WACV 2022)
- ATD-12K / AnimeInterp (Siyao et al., CVPR 2021)
- Sakuga-42M (Pan et al., 2024)
- Anita dataset (Pan et al., 2024)
- RIFE (Huang et al., ECCV 2022)
- EISAI (Chen and Zwicker, ECCV 2022)
- LPIPS (Zhang et al., CVPR 2018)
- DISTS (Ding et al., TPAMI 2020)
- Plack et al. (CVPR 2023): uncertainty guidance, the closest prior work

The full list is in the report.
