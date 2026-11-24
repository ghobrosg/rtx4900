# rtx4900 — Motion-Guided Video Frame Interpolation

> **Archived.** This is the README from the proposal and stage 1 (October 2026), kept for the record. The current README is [../README.md](../README.md); the final results are in [../RESULTS.md](../RESULTS.md).

**CSC490 project · Group: next flow** — George, Lehshak, Adriana, Rahul

Repository: https://github.com/ghobrosg/rtx4900

## 1. Problem and datasets

We predict a missing middle frame Î₁/₂ from two surrounding RGB frames I₀, I₁. The real middle frame is a training target, never an inference input. We compare an image-only U-Net with a generator that uses bidirectional motion estimates from pretrained [SEA-RAFT](https://github.com/princeton-vl/SEA-RAFT) [1], an efficient successor to RAFT [2]. Joint fine-tuning is a stretch goal.

**Primary data: Vimeo-90K triplets** ([toflow.csail.mit.edu](https://toflow.csail.mit.edu/)). 73,171 triplets at 448 × 256 [3]. We keep the official test split (3,782 triplets) and hold out the last 2,000 triplets of the training list for validation (four source-sequence folders; one folder straddles the train/validation boundary, so it is close to, but not exactly, a split by source sequence).

**MPI Sintel** ([sintel.is.tue.mpg.de](https://sintel.is.tue.mpg.de/)) supplies rendered sequences and flow annotations for diagnostics [4]. Results must disclose overlap with SEA-RAFT's Sintel training data.

**Custom clips.** Native 30-fps or higher-rate clips may later test larger temporal gaps, with splits by source video.

## 2. Motivation and candidate research contribution

Frame interpolation connects graphics, computer vision, and GPU computing to smoother video and slow-motion playback. Our midpoint model supports 30-to-60 fps conversion; 24-to-60 also requires arbitrary-time prediction. Vimeo-90K provides real targets and reproducible evaluation, which keeps data preparation manageable.

The central challenge is deciding how objects move and what becomes visible between observations. Averaging frames creates double edges; motion warping can introduce holes and incorrect overlaps. Thin structures, occlusion, and large displacement are especially interesting because erroneous motion can actively hurt synthesis. We therefore investigate *when explicit motion helps*, not just average reconstruction quality. Sintel offers motion diagnostics; custom clips could extend the range of temporal gaps.

**Candidate contribution (subject to further literature review):** learn a spatial selector trained on the measured reconstruction advantage of flow-guided versus image-only predictions. Controlled local flow errors teach and test whether it can suppress harmful guidance.

Flow-based synthesis and task-specific flow learning already exist [5, 3, 6]; error-aware ensembles, uncertainty prediction, and confidence fusion also have close precedents [10, 11, 12]. Our proposed distinction is explicit supervision of *relative benefit* under controlled motion errors. Novelty remains unverified. Ablations will isolate gains over ordinary learned blending and augmentation.

## 3. Proposed method and training plan

```
Endpoint frames  ->  Frozen SEA-RAFT + splatting  ->  U-Net generator  ->  L1 supervision
   I0, I1            (flows, warped images)              Î(1/2)             Target: I(1/2)
     \___________________________________________________^
```

1. **Prepare motion.** Use a pretrained SEA-RAFT checkpoint fine-tuned on data including Sintel (Tartan-C-T-TSKH). Freeze SEA-RAFT, estimate F₀→₁ and F₁→₀ from the endpoint frames only, cache float16 flows, and inspect visualizations.
2. **Train matched generators.**
   - **Model A:** two RGB frames (6 channels).
   - **Model B:** additionally both flows (4 channels) and two midpoint-warped RGB images (6 channels), 16 channels total.
   - Midpoint images come from forward splatting with half-scaled endpoint flows (linear-motion approximation); holes and collisions are handled explicitly.
   - Keep the U-Net backbone and training budget matched, and document the input-layer difference.
3. **Optimize and select.** Train A and B with L1 reconstruction loss and Adam (initial LR 1e-4). Apply consistent crops and flips to images and flows, negating the corresponding flow component after a flip. Temporal reversal swaps the endpoint images and the two flow fields. Select checkpoints by validation PSNR.
4. **Stretch goal: Model C.** Initialize from B, compute flow live, and unfreeze SEA-RAFT at about one-tenth the generator learning rate. Add a weighted penalty on deviation from frozen SEA-RAFT's flow predictions, tuned on validation data. Continue B for the same extra steps to control for training budget.

## 4. Evaluation

- **Metrics:** test-set PSNR and SSIM (higher is better) and LPIPS (lower is better), with identical preprocessing and metric settings across models.
- **External reference:** a pretrained [AMT](https://arxiv.org/abs/2304.09790) model [6], with its training-data differences disclosed.
- **Qualitative:** side-by-side predictions, target images, error maps, and flow visualizations to expose failures around fast motion and occlusions.
- **Cost:** inference time and memory use, including SEA-RAFT's cost.
- **Candidate selector:** compare constant blending, a reconstruction-only learned gate, and benefit-supervised gating, with identical branches and matched augmentation. Test both natural errors and held-out flow corruptions.

## 5. Team responsibilities and status

The allocation below is proposed and subject to team confirmation. All members contribute to implementation, review, and experiments.

| Member  | Project responsibility                       | Contribution to proposal                 |
|---------|----------------------------------------------|------------------------------------------|
| George  | Repository setup, README, integration        | Team organization and repository details |
| Lehshak | Dataset access, splits, preprocessing        | Dataset selection and access status      |
| Adriana | SEA-RAFT integration, generator training     | Method, training plan, and motivation    |
| Rahul   | Metrics, reference model, visual comparisons | Evaluation plan and related work         |

**Status (20 Oct 2026).** Data, flow cache (all 55,095 Vimeo triplets), Models A, B, B with scaled flow input, B with flow-corruption augmentation, and Model C are done and evaluated, the Sintel flow check is done, and a zero-shot AnimeRun evaluation is done (Model C's gain over vanilla SEA-RAFT on animation is modest and mixed; RESEARCH_LOG.md section 20). Full record: [RESEARCH_LOG.md](../RESEARCH_LOG.md). Pending: AMT reference, FloLPIPS/Chamfer-style metrics for animation, ATD-12K, user study (see `docs/`).

### Results so far (test split, 3,782 Vimeo triplets; three training seeds per model; details and caveats in RESEARCH_LOG.md sections 12, 16, 17)

| Model | PSNR (dB), mean ± std over 3 seeds | Note |
|---|---|---|
| Frame average (no learning) | 25.61 | |
| Warp blend of splatted frames (no learning, spring540-M flow) | 32.96 | |
| A, image only | 33.51 ± 0.09 | |
| B, flow ÷ 20 (`--flow_scale 20`) | 34.39 ± 0.03 | +0.87 dB over A, same sign in every seed |
| **B, flow ÷ 20 + flow-corruption augmentation** | **34.55 ± 0.03** | +1.04 dB over A; +0.17 dB over B÷20 |
| Model C (SEA-RAFT TSKH432-M tuned through the loss, scale 0) | 34.49 (1 seed) | identical to its frozen-SEA-RAFT control (−0.001 dB); 1.9× faster and 4.6× less memory than the spring540-M pipeline |

- Flow guidance helps most at large motion (+2.0 dB in the fastest quartile); it fails on thin repetitive structures and when the flow is wrong (very sensitive to flow errors unless trained with corrupted flows).
- Fine-tuning SEA-RAFT through the interpolation loss gave no measurable gain; without the deviation penalty it diverged. The fine-tuned network's *uncertainty* output degrades (RESEARCH_LOG.md section 18).
- Sintel EPE does not predict Vimeo interpolation quality. All SEA-RAFT checkpoints used here were trained on Sintel, so zero-shot claims on animation are partly confounded (see `docs/`).
- A raw-flow Model B (as originally specified, no ÷20 scaling) is not distinguishable from A on PSNR (one seed).
- On animation (ATD-12K test, 2,000 triplets; RESEARCH_LOG.md sections 24-25) the flow-guided model trained on animation with a frozen SEA-RAFT scores 29.15 dB: +1.13 dB over the matched image-only model and +0.79 dB over the vanilla SEA-RAFT warp blend. No comparison with published methods yet; one seed.

## 6. Repository layout and usage

```
models/
  SEA-RAFT/            vendored upstream SEA-RAFT (frozen flow estimator)
  frame_interp/        our generators (Models A, B and C)
    searaft.py           load SEA-RAFT (frozen or trainable), estimate flow (and optionally uncertainty)
    flow_aug.py          training-time flow corruption for Model B (--flow_aug)
    splatting.py         forward splatting to the midpoint (collisions + holes)
    inputs.py            Model A (6 ch) / Model B (16 ch) input construction
    unet.py              shared U-Net backbone (only the first conv differs)
    vimeo90k.py          triplet dataset, crops, flips, temporal reversal
    metrics.py           PSNR, SSIM
scripts/
  cache_flows.py       step 1: cache float16 SEA-RAFT flows + visualizations (--unc: also uncertainty)
  train_generator.py   steps 2-3: train A or B, select by validation PSNR
  train_flow_finetune.py  Model C: joint fine-tuning of SEA-RAFT and the generator (live flows)
  run_sea_raft_smoke_test.py  SEA-RAFT smoke test on the bundled example images
  diagnostics/         analysis scripts behind RESEARCH_LOG.md (no training): verify_cache.py, verify_unc.py, reference_psnr.py,
                       selector_headroom.py, failure_cases.py, estimator_swap.py, seed_summary.py,
                       sintel_flow_check.py (needs Sintel), animerun_check.py (needs AnimeRun)
docs/                  literature reports on metrics and sketch/animation interpolation (PDF)
inference/
  interpolate.py       predict middle frames: one pair, a folder of frames, or a video (2x fps)
  compare.py           A vs B on the Vimeo test split: HTML report with stats, charts, examples, timing
  common.py            device choice (CUDA/MPS/CPU), checkpoint loading, padding, image I/O
  results/             output of both scripts, one timestamped folder per run (gitignored)
```

Model C (end-to-end SEA-RAFT fine-tuning, `scripts/train_flow_finetune.py`) is implemented and evaluated; see RESEARCH_LOG.md section 16.

Use Python 3.10-3.12 (PyTorch has no wheels for 3.15 yet). For NVIDIA RTX 50-series GPUs install the CUDA 12.8 build first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 1. cache flows for endpoint frames (needs a CUDA GPU; ~47 GB for full Vimeo90K)
python scripts/cache_flows.py --vimeo_root /path/to/vimeo_triplet --cache /path/to/flows

# 1b. (optional) also cache SEA-RAFT uncertainty as unc.npy (~25 GB); not used by Models A/B. See CHANGES.md
python scripts/cache_flows.py --vimeo_root /path/to/vimeo_triplet --cache /path/to/flows --unc

# 2-3. train matched generators (same backbone, steps, and seed)
python scripts/train_generator.py --model A --vimeo_root /path/to/vimeo_triplet --cache /path/to/flows
python scripts/train_generator.py --model B --vimeo_root /path/to/vimeo_triplet --cache /path/to/flows

# variants: --flow_scale 20 divides B's flow input by 20; --name keeps variants in separate run dirs (see CHANGES.md)
# python scripts/train_generator.py --model B --name B_flow20 --flow_scale 20 --vimeo_root ... --cache ...
# --flow_aug additionally corrupts B's flows during training (see CHANGES.md and RESEARCH_LOG.md section 15)
# python scripts/train_generator.py --model B --name B_flow20_aug --flow_scale 20 --flow_aug --vimeo_root ... --cache ...

# Model C (stretch goal): fine-tune SEA-RAFT with the generator through the interpolation loss, live flows, no cache.
# --freeze_raft is the matched control. Outputs raft_best.pth next to best.pth; inference/ picks it up automatically.
# python scripts/train_flow_finetune.py --vimeo_root ... --init_gen runs/B_flow20_aug/best.pth --name C_tskh432 --raft_scale 0

# 4. compare A vs B (report in inference/results/compare_<timestamp>/report.html)
python inference/compare.py --a runs/A/best.pth --b runs/B/best.pth --vimeo_root /path/to/vimeo_triplet --cache /path/to/flows

# interpolate your own frames or video (CUDA, Apple MPS or CPU); output in inference/results/
python inference/interpolate.py --ckpt runs/B/best.pth --frames f0.png f1.png
python inference/interpolate.py --ckpt runs/B/best.pth --video in.mp4
# frame-rate multiplier 2, 4, 8 or 16 (powers of two; repeats the midpoint model; see RESEARCH_LOG.md section 28)
python inference/interpolate.py --ckpt runs/B/best.pth --video in.mp4 --multiplier 4
```

Project records: [RESEARCH_LOG.md](../RESEARCH_LOG.md) (experiments, checks, decisions) and [CHANGES.md](../CHANGES.md) (code and file-format changes).

Checkpoints and logs go to `runs/<model>/` (`best.pth` is chosen by validation PSNR on the last 2000 training triplets). Weights, flow caches, and datasets are gitignored.

### SEA-RAFT smoke test

To verify SEA-RAFT inference on the bundled example images, run:

```Shell
python scripts/run_sea_raft_smoke_test.py
```

The script downloads the default pretrained checkpoint on its first run, computes optical flow for `models/SEA-RAFT/custom/image1.jpg` and `image2.jpg`, and saves the flow visualization as `models/SEA-RAFT/custom/flow.jpg`. Use `--device cuda` to run on a CUDA GPU instead of the default CPU.

## 7. Animation fine-tuning study: results and where everything is (updated 23 Oct 2026)

The main result of the project is a study of how to adapt the published AMT interpolation models to hand-drawn animation (ATD-12K, 2,000 test triplets, never used for any decision), documented section by section, with the predictions written down BEFORE each run, in `RESEARCH_LOG.md` (sections 43 to 74).

| AMT size | published (PSNR / LPIPS / line distance) | our final pipeline = LPIPS-term fine-tune + half-size motion-map blend |
|---|---|---|
| S | 28.88 / 0.0725 / 10.2 | 29.52 / 0.0549 / 7.9 (3 seeds of the fine-tune; log sections 49, 56, 70) |
| L | 28.95 / 0.0720 / 10.7 | 29.57 / 0.0555 / 8.7 (1 seed; sections 57, 74) |
| G | 29.07 / 0.0716 / 11.0 | 29.85 / 0.0528 / 8.2 (1 seed; sections 57, 74) |

Other results in the log: the same recipe replicated at three sizes and on a second source (Sakuga) and with DISTS, which was not trained on (sections 51, 57, 60); an adversarial term that sharpens by the edge metrics (3 seeds, section 65) but that people did not clearly prefer (pilot, section 71); the large-motion study (sections 59, 70, 73, 74); negative results (hard-case training, extra data, mask sharpening, scale augmentation, test-time averaging, combinations with the generative model ToonCrafter, zero-shot flow injection).

Where things are: `scripts/finetune_amt*.py` (training; `finetune_amt_gan2.py` adds the adversarial / DISTS / LPIPS+edge options, `finetune_amt_flow.py` the external-flow variant), `scripts/diagnostics/` (all evaluations, in `eval_models.py`, `scale_blend.py`, `tta_eval.py`, `flow_inject_*.py`, `toon_*.py` ...), `scripts/analysis/` (paired comparisons used in the log), `scripts/figures/` (figures of the talk; they assume the project layout with data outside the repository), `experiments/drivers/` (the queue scripts of the overnight and remote runs, in order), `deploy/` (rented-GPU scripts and the WSL helpers in `deploy/wsl_vast/`), `results/` (per-triplet CSVs, logs and small arrays behind every reported number; folder names match the `diag_*` paths cited in the log), `checkpoints/` + `MODELS.md` (every cited fine-tune with SHA-256; AMT-G_head_s0 is 123 MB and over the GitHub limit, regenerate with `experiments/drivers`).
NOT in the repository on purpose: the datasets (ATD-12K, Vimeo-90K, the Sakuga mirror; licences), any image or video made from them (the rating pages, galleries, demo clips), the SEA-RAFT flow caches, the talk deck and speaker notes. The published AMT code and weights are third-party (CC BY-NC 4.0) and are fetched at run time.

## References

1. Y. Wang, L. Lipson, J. Deng. *SEA-RAFT: Simple, Efficient, Accurate RAFT for Optical Flow.* ECCV 2024. https://github.com/princeton-vl/SEA-RAFT
2. Z. Teed, J. Deng. *RAFT: Recurrent All-Pairs Field Transforms for Optical Flow.* ECCV 2020. https://github.com/princeton-vl/RAFT
3. T. Xue, B. Chen, J. Wu, D. Wei, W. T. Freeman. *Video Enhancement with Task-Oriented Flow.* IJCV 127:1106–1125, 2019. https://toflow.csail.mit.edu/
4. D. J. Butler, J. Wulff, G. B. Stanley, M. J. Black. *A Naturalistic Open Source Movie for Optical Flow Evaluation.* ECCV 2012. https://sintel.is.tue.mpg.de/
5. H. Jiang et al. *Super SloMo: High Quality Estimation of Multiple Intermediate Frames for Video Interpolation.* CVPR 2018. https://arxiv.org/abs/1712.00080
6. Z. Li et al. *AMT: All-Pairs Multi-Field Transforms for Efficient Frame Interpolation.* CVPR 2023. https://arxiv.org/abs/2304.09790
7. J. Oh, M. Kim. *DeMFI: Deep Joint Deblurring and Multi-Frame Interpolation with Flow-Guided Attentive Correlation and Recursive Boosting.* ECCV 2022. https://arxiv.org/abs/2111.09985
8. W. Bao et al. *Depth-Aware Video Frame Interpolation.* CVPR 2019. https://arxiv.org/abs/1904.00830
9. L. Lu et al. *Video Frame Interpolation with Transformer.* CVPR 2022. https://arxiv.org/abs/2205.07230
10. Z. Chi et al. *Error-Aware Spatial Ensembles for Video Frame Interpolation.* arXiv 2022. https://arxiv.org/abs/2207.12305
11. M. Plack et al. *Frame Interpolation Transformer and Uncertainty Guidance.* CVPR 2023. https://studios.disneyresearch.com/2023/06/04/frame-interpolation-transformer-and-uncertainty-guidance/
12. J. Jeong et al. *SNM-VFI: Symmetric Nonlinear Motion-Guided Generative Video Frame Interpolation.* arXiv 2026. https://arxiv.org/abs/2608.13460
