# Research log

A dated record of what was run, what was observed, and what was decided, so results can be
reproduced and claims in the report can be traced to evidence. Code and file-format changes are
in [CHANGES.md](CHANGES.md); this file records experiments, checks, and reasoning.

Each entry says what is **verified** (checked with evidence), **not verified**, and what is **next**.

---

## 2026-10-12 — Environment, data, flow cache, first review (Adriana)

### 1. Environment
- Hardware: NVIDIA GeForce RTX 5090 (32 GB), Windows 11.
- Python 3.12 venv at `rtx4900/.venv` (gitignored). The default system Python is 3.14, which the README
  does not recommend (it lists 3.10-3.12), so 3.12 was used.
- PyTorch 2.11.0+cu128; `torch.cuda.is_available()` is True.
- Dependencies from `requirements.txt` installed unchanged. Resolved versions (`pip freeze`, key ones):
  torch 2.11.0+cu128, torchvision 0.26.0+cu128, numpy 2.5.2, opencv-python 5.0.0.93, scipy 1.18.1,
  huggingface_hub 2.2.0, lpips 0.1.4, matplotlib 3.11.2, einops 0.8.2, safetensors 0.8.0, Pillow 12.3.0.
  `requirements.txt` itself is unpinned; to reproduce exactly, install these versions.
- SEA-RAFT weights: HuggingFace `MemorySlices/Tartan-C-T-TSKH-spring540x960-M`, revision
  `eb97ef34ba5d856c3fa2cdcd073150c057ac8b69` (the commit that was downloaded; `load_searaft` does not pin it,
  so a later upstream update could change the weights).
- Code base: all runs in this log used repo HEAD `41d5bdd` plus the uncommitted edits listed in CHANGES.md.
  Nothing is committed yet, so a commit hash can't be cited for these results.
- Windows: DataLoader scripts need an `if __name__ == "__main__":` guard (see CHANGES.md).
- Diagnostic scripts used for sections 4, 8 and 9 are in `scripts/diagnostics/` (first run from a temp
  folder, then moved into the repo and re-run to confirm identical output).

### 2. Data
- Vimeo-90K triplets unzipped at `CSC490/vimeo_triplet`: 51,313 train and 3,782 test triplets
  (55,095 total; 448x256 frames `im1/im2/im3.png`).
- Not verified: the data download was not checksummed against the official release.

### 3. Flow cache (proposal step 1)
- Frozen SEA-RAFT, checkpoint `MemorySlices/Tartan-C-T-TSKH-spring540x960-M` (HuggingFace), `--scale 1`.
  F0->1 and F1->0 estimated from `im1`/`im3` only (the true middle frame is never an input).
- Command: `python scripts/cache_flows.py --vimeo_root ../vimeo_triplet --cache ../flows`
  (a 64-triplet smoke test preceded it). Output `CSC490/flows/<seq>/<clip>/flow.npy`,
  float16, 4x256x448 = `[F01, F10]`. Log: `CSC490/cache_flows.log`.
- **Completed** (exit code 0): `flow.npy` present for 55,095/55,095 triplets (51,313 train + 3,782 test).

### 4. Cache verification (on the finished part, 42,240 files at the time)
Script: random sample of 300 finished triplets (seed 0; the last 200 written were excluded because
they could be mid-write), plus a file-size check on all finished files.

| Check | Result |
|---|---|
| File sizes | All 42,240 files exactly 917,632 bytes (expected 4x256x448x2 + 128 header). No truncated files. |
| Content | 0/300 bad: correct shape and dtype, finite, not all zero. |
| Magnitude | Mean `|F01|` 6.52 px; worst-case max 59.6 px. |
| Forward-backward consistency | Median cycle error 0.058 px. |
| Direction / sign convention | Photometric L1 of I0 vs warp(I1, +F01): 0.0168. No warp: 0.0581. Warp with -F01: 0.0761. +F01 was best in 300/300 frames. F10 equivalent: 0.0165. |

Interpretation: the cached flows are internally consistent and point the way the splatting code
assumes (sample of 300, not exhaustive). The sign-convention test rules out a flipped-flow bug as a
cause of any later A-vs-B result.

**Re-verification after the cache completed** (same checks, new random samples of 300, seed 0):

| Check | Full set (55,095) | Test split only (3,782) |
|---|---|---|
| File sizes | all 917,632 bytes | all 917,632 bytes (same scan) |
| Bad files in sample | 0/300 | 0/300 |
| Mean `|F01|` / worst-case max | 6.41 px / 59.6 px | 6.00 px / 115.0 px |
| Median cycle error | 0.055 px | 0.048 px |
| Photometric L1: +F01 / no warp / -F01 | 0.0167 / 0.0573 / 0.0749 | 0.0172 / 0.0552 / 0.0738 |
| +F01 beats no warp, beats -F01 | 300/300, 300/300 | 300/300, 300/300 |

The test split behaves like the training data. Its worst-case flow (115 px) is about twice the training
sample's, so it contains at least one very fast-motion frame; worth looking at in the error analysis.
The checks are on samples, not every file; all file sizes were checked.

**Not verified:** the splatting output itself (warped midpoint images have not been inspected for holes or ghosting);
the uncertainty code (written, never run).

### 5. Code review (read-only, nothing run or changed)
Reviewed `splatting.py`, `inputs.py`, `unet.py`, `metrics.py`, `vimeo90k.py`, `train_generator.py`,
`cache_flows.py`. No bug found that invalidates a run. Findings:

1. **Unnormalized flow input to Model B** (`inputs.py`): raw pixels (up to ~60 px) beside images in [0,1].
   *Hypothesis:* this slows or degrades B. *Status: untested.* Test as a variant (see Plan).
2. **Validation split:** last 2,000 train-list triplets = 4 sequence folders; only folder `00075` straddles
   the boundary (`00075/0678` train, `00075/0679` val). Small leak; the proposal asks for grouping by
   source sequence.
3. **Reproducibility:** `splat` uses CUDA `index_add_` (atomic float adds), so a matched seed does not give
   bit-identical runs. Small A-vs-B differences should not be over-read.
4. **Minor:** `splat` divides by `weight + 1e-8` while weights are `exp(-20 * error)`; pixels with mean
   photometric error above ~0.85 would darken slightly. Rare.
5. **Missing:** LPIPS is not in `metrics.py` (required by the proposal). `inference/compare.py` and
   `common.py` were not reviewed.

### 6. Teammate result: Sintel flow figure (Rahul)
Figure showed SEA-RAFT EPE of 0.08, 0.31, 0.21 px on Sintel frames with predicted uncertainty maps.
**Caveat:** our checkpoint was trained on Sintel (and Spring and KITTI), so these are seen-data numbers,
far below SEA-RAFT's published Sintel results, and cannot support "good flow baseline" on unseen data.
The proposal requires disclosing this overlap. Vimeo-90K has no ground-truth flow, so flow EPE cannot be
measured there. Use A-vs-B reconstruction metrics as the evidence that flow helps.

### 7. Decisions
- **Baseline before change.** Train unmodified A and B first (same seed, steps, batch size), compare on the
  **test split**, save results; only then test variants one at a time, as opt-in flags that default to the
  old behaviour. Each run gets its own directory (`runs/A`, `runs/B`, `runs/B_flownorm`, ...).
- **Uncertainty cache** added as optional and separate (`--unc`, `unc.npy`) so A/B are unaffected. See CHANGES.md.

### 8. Uncertainty cache: 64-triplet test (found and fixed a bug)
Run: `cache_flows.py --unc --limit 64` on the first 64 train triplets; checks in a scratch script.

| Check | First version | Fixed version |
|---|---|---|
| Format | `2x256x448` float16, finite, no overflow | same |
| `flow.npy` untouched (MD5, 64 files) | identical | identical |
| `estimate_flow` vs `estimate_flow_unc` flow | max diff 0.0 | max diff 0.0 |
| Cached vs recomputed uncertainty | max diff 0.001 | max diff 0.004 (fp16 rounding) |
| Higher uncertainty at motion boundaries (top-5% vs bottom-50% flow-gradient pixels) | **0/64 frames**, diff -0.58, r = -0.32 | **64/64 frames**, diff +0.19, r = +0.43 |

Cause: the first version averaged the raw unclamped `log_b` channels and ignored the mixture weights.
SEA-RAFT's output is a two-component Laplace mixture; upstream's `get_heatmap` clamps the components
differently and weights them by softmax. Fixed to match upstream (details in CHANGES.md). The faulty
64 files were deleted and regenerated. The refactor of `estimate_flow` did not change the flow (diff 0.0).

Interpretation: the map is now near zero in most places and high at motion boundaries and in a blocky
low-confidence region, like Rahul's Sintel figure. **Still not verified:** that it predicts actual flow
error. The boundary check uses flow-gradient as a proxy, not ground truth. Check against Sintel ground
truth (seen-in-training caveat applies) before using it as a selector input.
The full `--unc` pass has **not** been run.

### 9. Pilot training (1,000 steps) and no-learning reference PSNRs
Purpose: measure speed and sanity-check training before choosing the baseline step budget. **Pilot only;
these checkpoints (`CSC490/runs_pilot/`, outside the repo) are not baselines and must not be compared
in the report.** Command (per model, unmodified code and defaults, seed 0):
`python scripts/train_generator.py --model {A,B} --vimeo_root ../vimeo_triplet --cache ../flows --out ../runs_pilot --steps 1000 --val_every 500 --workers 8`.
Log: `CSC490/pilot.log`. Validation = last 2,000 train-list triplets (full 256x448 frames).

| | Model A (6 ch) | Model B (16 ch) |
|---|---|---|
| Parameters | 7.70M | 7.71M |
| L1 at step 100 / 500 / 1000 | 0.0497 / 0.0386 / 0.0337 | 0.1146 / 0.0776 / 0.0590 |
| Val PSNR at step 500 / 1000 | 25.12 / 26.04 dB | 19.68 / 22.66 dB |
| Wall time for 1,000 steps (incl. startup, 2 validations) | 156 s | 166 s |

Speed: about 6 steps/s for both, so 100k steps is roughly 4.5 h per model (extrapolated, not measured).

**No-learning reference PSNRs** on the same 2,000 validation triplets (scratch script, no training):

| Prediction | PSNR |
|---|---|
| I0 alone | 22.82 dB |
| avg(I0, I1) | 25.45 dB |
| splat w0 only / w1 only | 31.72 / 31.70 dB |
| **avg(w0, w1)** (splatted midpoint images, no learning) | **33.22 dB** |

Input scales seen by the first conv (one val batch): images mean 0.40 / std 0.25; flow mean |x| 2.8 /
std 3.9 / max 24 px.

**Observations (verified):**
- The splatting pipeline works: warping alone gives 33.2 dB, 7.8 dB better than averaging frames, and
  the flows are good enough to carry real information. Strong evidence the splatting/flow code is not the problem.
- After 1,000 steps B (22.66 dB) is *below* the trivial frame average (25.45 dB) and 10.6 dB below its
  own input `avg(w0, w1)`. A (26.04 dB) has only just passed the frame average. So B has not yet learned to use
  inputs that already contain a 33 dB answer.
- B's loss starts much higher than A's (0.115 vs 0.050 at step 100).

**Hypotheses (NOT tested):**
1. *Input scale.* Flow channels (std ~3.9, up to ~60 px in the full cache) next to images (std ~0.25) swamp the
   first conv, slowing optimization of B early on. Supported by the high initial B loss; not proven.
2. *No residual path.* The U-Net outputs RGB directly with no skip from the warped inputs, so B must learn
   to reproduce a 33 dB image from scratch. This applies to A and B equally by design (matched backbone),
   and may simply need more steps.
3. *Just slower early.* B has more input channels and may catch up with the full budget.
These are not mutually exclusive. A 1,000-step single-seed pilot cannot say which holds, or what the end
result will be. **Do not conclude B < A from this.**

**Also noted:** `avg(w0, w1)` at 33.2 dB is a free, training-free "flow-warping" baseline; include it as a row
in the final comparison (alongside A, B and AMT). A learned model that cannot beat it needs explaining.

### 10. Diagnostic pilot: design (written BEFORE results)
Question: why is B far behind A at 1,000 steps (section 9), and does input scaling matter?
Arms (all seed 0, 4,000 steps, validation every 1,000, same data/cache/validation split, `--workers 8`):

| Arm | Command differences | Tests |
|---|---|---|
| `A` | `--model A` | reference; same budget |
| `B` | `--model B` (flow_scale 1.0) | the as-specified baseline at pilot scale |
| `B_flow20` | `--model B --flow_scale 20` | only change vs `B`: flow channels divided by 20 |

20 was chosen because flow std is ~3.9 px (mean |x| 2.8, max ~24 on a batch) so /20 brings typical values
near the image scale (~0.2) without clipping; it was not tuned. Output: `CSC490/runs_diag/{A,B,B_flow20}/`
(outside the repo), log `CSC490/diag.log`.

**Predictions (recorded in advance):**
- H1 (input scale is the main cause): `B_flow20` is clearly ahead of `B` at every checkpoint and moves toward or above A.
- H3 (B is just slower early): `B` and `B_flow20` are similar, both improving faster than A, and the gap to A narrows.
- H2 (no residual path): both B arms stay well below the 33.2 dB `avg(w0,w1)` reference even at 4,000 steps.
- Not distinguishable from this pilot: more than one cause at once; behaviour at 100k steps; seed noise (1 seed).
Decision rule: if `B_flow20` beats `B` by a clear margin (say > 1 dB at step 4,000), treat input scaling as a
real effect and run it as a documented variant alongside the baseline; if not, do not change the model for
this reason. The unmodified A and B baselines are run regardless (the proposal requires them).

**Results** (validation PSNR in dB, last 2,000 train-list triplets; 1 seed; exit code 0, no errors):

| Step | A | B (raw flow) | B_flow20 | B_flow20 − B | B_flow20 − A | B − A |
|---|---|---|---|---|---|---|
| 1,000 | 26.81 | 22.81 | 30.57 | +7.76 | +3.76 | −4.00 |
| 2,000 | 28.56 | 25.17 | 31.31 | +6.14 | +2.76 | −3.38 |
| 3,000 | 29.28 | 28.00 | 31.45 | +3.45 | +2.18 | −1.28 |
| 4,000 | 29.80 | 29.06 | 32.21 | +3.15 | +2.41 | −0.74 |

Reference with no learning: avg(w0, w1) = 33.22 dB (section 9). Time: 539 s (B), 542 s (B_flow20), 509 s (A) for
4,000 steps including 4 validations, about 7.4-7.9 steps/s, so 100k steps is roughly 3.8 h per run (extrapolated).

**Reading against the predictions:**
- **H1 (input scale) supported.** B_flow20 is ahead of B at every checkpoint, by 3.1 dB at 4,000 steps, far over the
  >1 dB decision threshold and over the run-to-run noise measured below. It is also ahead of A by 2.4 dB.
- **H3 (just slower early) also contributes, but is not the whole story.** The raw-flow B gap to B_flow20 shrinks
  (7.8 -> 3.1 dB) and its gap to A shrinks (-4.0 -> -0.7 dB), so raw-flow B is catching up. At this budget it is
  still below A and below B_flow20; whether it converges to the same level by 100k steps is unknown.
- **H2 (no residual path) not resolved.** B_flow20 is still 1.0 dB *below* the training-free avg(w0, w1) at 33.22 dB
  after 4,000 steps, but it was still improving (+0.76 dB over the last 1,000 steps), so it may cross it later.
  A learned model that stays below this free baseline would need explaining.
- The 1-seed differences between B and A at 4,000 steps (-0.74 dB) are within noise (below) and should not be
  read as "A beats B".

**Run-to-run noise (measured, not controlled):** the earlier 1,000-step pilot used the same seed and settings but
`--val_every 500`. Compared with this pilot at step 1,000: B 22.66 vs 22.81 dB; A 26.04 vs 26.81 dB (0.15 and
0.77 dB). Likely causes, **not verified**: the validation pass advances the random-number state, so runs with different
validation schedules see different shuffles afterwards, plus non-deterministic CUDA kernels. At step 100, B's loss
was identical in both runs (0.1146), so early training is reproducible and divergence builds up. Baseline A and B
will use the same schedule, so they share shuffles, but differences under ~1 dB at small budgets should still not be
over-interpreted without more seeds.

**Not tested / limits:** 4,000 steps only; one seed; the divisor 20 was not tuned (other scalings, or
normalizing by per-channel std, might do better or worse); `B_flow20` and `B` also differ in nothing else, so the
+3.1 dB is attributable to the scaling, but not to anything about *why* (e.g. optimization conditioning vs. the
first conv's effective learning rate). Training loss values printed every 100 steps are single-batch and noisy;
use validation PSNR.

**Decision (per the rule above):** treat input scaling as a real effect. Run `B_flow20` at the full budget as a
documented third model next to the as-specified A and B. In the report, the headline B result must say which flow
input it used; the proposal's "matched training" still holds (same backbone, steps, seed), with B_flow20 reported
as a preprocessing variant of B, not hidden inside it.

### 11. Full training runs (100k steps)
Code: commit `a4e0084` on branch `adriana/flow-cache-and-diagnostics` (runs started 21:09 Oct 12, after the
21:05 commit; working tree clean, so this is the exact code). Three runs, one after another, seed 0, batch 16,
Adam lr 1e-4 constant, L1, 100,000 steps, validation every 2,000 steps on the last 2,000 train-list triplets,
`best.pth` chosen by validation PSNR. Command (Git Bash form; PowerShell form is equivalent):
`python scripts/train_generator.py --model {A,B,B} --name {A,B,B_flow20} --flow_scale {1,1,20} --vimeo_root ../vimeo_triplet --cache ../flows --out runs --steps 100000 --seed 0 --workers 8`.
Logs `CSC490/baseline_{A,B,B_flow20}.log`; checkpoints and `config.json` in `runs/{A,B,B_flow20}/` (gitignored).
Wall time 3 h 09 min (A), 3 h 22 min (B), 3 h 22 min (B_flow20), from file timestamps.

| Model | Best val PSNR | Val PSNR at step 100k |
|---|---|---|
| A (image only, 6 ch) | 33.690 | 33.620 |
| B (raw flow, 16 ch) | 33.613 | 33.322 |
| B_flow20 (flow / 20) | **34.663** | 34.608 |

Validation PSNR fluctuates by a few tenths of a dB between consecutive checkpoints (e.g. B: 33.61 at 98k, 33.32
at 100k), so `best` is partly noise-selected; the test results below are the ones to report.

### 12. Test-set comparison (3,782 official test triplets)
`inference/compare.py --split test --cache ../flows` run three times (A vs B, A vs B_flow20, B vs B_flow20),
reports in `inference/results/final_*/report.html` plus `summary.json` and `per_sample.csv` (gitignored; copy them
if they must be shared). PSNR/SSIM are per-triplet means; LPIPS is AlexNet. Confidence intervals are bootstrap
over triplets (5,000 resamples), p-values Wilcoxon signed-rank. Checkpoints = best-validation `best.pth`.
Flows come from the cache; the test split was not used for any decision before this run (choice of
`flow_scale` 20 and of the runs was made on validation numbers).

| Method | PSNR (dB) | SSIM | LPIPS (lower better) |
|---|---|---|---|
| Average of I0, I1 (no learning) | 25.61 | 0.7553 | 0.0989 |
| Warp blend = avg of splatted images (no learning) | 32.96 | 0.9521 | 0.0411 |
| A | 33.51 | 0.9455 | 0.0422 |
| B (raw flow) | 33.40 | 0.9546 | 0.0323 |
| **B_flow20** | **34.39** | **0.9611** | **0.0262** |

Paired differences (95% CI over triplets; "win" = fraction of triplets where the second model is better):

| Comparison | PSNR | SSIM | LPIPS |
|---|---|---|---|
| B − A | −0.108 dB [−0.154, −0.060], win 39% | +0.0091 [+0.0080, +0.0104], win 59% | −0.0099 [−0.0112, −0.0087], win 57% |
| B_flow20 − A | +0.879 dB [+0.833, +0.930], win 78% | +0.0156 [+0.0144, +0.0168], win 93% | −0.0160 [−0.0173, −0.0147], win 86% |
| B_flow20 − B | +0.987 dB [+0.958, +1.015], win 97% | +0.0065 [+0.0063, +0.0066], win 99% | −0.0061 [−0.0064, −0.0058], win 82% |

(In the third report `compare.py` still labels the row "B−A"; there it means B_flow20 − B.)

**By motion** (A vs B_flow20, quartiles of mean |F01| per triplet; PSNR gain of B_flow20 over A):

| Motion quartile | 0.04-3.0 px | 3.0-5.0 px | 5.0-7.3 px | 7.3-61.6 px |
|---|---|---|---|---|
| A / B_flow20 PSNR | 33.74 / 34.06 | 33.94 / 34.47 | 34.09 / 34.74 | 32.25 / 34.28 |
| Gain [95% CI] | +0.32 [0.27, 0.38] | +0.53 [0.47, 0.59] | +0.64 [0.58, 0.70] | **+2.02 [1.88, 2.17]**, win 92% |

**By flow inconsistency** (fraction of pixels failing a forward-backward check, a heuristic occlusion proxy, not
ground truth; quartiles from least to most): gain +1.35, +0.73, +0.73, +0.71 dB, all CIs above 0.

**Cost** (RTX 5090, 448x256, from `compare.py` benchmark, mean of 30 iterations): A 4.6 ms, 218 fps, 199 MB peak.
B 7.7-8.0 ms generator (includes ~4.8 ms splatting) + 38 ms SEA-RAFT = ~45.7 ms end to end, 21.9 fps, ~940 MB peak.
B_flow20 costs the same as B. SEA-RAFT is 83% of B's end-to-end time. Parameters: A 7.70M, B 7.71M, SEA-RAFT 19.7M.

**Per-triplet analysis** (A vs B_flow20, from `per_sample.csv`; computed here, not in the report):
- B_flow20 beats A in 78% of triplets; A beats it in 22%, but by more than 1 dB in only 2.3% and by more than
  3 dB in 0.1% (worst −4.3 dB). B_flow20 beats A by more than 3 dB in 7.5% (best +15.6 dB, always at large motion, 18-51 px).
- Benefit correlates with motion magnitude (Pearson r = +0.64) and only weakly with the occlusion proxy (r = −0.12).
- **Oracle triplet-level selection** between A and B_flow20 would reach 34.485 dB, only **+0.098 dB** over B_flow20 alone.

**Interpretation, against the earlier hypotheses:**
- *H1 (input scale matters): supported.* Dividing the flow input by 20 improves B by +0.99 dB on test (CI [0.96, 1.02]),
  97% of triplets, on all three metrics. The effect shrank from +3.1 dB at 4k steps to about +1.0 dB at 100k: part of
  the early gap was slow optimisation (H3), and the rest persists.
- *Does explicit motion help? Yes, but only in the scaled variant, and mostly for large motion.* A is as good as raw-flow
  B on PSNR (A is higher by 0.11 dB; B is better on SSIM and LPIPS), so the as-specified B does not clearly beat the
  image-only model on PSNR. B_flow20 beats A by 0.88 dB overall and by 2.0 dB in the fastest-motion quartile, where A
  drops by ~1.8 dB while B_flow20 holds steady. At small motion the gain is 0.3 dB.
- *Training-free baseline:* the warp blend (32.96 dB) is beaten by A (+0.55), B (+0.44) and B_flow20 (+1.43), but has
  better SSIM/LPIPS than A and similar SSIM to B, so the learned models' PSNR edge is modest.
- *Selector idea (proposal section 2):* on natural SEA-RAFT flows, flow guidance rarely hurts and hurts little, and a
  per-triplet oracle gains only 0.1 dB. This is weak support for a learned gate **at the whole-image level on clean
  data**. Not tested: a spatial (per-pixel or per-patch) oracle, which could have more headroom; the controlled
  flow-corruption experiments in the proposal, where guidance would hurt far more. Novelty also remains unverified.

**Caveats (important for the report):**
- **One seed per model.** The confidence intervals reflect variation across test triplets only, not training
  randomness. Earlier pilots showed run-to-run differences of 0.15-0.8 dB at 1,000 steps. The B_flow20 vs A and
  B_flow20 vs B gaps (~0.9-1.0 dB) are larger than that noise but should still be confirmed with more seeds; the
  B vs A difference (0.11 dB PSNR, mixed sign across metrics) is **not** distinguishable from seed noise.
- `B_flow20` is a preprocessing variant of B chosen after seeing that raw-flow B lagged on validation; the divisor
  20 was not tuned. Report it as a variant, not as the proposal's B, and say so.
- Checkpoint selection used validation PSNR, which is noisy between checkpoints (see section 11).
- Validation split not yet aligned to sequence folders (one folder straddles the boundary); effect expected small.
- Uncertainty maps (`--unc`) were not used in any of these runs.
- SEA-RAFT checkpoint was trained on Sintel/Spring/KITTI, not Vimeo; Vimeo has no ground-truth flow, so flow error
  itself is not measured, only its downstream effect on reconstruction.

### 13. Verification of merged `main` (2026-10-13, commit `1c574c6`, PR #1)
After merging PR #1 (which also brought in George's SEA-RAFT smoke test), the code on `main` was exercised end to
end on the final checkpoints. Outputs went to a scratch folder; no tracked file was modified.

| Check | Result |
|---|---|
| `py_compile` on all scripts, diagnostics, inference, models | OK |
| `scripts/run_sea_raft_smoke_test.py --device cuda` (output redirected with `--out_dir`) | Ran; flow shape (1080, 1920, 2); wrote `flow.jpg` |
| `verify_cache.py` (full set) | 55,095/55,095 files, one file size, 0/300 bad, +F01 best in 300/300 |
| `verify_unc.py` | Identical to the earlier test: 64/64 frames higher uncertainty at boundaries, r = 0.427 |
| `train_generator.py`, 30 steps each for A, B, B with `--flow_scale 20` (64 validation triplets, `--workers 0`) | All ran; `best.pth`, `last.pth`, `config.json` written, `flow_scale` recorded as 20.0 |
| `compare.py --split test`, A vs B_flow20 and A vs B (LPIPS and benchmark on) | **Reproduces section 12 exactly**: A 33.507 dB / 0.9455 / 0.0422; B 33.400 / 0.9546 / 0.0323; B_flow20 34.386 / 0.9611 / 0.0262 (PSNR / SSIM / LPIPS) |
| `interpolate.py` with B_flow20: `--frames`, `--input_dir`, `--video` | All three modes ran; 3 input frames gave 5 output frames; video 30 fps -> 60 fps; two-frame output on triplet 00001/0389 scored 38.33 dB against the real middle frame (one sample, a smoke check, not a result) |

Notes: the smoke-training PSNRs after 30 steps (17-21 dB) only show the loop runs, not model quality. Not tested:
the optional `--unc` pass over the full dataset (still not run), CPU/MPS devices, and multi-worker training on the
merged code (the real runs used 8 workers on the earlier commit; the smoke runs used 0).

### Plan (in order)
1. ~~Let the flow cache finish; re-verify.~~ Done, see section 4.
2. ~~64-triplet `--unc` test~~ done (section 8). Remaining: check the uncertainty against Sintel ground truth
   (expected: higher where flow error is higher), then the full `--unc` pass. Not yet done.
3. ~~Short pilot~~ and ~~diagnostic pilot~~ done (sections 9-10). Raw-flow B lags A early; dividing the flow input by 20
   gives +3.1 dB at 4k steps. Speed ~7.5 steps/s (~3.8 h per 100k-step run).
4. ~~Train A, B, B_flow20 and compare on test~~ done (sections 11-12). Original wording for reference: train baseline A and B (flow_scale 1.0) and the variant B_flow20 (`--name B_flow20 --flow_scale 20`), same seed
   and 100k steps; run `inference/compare.py`; save the report. The earlier blocker (inference ignoring the flow
   scale) is fixed and tested, see CHANGES.md; `compare.py` takes two checkpoints at a time, so the three models
   need two or three invocations (e.g. A vs B, then A vs B_flow20, same `--split test --cache`).
5. Remaining variants, one change each: (b) sequence-aligned validation split; any other scalings.
6. Add LPIPS; literature review on the selector idea (novelty unverified; closest work is refs 10-12).

### Next steps proposed after section 12 (not started)
1. More seeds for A, B and B_flow20 (about 3.3 h per run, so ~20 h for two more seeds each) or a shorter
   budget per seed, to put real error bars on the B_flow20 vs A gap and settle B vs A.
2. Spatial oracle / learned gate: per-patch best-of-(A, B) headroom, then the benefit-supervised selector with
   controlled flow corruptions from the proposal, which is where guidance should hurt most.
3. Sintel ground-truth check of the SEA-RAFT uncertainty, then the full `--unc` pass.
4. Look at the failure examples in the reports (large motion where A collapses, and the few triplets where
   B_flow20 loses by 3-4 dB); AMT reference model; sequence-aligned validation split; LPIPS is already in `compare.py`.

### Open questions
- Is a single seed enough? A small A-vs-B gap may be within run-to-run noise; consider more seeds.
- Does B actually beat A, and where (occlusions, fast motion, thin structures)? Not yet measured.
