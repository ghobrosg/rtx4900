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

### Plan (in order)
1. ~~Let the flow cache finish; re-verify.~~ Done, see section 4.
2. ~~64-triplet `--unc` test~~ done (section 8). Remaining: check the uncertainty against Sintel ground truth
   (expected: higher where flow error is higher), then the full `--unc` pass. Not yet done.
3. ~~Short pilot~~ and ~~diagnostic pilot~~ done (sections 9-10). Raw-flow B lags A early; dividing the flow input by 20
   gives +3.1 dB at 4k steps. Speed ~7.5 steps/s (~3.8 h per 100k-step run).
4. Train baseline A and B (flow_scale 1.0) and the variant B_flow20 (`--name B_flow20 --flow_scale 20`), same seed
   and 100k steps; run `inference/compare.py`; save the report. The earlier blocker (inference ignoring the flow
   scale) is fixed and tested, see CHANGES.md; `compare.py` takes two checkpoints at a time, so the three models
   need two or three invocations (e.g. A vs B, then A vs B_flow20, same `--split test --cache`).
5. Remaining variants, one change each: (b) sequence-aligned validation split; any other scalings.
6. Add LPIPS; literature review on the selector idea (novelty unverified; closest work is refs 10-12).

### Open questions
- Is a single seed enough? A small A-vs-B gap may be within run-to-run noise; consider more seeds.
- Does B actually beat A, and where (occlusions, fast motion, thin structures)? Not yet measured.
