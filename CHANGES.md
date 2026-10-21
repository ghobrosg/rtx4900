# Change log

Notable changes to the project code, newest first. Add an entry whenever you change behaviour,
file formats, or defaults, so results from different runs stay comparable.

## 2026-10-20 (late) — Frame-rate multiplier (Adriana)

| File | Change |
|------|--------|
| `inference/interpolate.py` | New `--multiplier` (2, 4, 8, 16; default 2 = the previous behaviour): the midpoint model is applied recursively (`between`, `expanded`; `doubled` kept as a wrapper). Works for a folder of frames, a video (output fps multiplied, file named `_<m>x.mp4`) and a single pair (writes all new frames and a strip when the multiplier is above 2). Non-power-of-two values are rejected with a message. |
| `scripts/diagnostics/multiplier_check.py` | New. PSNR of the recursive 4x frames against the real in-between frames of AnimeRun clips (inputs k and k+4), with a training-free time-aware warp blend, a linear blend and nearest-input baselines. RESEARCH_LOG.md section 28. |

## 2026-10-20 (night) — Animation-stage training and evaluation tooling (Adriana)

Supports RESEARCH_LOG.md sections 24-26. Defaults of every existing command are unchanged.

| File | Change |
|------|--------|
| `models/frame_interp/atd12k.py` | New. `Atd12k` dataset for the authors' `atd_12k.zip` layout (`datasets/train_10k/<triplet>/frame{1,2,3}.jpg`): frames scaled to height 540 (aspect kept; the 10,000 training triplets have mixed sizes, 6,154 are 1080p), random crops, flips and temporal reversal for training; `split_atd` holds out a deterministic 500-triplet validation subset. Tensors are made contiguous (a DataLoader collation failure otherwise). |
| `scripts/train_animation.py` | New. Animation-stage training: `--model A` (image-only) or `--model B` (live flows from a **frozen** SEA-RAFT; the unchanged SEA-RAFT weights are saved next to the generator with `config.json` kind `model_c` so `inference/` loads them automatically), starting from a Vimeo-trained generator; validation on held-out training triplets (batch 1, padding to a multiple of 8). |
| `scripts/train_flow_finetune.py` | New options `--dataset atd12k --atd_root` and `--train_parts {all,encoders,heads}` (which SEA-RAFT parameters train; BatchNorm statistics stay frozen); `--vimeo_root` is no longer required when the dataset is ATD-12K; validation pads to a multiple of 8 (a no-op for Vimeo). |
| `scripts/diagnostics/atd12k_check.py` | New. Zero-shot / trained evaluation on the 2,000 ATD-12K test triplets: PSNR, SSIM, LPIPS, PSNR on the annotated motion region, an edge-based **Chamfer distance** (Canny edges, symmetric, px), breakdown by difficulty level, paired bootstrap CIs; `--extra_gen NAME=ckpt`, `--skip_spring`. |
| `scripts/diagnostics/animerun_check.py` | The `flow` part also evaluates `runs/B_atd_{all,enc,heads}/raft_best.pth` when they exist (flow error of the tuned networks on AnimeRun). |

## 2026-10-20 — Seed summary, Sintel and AnimeRun diagnostics (Adriana)

New analysis scripts only (no training, no change to existing code or file formats). All write outside the repository and read data kept outside it (`CSC490/sintel_data`,
`CSC490/animerun_data`, both gitignored by location).

| File | Purpose |
|------|---------|
| `scripts/diagnostics/seed_summary.py` | Aggregates the `per_sample.csv` files written by `inference/compare.py` for models labelled `<base>`, `<base>_s1`, `<base>_s2`: per-seed test PSNR, mean and sample std, and the per-seed paired differences with the sign-and-std decision rule of RESEARCH_LOG.md section 17. |
| `scripts/diagnostics/sintel_flow_check.py` | EPE, outlier rates and per-pixel uncertainty quality (Spearman and sparsification curves, using `estimate_flow_unc`) of SEA-RAFT variants on 200 evenly spaced Sintel pairs per pass; `--down 0.4375` gives a Vimeo-like frame width. Reproduces the published numbers of the team's interim report. Run with `python -I`. Section 18. |
| `scripts/diagnostics/animerun_check.py` | Zero-shot AnimeRun evaluation: `flow` (EPE against ground-truth flow, colour and contour frames) and `interp` (PSNR / SSIM / LPIPS of seven methods on consecutive-frame triplets, paired bootstrap CIs, per-film breakdown). Flow files are named by their source frame (verified with a warp test). Section 20. |
| `README.md` | Results summary, status, layout and the `docs/` folder added; stale statements corrected ("Model C not implemented", validation split description, status line). |

Environment note: `gdown` 6.4.2 was installed into the local venv to download AnimeRun from Google Drive; it is **not** in `requirements.txt` because nothing in the training or
inference code needs it. Downloaded archives and extracted data are kept outside the repository and treated as untrusted (isolated Python, `zipfile` extraction of selected members only).

## 2026-10-19 — Model C: fine-tune SEA-RAFT on Vimeo through the interpolation loss (Adriana)

**Why.** The team wants the SEA-RAFT checkpoint `C-T-TSKH432x960-M` trained on Vimeo as the base for a later animation-sketch
project. Vimeo-90K has no ground-truth flow, so SEA-RAFT's own loss cannot be used; this implements the proposal's Model C
(step 4) instead. Design, predictions and results: RESEARCH_LOG.md section 16. Nothing here changes existing runs or defaults.

| File | Change |
|------|--------|
| `scripts/train_flow_finetune.py` | New. Jointly trains a Model B generator (initialised from a checkpoint) and SEA-RAFT, run live, with loss = L1 reconstruction + `lam` x mean abs deviation from a frozen copy of the initial SEA-RAFT flow. SEA-RAFT: AdamW at one tenth of the generator rate, BatchNorm statistics frozen, gradient-norm clip 1.0. `--freeze_raft` is the budget-matched control (SEA-RAFT frozen). Validates with live flows (step 0 included) and saves `best.pth`/`last.pth` (generator, same format as before), `raft_best.pth`/`raft_last.pth` (SEA-RAFT state_dict) and `config.json` with `kind: "model_c"`. Prints steps/s and peak GPU memory. |
| `models/frame_interp/vimeo90k.py` | `Vimeo(..., flows=False)` skips the cached flow and returns only `i0, i1, gt` with the same crop / flip / temporal-reversal augmentation (new function `augment_images`). Default `flows=True`: unchanged. |
| `inference/common.py` | New `load_model_c_raft(ckpt, device)`: if `raft_<tag>.pth` and a `config.json` with `kind: "model_c"` sit next to the generator checkpoint, loads that SEA-RAFT. `load_generator` stores it as `net.__dict__["raft"]` (None for every other checkpoint; kept out of the module tree so parameter counts and `state_dict()` are unchanged). `Interpolator` uses it automatically, so `interpolate.py` works on Model C checkpoints without new options. |
| `inference/compare.py` | A generator with its own SEA-RAFT uses it for its predictions and for the end-to-end timing, instead of the shared or cached flows; its default label gets " + tuned SEA-RAFT". Other models are unaffected. |
| `scripts/diagnostics/estimator_swap.py` | New. Feeds the already-trained generators live flow from different SEA-RAFT checkpoints and scales and reports warp-blend PSNR, generator PSNR, forward-backward error and distance between flows. `--scales`, `--estimators NAME=HF_ID@CFG`. Uses two calls of batch `--bs` per direction because SEA-RAFT's correlation sampler fails above a batch x feature-map size of about 131k (use `--bs 4` at scale 2). |

**Fix (19 Oct, after the final test pass).** `compare.py` timed a Model C generator end to end with the *shared* SEA-RAFT's latency (the
benchmark's `total = unet + parts["SEA-RAFT ..."]`), so Model C appeared as slow as the spring540-M pipeline (about 46 ms) although its own
scale-0 SEA-RAFT is much cheaper. The benchmark now times the generator's own flow network (`ms(lambda: flows(own, x0, x1))`) when it has one.
Re-measured: Model C 24.7 ms end to end (40.6 fps) vs 46.8 ms (21.4 fps) for B_flow20_aug. Accuracy metrics were never affected; peak memory
was already measured with the correct network. Reports `inference/results/final_*` produced before the fix carry the wrong timing for Model C.

**Tests.** Live spring540-M flows reproduce the cached-flow results exactly (so live and cached pipelines agree). A 300-step pilot ran
(batch 16, scale 0): 2.1 steps/s, 24.6 GB peak memory, SEA-RAFT weights change (flow deviation 0.07 px). A Model C checkpoint from the
pilot loaded through `compare.py` reproduces the training-time validation PSNR (33.11 dB on the last 200 triplets) and is labelled
"+ tuned SEA-RAFT". Not tested: `interpolate.py` on a Model C checkpoint from the command line; resuming a run (not supported: optimiser
state is not saved); multi-seed behaviour.

**Usage.**
```
python scripts/train_flow_finetune.py --vimeo_root ../vimeo_triplet --init_gen runs/B_flow20_aug/best.pth \
    --name C_tskh432 --raft_scale 0 --bs 16 --steps 8000 --val_every 2000          # Model C
python scripts/train_flow_finetune.py ... --name C_control_tskh432 --freeze_raft     # budget-matched control
```

## 2026-10-13 — Opt-in flow-corruption augmentation for Model B (Adriana)

**Why.** Section 14 of the log showed B and B_flow20 trust the flow almost completely and were only trained on clean
flows. The proposal's selector must beat "ordinary learned blending and augmentation", so we need a Model B trained
with corrupted flows as the baseline. Design, predictions and decision rules: RESEARCH_LOG.md section 15.

| File | Change |
|------|--------|
| `models/frame_interp/flow_aug.py` | New. `augment_flows(f01, f10, gen_dev, gen_cpu, p, sigma_max, patch_max)`: with probability `p` per sample, corrupts both flows with smooth noise (std ~ U(0, `sigma_max`) px, correlation ~16 px) or with 1-4 patches (side 32-96 px) set to a random constant vector (length ~ U(0, `patch_max`) px). Uses its own generators, so it does not change the training loader's shuffling. |
| `scripts/train_generator.py` | New opt-in `--flow_aug`, `--aug_p` (0.5), `--aug_sigma` (3.0), `--aug_patch` (24.0). Model B only (errors on A). Applied to training batches only; validation stays clean. Recorded in `config.json`. Off by default: existing runs and commands are unchanged. |
| `scripts/diagnostics/selector_headroom.py` | New `--extra NAME=path` (relative to `--runs`). In `corrupt` mode it evaluates additional checkpoints under the same sweep and corruption seeds, with a per-model table (PSNR, difference to A, win rate) and inside/outside-patch PSNR. In `oracle` mode it adds the pairs (NAME, A), (NAME, B_flow20) and (NAME, NAME_last), where NAME_last is the model's own `last.pth`. A/B/B_flow20 results are unaffected: verified identical to section 14 digit for digit. Caveat: if a run's `best.pth` is its last step (as for `B_flow20_aug`), the best-vs-last control is the same model and shows 0. |

**Tests.** At the real 256x256 crop size (600 samples): 51.2% of samples corrupted, 26% noise-type and 25% patch-type;
noise std mean 1.61 px (max 2.95), patches cover 15% of the area on average (max 35%) with vector length <= 24 px; the
noise is smooth (neighbouring-pixel difference std 0.16 vs field std 1.6); inputs are not modified in place; global
torch random state is untouched; same seed gives identical output. A 60-step training run works and writes the options
into `config.json`; `--flow_aug` with `--model A` is rejected.
(A first version of this test used 64x64 frames, where a patch covers most of the frame, and gave misleading
statistics. It was redone at the real size.)

## 2026-10-13 — Selector go/no-go diagnostics (Adriana)

New analysis scripts only; no existing code or file format changed, and no training is involved. They load
trained checkpoints from `runs/`, use the validation split, and write nothing into the repo.

| File | Purpose |
|------|---------|
| `scripts/diagnostics/selector_headroom.py` | `oracle`: per-block best-of-two-models PSNR (block sizes 1 to whole image), same-run best-vs-last controls, feature AUCs. `corrupt`: PSNR of A / B / B_flow20 / warp blend under flow corruption (smooth noise, scaling, local patches, other-triplet flow, zero flow). |
| `scripts/diagnostics/failure_cases.py` | Figures of the validation triplets where A beats B_flow20 the most and the reverse, plus `cases.csv`. |
| `README.md` | Diagnostics line updated. |

Design, predictions and results: RESEARCH_LOG.md section 14. Run from the repo root, e.g.
`python scripts/diagnostics/selector_headroom.py oracle ../vimeo_triplet ../flows`.

## 2026-10-12 — Inference reads the checkpoint's flow scale (Adriana)

**Why.** Models trained with `--flow_scale != 1` (e.g. `B_flow20`) must be run with the same scale; the inference
scripts always used 1.0, which would have silently given wrong predictions (the caveat in the entry below).
The `inference/` files are Scarf's; the user confirmed he is not editing them and `git fetch` showed no upstream commits.

| File | Change |
|------|--------|
| `inference/common.py` | New `read_flow_scale(ckpt, model_type)` reads `config.json` next to the checkpoint (default 1.0; prints a warning for a Model B with no `config.json`). `load_generator` still returns `(net, model_type)` but now also sets `net.flow_scale`. `Interpolator.__call__` passes it to `build_input`. `import json` added. |
| `inference/compare.py` | The four `build_input(...)` calls (prediction, timing, end-to-end timing) now pass `net.flow_scale`. Default display label for a scaled B becomes `Model B (flow/20)`. `--labels` still overrides. |

`inference/interpolate.py` is unchanged (it goes through `Interpolator`). Models A and any B trained at
flow_scale 1.0 behave exactly as before.

**Tests (pilot checkpoints, CUDA).**
- `compare.py --split val --limit 200` on `runs_diag/B_flow20` (config.json present) and `runs_pilot/B` (no config.json):
  32.19 dB and 22.64 dB, against 32.21 dB and 22.66 dB seen during training, so the scale is applied correctly.
  Reported label: `Model B (flow/20)`.
- `Interpolator` (live SEA-RAFT flows, 10 validation triplets): `flow_scale` 20.0 / 1.0 / 1.0 / 1.0 for B_flow20 /
  B / pilot B / A as expected; the warning printed for the config-less pilot B. (10 triplets is a smoke test;
  its PSNRs are not results.)
- At the time of this entry not tested: `interpolate.py` from the command line, and `compare.py` with LPIPS and
  benchmarking on (`--no_lpips --no_bench` were used). Both were tested later on merged `main`, see
  RESEARCH_LOG.md section 13.

**Note.** Checkpoints made before 2026-10-12 (e.g. `runs_pilot/`) have no `config.json`; they were all trained at
flow_scale 1.0, so the default is right for them.

## 2026-10-12 — Opt-in `--flow_scale`, `--name`, run `config.json`, diagnostics scripts (Adriana)

**Why.** The 1,000-step pilot showed Model B far behind Model A despite its inputs already containing a
33 dB answer (RESEARCH_LOG.md section 9). One hypothesis is that raw-pixel flow channels (up to ~60 px)
swamp the first conv. `--flow_scale` lets us test that as a controlled, single-change variant without
touching the baseline. Defaults reproduce the original behaviour exactly (dividing by 1.0 is exact).

| File | Change |
|------|--------|
| `models/frame_interp/inputs.py` | `build_input(..., flow_scale=1.0)`: divides the two flow channels fed to the network by `flow_scale` (Model B only). The splatted warps always use the unscaled flows. Model A is unaffected. |
| `scripts/train_generator.py` | New `--flow_scale` (default 1.0) and `--name` (run directory name under `--out`, default the model letter, so two B variants don't collide). Every run now writes `<run>/config.json` with all arguments. `validate` takes `flow_scale`. `import json` added. |
| `scripts/diagnostics/verify_cache.py`, `verify_unc.py`, `reference_psnr.py` | New. The checks behind RESEARCH_LOG sections 4, 8 and 9, previously in a temp folder. Paths are relative; verified to reproduce the logged numbers exactly. |
| `README.md` | Layout and usage mention the flags and diagnostics. |

**Compatibility caveat.** Checkpoints are still plain `state_dict` files, so loading is unchanged, but a model
trained with `--flow_scale != 1` must be *run* with the same value. At the time of this entry the inference
scripts did not read `config.json`; **this is fixed in the entry above** (same day).

**Windows note.** Any script using `DataLoader(num_workers>0)` needs an `if __name__ == "__main__":` guard;
without it the workers re-import the script and it hangs (this happened once during the reference-PSNR check).

## 2026-10-12 — Optional SEA-RAFT uncertainty cache (Adriana)

**Why.** SEA-RAFT predicts a per-pixel uncertainty (`log_b`, the log of a Laplace scale on the flow
error) alongside the flow. We were discarding it. It is a free per-pixel signal for the
"when does explicit motion help" analysis and for the candidate selector (proposal section 2),
so we now cache it. Models A and B do not use it, and their training is unaffected.

**What changed.**

| File | Change |
|------|--------|
| `models/frame_interp/searaft.py` | New `estimate_flow_unc(model, i0, i1)` returns `(flow, unc)`. `estimate_flow` keeps its signature and returns the same values as before (it now shares a private `_run` helper), so `inference/common.py` is untouched.  |
| `models/frame_interp/vimeo90k.py` | New `unc_path(cache, tid)` -> `<cache>/<seq>/<clip>/unc.npy`. The `Vimeo` dataset loader does **not** read it yet. |
| `scripts/cache_flows.py` | New `--unc` flag. Without it, behaviour is unchanged. With it: skips triplets that already have `unc.npy`, writes `unc.npy`, and **never overwrites an existing `flow.npy`** (so a flow cache can be extended while earlier flows stay bit-identical). |
| `README.md` | Layout and usage updated to mention `--unc` and `unc.npy`. |

**New file format.** `unc.npy`: float16, shape `2 x H x W` = `[unc(0->1), unc(1->0)]` at the input
resolution. `unc` is SEA-RAFT's own uncertainty heatmap (same formula as `get_heatmap` in
`models/SEA-RAFT/custom.py`): the flow-error model is a two-component Laplace mixture, and
`unc = sum_k softmax(logits)_k * clamp(log_b_k)`, with the large-b component clamped to
`[0, var_max]` and the small-b one to `[var_min, 0]` (both from the config; `var_min=0`, `var_max=10`
for the default checkpoint). Larger value = less certain. Computed at the model's working
resolution and area-averaged to the input resolution, as upstream does, with no value rescaling.
Cost is about 25 GB extra for all of Vimeo-90K (the flow cache itself is about 47 GB).

**Bug found and fixed during the 64-triplet test (same day).** The first version of
`estimate_flow_unc` averaged the two *raw, unclamped* `log_b` channels and ignored the mixture weights.
The 64-triplet check showed it was inverted: lower at motion boundaries in 0/64 frames (Pearson r with
flow-gradient magnitude -0.32), highest in textureless regions. It was replaced by the upstream
heatmap above. The 64 faulty `unc.npy` files (the only ones that existed) were deleted and regenerated.
After the fix: higher at boundaries in 64/64 frames (r = +0.43). No full-dataset `unc.npy` was ever
written with the faulty version.

**How to run it.**

```bash
python scripts/cache_flows.py --vimeo_root /path/to/vimeo_triplet --cache /path/to/flows --unc
```

**Caveats.**
- The 64-triplet check (flow-gradient magnitude as a proxy for motion boundaries) is not ground truth.
  It shows the map is high where flow changes sharply; it does not show it predicts actual flow error.
- The values come from the checkpoint `Tartan-C-T-TSKH-spring540x960-M`, which was trained on Sintel,
  Spring and KITTI. Do not read its Sintel uncertainty or EPE as unseen-data performance.
- Checked against Sintel ground truth on 20 Oct (RESEARCH_LOG.md section 18): for the original checkpoints the map is positive but only weakly rank-correlated with the
  true error (Spearman 0.1-0.3) while the sparsification curves are monotonic and strong; for a SEA-RAFT fine-tuned with `train_flow_finetune.py` the map degrades.
  Do that before using it as a selector input.
