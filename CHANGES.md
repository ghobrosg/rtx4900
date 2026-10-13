# Change log

Notable changes to the project code, newest first. Add an entry whenever you change behaviour,
file formats, or defaults, so results from different runs stay comparable.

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
- Not yet verified against Sintel ground truth that `log_b` correlates with actual flow error.
  Do that before using it as a selector input.
