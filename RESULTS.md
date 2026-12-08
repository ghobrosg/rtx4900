# Final results

Every claim the poster and the report make, with its numbers, where the evidence is, and the section of [RESEARCH_LOG.md](RESEARCH_LOG.md) that pre-registered it. If a number here disagrees with the log, the log is right; please report it.

**How to read the numbers.**
- Differences are paired: same triplets, ours minus the baseline.
- `[a, b]` is a 95% bootstrap confidence interval over triplets (2,000 resamples). An improvement is claimed only if the interval excludes zero.
- **Levels** are ATD-12K's motion-difficulty annotation: L0 easiest, L2 hardest.
- PSNR: higher is better. LPIPS, DISTS, Chamfer (line distance in px): lower is better.
- DISTS was never used as a training loss, so it is an independent check.

**Data rules.**
- ATD-12K test (2,000 triplets) was never used to choose anything.
- Thresholds were chosen on 500 held-out training triplets (`split_atd`).
- "Test set 2" is a second, untouched set of ATD-12K test triplets, kept back for confirmation (`results/final/85_confirmation_test2/names_test2.json`).
- "Test set 3" (section 94) is a third, drawn on 27 Nov from the test triplets never used anywhere in the project (`results/final/94_test3/names_test3.json`).

**Evidence folders.**
- The section 85–94 files are in `results/final/<topic>/`.
- Older results are in `results/diag_*/`, named as the log cites them.
- Folders written outside the repository on the machine that ran them (`diag_e88` … `diag_e95`) map to `results/final/` as listed in each row below.

## 1. Final method: uncertainty-guided sketch repair (sections 85–94)

**Pipeline (frozen 12 Nov, unchanged since).**
1. Our interpolator AMT-S crop-512 (`checkpoints/AMT-S_crop512/last.pth`) predicts the middle frame.
2. AMT's own uncertainty, U = |frame-0-only output − frame-1-only output|, is Gaussian-smoothed (σ 4) and thresholded at t = 0.0293 to give a soft mask.
3. Inside that mask we paste ToonCrafter's frame, guided by a sketch of the middle drawing. ToonCrafter's frame is the per-pixel median of seeds 123, 7 and 2024.
4. A drift gate (d = 0.0206) falls back to AMT alone when ToonCrafter redraws the scene.

The pipeline runs at ToonCrafter's 512×320 crop.

| Claim | Result | Section | Evidence |
|---|---|---|---|
| **Confirmed on untouched test set 2** (simulated sketch) | vs AMT: L0 +0.16 [−0.60, +0.95], L1 **+1.51 [+0.96, +2.08]**, L2 **+2.29 [+1.59, +3.02]** dB; L2 DISTS **−0.0137 [−0.0188, −0.0089]**. P-85k/l/m hold. | 85 | `final/85_confirmation_test2/score_primary.txt` |
| **Replicated on untouched test set 3** (92 new triplets, drawn 27 Nov, frozen pipeline unchanged) | vs AMT: L0 **+1.02 [+0.33, +1.69]**, L1 +1.18 [−0.05, +2.18], L2 **+2.02 [+1.50, +2.58]** dB; L2 DISTS **−0.0061 [−0.0100, −0.0025]**. P-94d holds. | 94 | `final/94_test3/score_94_frozen_gated.txt` |
| Development test set (where it was built) | L0 +0.21, L1 +1.41, L2 +2.97 dB; falling-Alice frame 20.5 → 24.3 dB | 85 | `final/85_compositing_test1/score_85g_frozen.txt` |
| **Works with real animators' sketches** (Anita dataset, 90 triplets, 10 works, unseen by every model) | hardest third vs AMT: raw sketch **+1.28 [+0.41, +2.19]**, sketch through Anime2Sketch **+1.14 [+0.56, +1.79]** dB, DISTS better for both; within 0.4 dB of the simulated sketch. P-92a/b/c hold; P-92d fails (easiest third −0.8 dB, CI [−3.5, +0.9]). | 92 | `final/92_anita_real_sketches/` |
| Transfers to a second interpolator (RIFE 4.26 + our recipe, test set 2) | L2 **+2.47 [+1.70, +3.23]** dB, DISTS −0.0046 [−0.0086, −0.0008] | 86 | `final/86_rife_budget/score_rife_test2.txt` |
| Sketch budget: how much of the frame to replace | about 11% of a hard frame already gives +2.1 dB; t = 0.0293 replaces 6 / 12 / 21% of L0 / L1 / L2 frames | 86 | `final/86_rife_budget/budget_curve.txt` |
| Samples per frame | L2 vs AMT, test set 2: +0.84 (1 sample), +2.29 (3), +2.85 (8) dB; 8 vs 3: +0.56 [+0.01, +1.06], DISTS flat. About 20 s per sample. | 88, 88b | `final/88_samples_curve/` |
| Clip demo: the gate protects against generator flicker | descriptive | 89 | `final/89_clip/clip_scores.txt` |

**Limits, measured:**
- **Compositing does not beat ToonCrafter alone on average.** On test set 2 the composite is −0.41 dB vs ToonCrafter alone at L2 (CI includes 0) and +0.99 dB at L0. What compositing adds is safety: easy frames and backgrounds keep AMT's pixels.
- **Second source (Sakuga) replicates only partly.** PSNR replicates (+1.2 dB hardest third, +1.5 dB middle), but the DISTS gain on the hardest third misses significance, so P-86d fails. The drift gate switched the generator off on 23 of 30 hard Sakuga frames.
  - Section 87 tested a fix (a static-pixel gate): +1.05 dB over the old gate on fresh Sakuga frames.
  - Its DISTS test missed significance, so the fix is not adopted.
  - Evidence: `final/86d_87_sakuga/`.
- **Our own quick tracings fail.** These are 10 traced drawings by one person, tested on hard frames.
  - Raw: −1.76 dB vs AMT. Thinned or run through Anime2Sketch: still −1.5 to −1.8 dB (`final/90_hand_pilot/`).
  - A learned sketch translator narrows the gap (+1.07 [+0.68, +1.48] dB over the raw tracing) but still loses to AMT (−0.69 [−1.64, −0.08]).
  - With near-perfect synthetic tracings the translator only ties AMT (+0.03 [−0.49, +0.52]). P-91b, c, d and e fail (`final/91_translator/`).
  - Real professional line art (row above) works.
- **Anita is gated conservatively (exploratory, seen after scoring, not tuned).** ToonCrafter alone beats the composite on Anita's hardest third (e.g. 18.6 vs 16.7 dB with the raw sketch), so the gate keeps too much of AMT there.
- **Scope:** 512×320 only. Sketches must be clean line art.

**Post-freeze follow-ups (section 93, Rahul's trials, 27 Nov; test set 2 reused for the fourth time).** Both are negative under their pre-registered rules; the pipeline above is unchanged.
- **Half-size AMT pass (93a):** +0.64 dB at L2 for AMT alone, but only **+0.18 [+0.08, +0.29]** dB on the full pipeline, below the pre-registered +0.2 dB (P-93a fails; no cost at L0, DISTS unchanged). The two fixes act on the same large-motion pixels.
- **AMT-anchored ToonCrafter (93b):** vs the pipeline without the gate, L2 **+0.26 [−0.09, +0.64]** dB (P-93d fails). Against the gated pipeline it is +0.47 [+0.03, +0.97], but removing the gate alone accounts for +0.21 of that. Exploratory: better at L0 (+0.31 [+0.05, +0.61]) and on DISTS at L0 and L1.
- **The three changes together, on fresh test set 3 (section 94):** L2 **+0.27 [−0.04, +0.61]** dB over the frozen pipeline (P-94a fails; DISTS better, L0 no cost). Section 93 is closed as negative. The half-size pass alone gave +0.20 [+0.09, +0.31] there, consistent with 93a.
- Evidence: `final/93_teammate_trials/`, `final/94_test3/`.

## 2. Fine-tuning AMT for animation (sections 43–75)

Test set: ATD-12K test, 2,000 triplets. Comparisons are against the published AMT of the same size.

| Claim | Result | Section | Evidence |
|---|---|---|---|
| **Plain fine-tuning blurs lines, and PSNR hides it** | plain fine-tune: PSNR 29.33 (+0.45) but LPIPS 0.0838 (worse than published 0.0725), Chamfer 15.9 (published 10.2), about 69% of the real edge count | 43, 49 | `results/diag_eval*`, log section 49 |
| **The LPIPS-term recipe beats the published model on every metric, in 3 of 3 seeds** (AMT-S, lr 4e-5, 30k steps) | PSNR +0.36 to +0.39, LPIPS −0.014, Chamfer −2.2 to −2.6, all CIs exclude 0; seed std 0.019 dB | 56 | log section 56; `checkpoints/AMT-S_lpips_m1_lr4e-5_30k`, `AMT-S_head_s{1,2}` |
| Holds at larger sizes and on a second source | AMT-L and AMT-G (sections 51, 57); Sakuga and DISTS (section 60) | 51, 57, 60 | `results/diag_eval2/` |
| Loss comparison, one change at a time | LPIPS best; edge L1, line-proximity, DISTS and adversarial arms reported, including negatives | 43, 49, 62–65 | `results/diag_eval*` |
| **Larger training crops help large motion, 3 of 3 seeds** | crop 512 minus same-seed headline: L2 +0.40 to +0.47 dB, all +0.17 to +0.22 dB, LPIPS and Chamfer lower; about half is simply more pixels per step (control) | 75 | `results/diag_e75_crop512*`, `diag_e75_bs32c256` |
| **External SEA-RAFT flow in the loop adds to that, 3 of 3 seeds** | L2 +0.36 to +0.38 dB over crop 512 alone; pipeline PSNR 29.61 vs published 28.88; LPIPS 0.052 vs 0.0725 | 74, 75 | `results/diag_e74`, `diag_e75_flow_s*`; `diag_e77*` (log) |
| Crop-512 recipe on Sakuga | DISTS −0.034 [−0.036, −0.032], Chamfer −6.15, PSNR +0.085 vs published | 75 r10 | `results/diag_e79` (log) |
| Sharpness vs stray marks | the adversarial mode lowers line distance about 20% but has about 37% more stray edge pixels; a stray-edge penalty did not fix it (negative) | 65, 75 | `results/diag_e75`, `diag_e76` (log) |
| Final pipeline per size (fine-tune + half-size motion-map blend) | S 28.88 → 29.52, L 28.95 → 29.57, G 29.07 → 29.85 dB; LPIPS 0.072 → 0.053–0.055 | 56, 70, 74 | log sections 70, 74 |

## 3. Stage 1, Vimeo-90K (proposal scope, sections 1–29)

Flow-guided U-Net (B, flow ÷ 20 + flow-corruption augmentation) **34.55 ± 0.03 dB** vs image-only A **33.51 ± 0.09** (3 seeds each, 3,782 test triplets). Fine-tuning SEA-RAFT through the loss (Model C) gave no gain. Details are in the 20 Oct summary at the top of the log and in [docs/PROPOSAL_README.md](docs/PROPOSAL_README.md).

## 4. Human evaluation

There is one rating page (`scripts/human_check/`), and it has been rated by team members only. **It is a pilot, not a result,** until at least 5 outside raters complete it. Do not write "people prefer".

## 5. What not to claim

- "novel loss" or "state of the art"
- "people prefer our output"
- "compositing beats the generator" (it does not on average; it makes the generator safe to use)
- "works with any sketch": it works with clean professional line art and with Anime2Sketch-style sketches; quick tracings failed
- anything at resolutions other than 512×320 for the sketch pipeline
- "the section 93 changes improve the pipeline": on fresh test set 3 the combination's interval includes zero (+0.27 [−0.04, +0.61]); the +0.65 on test set 2 was inflated by selection
