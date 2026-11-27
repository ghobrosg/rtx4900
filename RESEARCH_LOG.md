# Research log

A dated record of what was run, what was observed, and what was decided, so results can be
reproduced and claims in the report can be traced to evidence. Code and file-format changes are
in [CHANGES.md](CHANGES.md); this file records experiments, checks, and reasoning.

Each entry says what is **verified** (checked with evidence), **not verified**, and what is **next**.

---

<!-- toc start -->
## Contents

The final results, each with its section, numbers and data file, are collected in [RESULTS.md](RESULTS.md). The summary just below is from 20 Oct (stage 1) and is kept as written.

**Stage 1: Vimeo-90K, flow-guided U-Net (proposal scope)**

- [Summary of findings (as of 20 Oct 2026; sections cited in brackets)](#summary-of-findings-as-of-20-oct-2026-sections-cited-in-brackets)
- [Environment, data, flow cache, first review (Adriana)](#2026-10-12--environment-data-flow-cache-first-review-adriana) · 2026-10-12
  - [1. Environment](#1-environment)
  - [2. Data](#2-data)
  - [3. Flow cache (proposal step 1)](#3-flow-cache-proposal-step-1)
  - [4. Cache verification (on the finished part, 42,240 files at the time)](#4-cache-verification-on-the-finished-part-42240-files-at-the-time)
  - [5. Code review (read-only, nothing run or changed)](#5-code-review-read-only-nothing-run-or-changed)
  - [6. Teammate result: Sintel flow figure (Rahul)](#6-teammate-result-sintel-flow-figure-rahul)
  - [7. Decisions](#7-decisions)
  - [8. Uncertainty cache: 64-triplet test (found and fixed a bug)](#8-uncertainty-cache-64-triplet-test-found-and-fixed-a-bug)
  - [9. Pilot training (1,000 steps) and no-learning reference PSNRs](#9-pilot-training-1000-steps-and-no-learning-reference-psnrs)
  - [10. Diagnostic pilot: design (written BEFORE results)](#10-diagnostic-pilot-design-written-before-results)
  - [11. Full training runs (100k steps)](#11-full-training-runs-100k-steps)
  - [12. Test-set comparison (3,782 official test triplets)](#12-test-set-comparison-3782-official-test-triplets)
  - [13. Verification of merged `main` (2026-10-13, commit `1c574c6`, PR #1)](#13-verification-of-merged-main-2026-10-13-commit-1c574c6-pr-1)
  - [14. Go/no-go tests for the selector idea: design (written BEFORE running)](#14-gono-go-tests-for-the-selector-idea-design-written-before-running)
  - [15. Flow-corruption-augmented Model B: design (written BEFORE running)](#15-flow-corruption-augmented-model-b-design-written-before-running)
  - [16. SEA-RAFT checkpoint C-T-TSKH432x960-M: zero-shot swap and Model C fine-tuning (2026-10-19)](#16-sea-raft-checkpoint-c-t-tskh432x960-m-zero-shot-swap-and-model-c-fine-tuning-2026-10-19)
  - [17. Extra seeds for A, B_flow20 and B_flow20_aug: design (written BEFORE running; 19 Oct 2026, 19:20)](#17-extra-seeds-for-a-b_flow20-and-b_flow20_aug-design-written-before-running-19-oct-2026-1920)
  - [18. Sintel check of the fine-tuned flow and of the uncertainty map: design (written BEFORE running; 20 Oct ...](#18-sintel-check-of-the-fine-tuned-flow-and-of-the-uncertainty-map-design-written-before-running-20-oct-2026-1230)
  - [19. Animation data: what was checked and the next step (20 Oct 2026, 14:00)](#19-animation-data-what-was-checked-and-the-next-step-20-oct-2026-1400)
  - [20. Zero-shot animation evaluation on AnimeRun test scenes: design (written BEFORE any result; 20 Oct 2026,...](#20-zero-shot-animation-evaluation-on-animerun-test-scenes-design-written-before-any-result-20-oct-2026-1519)
  - [21. Teammate literature report in `docs/` (pushed 20 Oct) and how it maps onto what exists](#21-teammate-literature-report-in-docs-pushed-20-oct-and-how-it-maps-onto-what-exists)
  - [22. Quick novelty check and selector headroom on animation (20 Oct 2026, 16:10)](#22-quick-novelty-check-and-selector-headroom-on-animation-20-oct-2026-1610)
  - [23. Estimator study across the 12 released SEA-RAFT checkpoints: design (written BEFORE any run; 20 Oct 202...](#23-estimator-study-across-the-12-released-sea-raft-checkpoints-design-written-before-any-run-20-oct-2026-1707)
  - [24. ATD-12K: provenance and zero-shot evaluation design (written BEFORE any result; 20 Oct 2026, 17:34)](#24-atd-12k-provenance-and-zero-shot-evaluation-design-written-before-any-result-20-oct-2026-1734)
  - [25. Animation-stage training on ATD-12K (SEA-RAFT frozen): design (written BEFORE any training; 20 Oct 2026...](#25-animation-stage-training-on-atd-12k-sea-raft-frozen-design-written-before-any-training-20-oct-2026-1945)
  - [26. Overnight queue: seeds and SEA-RAFT unfreezing for the animation stage (design written BEFORE any run; ...](#26-overnight-queue-seeds-and-sea-raft-unfreezing-for-the-animation-stage-design-written-before-any-run-20-oct-2026-2314)
  - [27. What are we improving, and where could novelty come from? (discussion; 20 Oct 2026, 23:25; nothing belo...](#27-what-are-we-improving-and-where-could-novelty-come-from-discussion-20-oct-2026-2325-nothing-below-has-been-run-except-the-one-check-marked-as-such)
  - [28. Frame-rate multiplier (suggested by the team) and a measurement of repeating the midpoint model (20 Oct...](#28-frame-rate-multiplier-suggested-by-the-team-and-a-measurement-of-repeating-the-midpoint-model-20-oct-2026-late-evening)
  - [29. Focus on animation: benchmark against published methods, then close the gap (design written BEFORE any ...](#29-focus-on-animation-benchmark-against-published-methods-then-close-the-gap-design-written-before-any-external-model-is-run-20-oct-2026-2339)

**Stage 2: adapting AMT to animation (loss study, seeds, large motion)**

- [Section 30: fine-tune a pretrained AMT on animation](#2026-10-20--section-30-fine-tune-a-pretrained-amt-on-animation-pre-registered-written-before-any-result) · 2026-10-20
- [Section 31: literature check](#2026-10-21--section-31-literature-check-web-search-abstractssnippets-only-full-papers-not-read-so-details-below-are-unverified) · 2026-10-21
- [Section 32: broader literature scan for levers that could improve results](#2026-10-21--section-32-broader-literature-scan-for-levers-that-could-improve-results-web-search-abstractssnippets-only-numbers-are-authors-self-reports-unverified) · 2026-10-21
- [Section 33: project plan](#2026-10-21--section-33-project-plan-written-before-any-of-these-experiments-deadline-not-known-to-me-so-phases-are-ordered-by-priority-not-dated) · 2026-10-21
- [Section 34: novelty assessment of the planned work](#2026-10-21--section-34-novelty-assessment-of-the-planned-work-web-search-snippets-only-full-papers-not-read-absence-of-a-hit-is-not-proof-of-absence) · 2026-10-21
- [Section 35: timing probe](#2026-10-21--section-35-timing-probe-pre-registered-exploratory-measurement-written-before-the-run) · 2026-10-21
- [Section 36: weight-space interpolation between zero-shot and fine-tuned AMT](#2026-10-21--section-36-weight-space-interpolation-between-zero-shot-and-fine-tuned-amt-pre-registered-before-any-run) · 2026-10-21
- [Section 37: flow-gated per-sample weight interpolation](#2026-10-21--section-37-flow-gated-per-sample-weight-interpolation-pre-registered-before-any-run) · 2026-10-21
- [Section 38: scan of recent methodology for a genuinely new method](#2026-10-21--section-38-scan-of-recent-methodology-for-a-genuinely-new-method-web-search-snippets-only-every-not-found-is-absence-of-evidence) · 2026-10-21
- [Section 39: deep check of candidates A, B, C](#2026-10-21--section-39-deep-check-of-candidates-a-b-c-web-search-snippets-only-abstracts-not-full-papers) · 2026-10-21
- [Section 40: candidate flagship — human-preference-aligned loss/reward for animation interpolation (literature check o...](#2026-10-21--section-40-candidate-flagship--human-preference-aligned-lossreward-for-animation-interpolation-literature-check-only-nothing-run-snippets-not-full-papers) · 2026-10-21
- [Section 41: direction change under discussion — improve ToonCrafter itself](#2026-10-21--section-41-direction-change-under-discussion--improve-tooncrafter-itself-user-request-rented-gpus-possible-feasibility-facts-only-nothing-run) · 2026-10-21
- [Section 42: external proposal ("Where to Draw Next?" — predict which extra sketch best repairs a generative cartoon i...](#2026-10-21--section-42-external-proposal-where-to-draw-next--predict-which-extra-sketch-best-repairs-a-generative-cartoon-inbetweening-checked-nothing-run) · 2026-10-21
- [Section 43: loss study on pretrained AMT-S (EISAI-style replication; pre-registered before any run)](#2026-10-21--section-43-loss-study-on-pretrained-amt-s-eisai-style-replication-pre-registered-before-any-run) · 2026-10-21
- [Section 44: novelty verification of two proposed ideas, and a correction to section 39](#2026-10-21--section-44-novelty-verification-of-two-proposed-ideas-and-a-correction-to-section-39-web-search-snippets-only-not-found--absence-of-evidence) · 2026-10-21
- [Section 45: Sakuga data source decision](#2026-10-21--section-45-sakuga-data-source-decision-user-decision-provenance-recorded) · 2026-10-21
- [Section 46: Sakuga slice, triplet building and checks](#2026-10-21--section-46-sakuga-slice-triplet-building-and-checks-data-preparation-no-training-yet) · 2026-10-21
- [Section 47: rented GPU (Vast.ai) and day-1 jobs](#2026-10-21--section-47-rented-gpu-vastai-and-day-1-jobs-pre-registered-before-running) · 2026-10-21
- [Section 48: "pick, don't blend" — mask-sharpening probe](#2026-10-21--section-48-pick-dont-blend--mask-sharpening-probe-pre-registered-before-any-run) · 2026-10-21
- [Section 49: LPIPS-term follow-up on AMT-S](#2026-10-21--section-49-lpips-term-follow-up-on-amt-s-pre-registered-before-running) · 2026-10-21
- [Section 50: hard-case training on AMT-S](#2026-10-21--section-50-hard-case-training-on-amt-s-pre-registered-before-any-run) · 2026-10-21
- [Section 51: LPIPS-term recipe on the larger AMT backbones, rented A100](#2026-10-21--section-51-lpips-term-recipe-on-the-larger-amt-backbones-rented-a100-pre-registered-before-any-run) · 2026-10-21
- [Section 52: ToonCrafter zero-shot baseline on 100 ATD-12K test triplets](#2026-10-22--section-52-tooncrafter-zero-shot-baseline-on-100-atd-12k-test-triplets-pre-registered-before-the-full-run-one-smoke-test-triplet-seen) · 2026-10-22
- [Section 53: queued overnight batch on the local GPU](#2026-10-22--section-53-queued-overnight-batch-on-the-local-gpu-pre-registered-before-any-run-slider-on-the-lpips-arm-frozen-module-ablation-automatic-replication-of-hard-case-arms) · 2026-10-22
- [Section 54: robustness of the LPIPS recipe to learning rate and training length](#2026-10-22--section-54-robustness-of-the-lpips-recipe-to-learning-rate-and-training-length-pre-registered-before-any-run) · 2026-10-22
- [Section 55: robustness result and follow-up batch](#2026-10-22--section-55-robustness-result-and-follow-up-batch-follow-up-pre-registered-before-it-runs) · 2026-10-22
- [Section 56: follow-up results (section 55) and the headline-setting replication](#2026-10-22--section-56-follow-up-results-section-55-and-the-headline-setting-replication-pre-registered-before-it-runs) · 2026-10-22
- [Section 57: day-3 jobs on the rented A100](#2026-10-22--section-57-day-3-jobs-on-the-rented-a100-pre-registered-before-running) · 2026-10-22
- [Section 58: large-motion failures — adaptive input scale for AMT (training-free; pre-registered before the full run; ...](#2026-10-22--section-58-large-motion-failures--adaptive-input-scale-for-amt-training-free-pre-registered-before-the-full-run-a-1-triplet-check-only-that-scale-05-runs) · 2026-10-22
- [Section 59: input scale for large motion, line-distance-constrained policy and the larger backbones](#2026-10-22--section-59-input-scale-for-large-motion-line-distance-constrained-policy-and-the-larger-backbones-pre-registered-before-the-run) · 2026-10-22
- [Section 60: a metric we did not train on (DISTS) and a second dataset](#2026-10-22--section-60-a-metric-we-did-not-train-on-dists-and-a-second-dataset-pre-registered-before-the-run) · 2026-10-22
- [Section 62: adversarial (PatchGAN) term against blur](#2026-10-22--section-62-adversarial-patchgan-term-against-blur-pre-registered-before-the-run) · 2026-10-22
- [Section 61: first human check (pilot, ONE rater; analysis plan stated in the page-builder docstring and `scripts/huma...](#2026-10-22--section-61-first-human-check-pilot-one-rater-analysis-plan-stated-in-the-page-builder-docstring-and-scriptshuman_checkanalyze_ratingspy-no-numeric-predictions-written-beforehand) · 2026-10-22
- [Section 63: three more loss arms on AMT-S](#2026-10-22--section-63-three-more-loss-arms-on-amt-s-pre-registered-before-the-runs-run-after-the-section-62-arms) · 2026-10-22
- [Section 64: two more improvement attempts aimed at the remaining weakness](#2026-10-22--section-64-two-more-improvement-attempts-aimed-at-the-remaining-weakness-pre-registered-before-the-runs) · 2026-10-22
- [Section 65: replicating the adversarial arm](#2026-10-22--section-65-replicating-the-adversarial-arm-pre-registered-before-the-runs-runs-on-the-rented-machine-after-day-3) · 2026-10-22
- [Section 66: two kinds of large-motion blur](#2026-10-22--section-66-two-kinds-of-large-motion-blur-diagnostic-no-training-scriptsdiagnosticsblur_sweeppy-diag_blur) · 2026-10-22
- [Section 67: combining the regression model (AMT) with the generative model (ToonCrafter)](#2026-10-22--section-67-combining-the-regression-model-amt-with-the-generative-model-tooncrafter-pre-registered-before-the-run-analysis-of-existing-outputs-no-training) · 2026-10-22
- [Section 68: can we tell WHEN the generative model should take over? Stage 0 of the AMT + ToonCrafter combination](#2026-10-22--section-68-can-we-tell-when-the-generative-model-should-take-over-stage-0-of-the-amt--tooncrafter-combination-pre-registered-before-the-analysis) · 2026-10-22
- [Section 69: the combination already exists (MoG-VFI); run it as a baseline](#2026-10-22--section-69-the-combination-already-exists-mog-vfi-run-it-as-a-baseline-pre-registered-before-any-run) · 2026-10-22
- [Section 70: spatially adaptive input scale (training-free; pre-registered before the run)](#2026-10-22--section-70-spatially-adaptive-input-scale-training-free-pre-registered-before-the-run) · 2026-10-22
- [Section 71: rating page version 2 built (for non-team raters; not yet run)](#2026-10-22--section-71-rating-page-version-2-built-for-non-team-raters-not-yet-run) · 2026-10-22
- [Execution note: the rented A100 was stopped by Vast.ai when the account credit ran out](#2026-10-23--execution-note-the-rented-a100-was-stopped-by-vastai-when-the-account-credit-ran-out) · 2026-10-23
- [Talk deck v3 built (outside the repository: `CSC490/presentation/progress_talk_v3.pptx`, scripts `make_figures2.py`, ...](#2026-10-23--talk-deck-v3-built-outside-the-repository-csc490presentationprogress_talk_v3pptx-scripts-make_figures2py-make_gallerypy-build_deck3py) · 2026-10-23
- [Section 72: the demo (frame-rate multiplier with a sharpness slider) and the speaker plan](#2026-10-23--section-72-the-demo-frame-rate-multiplier-with-a-sharpness-slider-and-the-speaker-plan) · 2026-10-23
- [Section 73: three attempts at large motion](#2026-10-23--section-73-three-attempts-at-large-motion-pre-registered-before-any-run-training-free-inference-only) · 2026-10-23
- [Section 74: three more experiments](#2026-10-23--section-74-three-more-experiments-pre-registered-before-any-run) · 2026-10-23
- [Section 75: are the "stray wisps" measurable, and does interpolating the weights reduce them?](#2026-11-09--section-75-are-the-stray-wisps-measurable-and-does-interpolating-the-weights-reduce-them-pre-registered-before-any-run) · 2026-11-09

**Stage 3: content change and sketch guidance**

- [Section 76: a test-time extra pyramid level for AMT ("self-cascade"), pre-registered before any run](#2026-11-11--section-76-a-test-time-extra-pyramid-level-for-amt-self-cascade-pre-registered-before-any-run) · 2026-11-11
- [Section 77: can the model COMMIT to one drawing where the drawing changes (the falling-Alice case)? Exploratory probe...](#2026-11-11--section-77-can-the-model-commit-to-one-drawing-where-the-drawing-changes-the-falling-alice-case-exploratory-probes-not-pre-registered-result-negative) · 2026-11-11
- [Section 78: sketch-guided interpolation through the coarse-flow injection point](#2026-11-11--section-78-sketch-guided-interpolation-through-the-coarse-flow-injection-point-pre-registered-before-any-run) · 2026-11-11
- [Section 79: external baselines FILM and RIFE 4.26, zero-shot](#2026-11-11--section-79-external-baselines-film-and-rife-426-zero-shot-pre-registered-before-the-full-run-suggested-by-the-team-member) · 2026-11-11
- [Section 80: our recipe on RIFE 4.26](#2026-11-11--section-80-our-recipe-on-rife-426-pre-registered-before-launch-scriptsfinetune_rifepy-experimentsdriversdriver25sh) · 2026-11-11
- [Section 81: fixing the content-change case (falling Alice): research, and a re-test of section 73 at the corrected in...](#2026-11-11--section-81-fixing-the-content-change-case-falling-alice-research-and-a-re-test-of-section-73-at-the-corrected-injection-point-pre-registered-before-any-run) · 2026-11-11
- [Section 82: training AMT to read an inbetween sketch](#2026-11-11--section-82-training-amt-to-read-an-inbetween-sketch-pre-registered-before-launch-scriptsfinetune_amt_sketchpy-modelsframe_interpsketchpy-experimentsdriversdriver26sh) · 2026-11-11
- [Section 83: a generative model guided by the sketch (ToonCrafter + sketch encoder) for the content-change case](#2026-11-11--section-83-a-generative-model-guided-by-the-sketch-tooncrafter--sketch-encoder-for-the-content-change-case-pre-registered-before-any-run-download-approved-by-the-team-member) · 2026-11-11
- [Section 84: AMT / ToonCrafter-with-sketch hybrid with a ground-truth-free switch](#2026-11-11--section-84-amt--tooncrafter-with-sketch-hybrid-with-a-ground-truth-free-switch-pre-registered-before-any-run-analysis-of-existing-outputs-scriptsdiagnosticstoon_hybridpy) · 2026-11-11

**Stage 4: uncertainty-guided sketch compositing (final method) and its tests**

- [Section 85: uncertainty-guided compositing: AMT where it can track the motion, ToonCrafter + sketch only where it cannot](#2026-11-11--section-85-uncertainty-guided-compositing-amt-where-it-can-track-the-motion-tooncrafter--sketch-only-where-it-cannot-pre-registered-before-any-run) · 2026-11-11
- [Section 86: the frozen compositing pipeline on a second interpolator, and the sketch budget curve](#2026-11-12--section-86-the-frozen-compositing-pipeline-on-a-second-interpolator-and-the-sketch-budget-curve-pre-registered-before-any-run) · 2026-11-12
- [Sections 87-89](#2026-11-12--sections-87-89-pre-registered-before-any-run) · 2026-11-12
- [RESULTS FROZEN](#2026-11-12--results-frozen) · 2026-11-12
- [RESULTS FROZEN AGAIN (after 88b)](#2026-11-12--results-frozen-again-after-88b) · 2026-11-12
- [Section 91: a learned sketch translator for real hand drawings](#2026-11-23--section-91-a-learned-sketch-translator-for-real-hand-drawings-pre-registered-before-any-code-is-run-an-approved-exception-after-the-poster-freeze-labelled-as-new-work-target-freeze-29-nov) · 2026-11-23
- [Section 91b](#2026-11-23--section-91b-pre-registered-before-any-code-is-changed-the-user-cannot-make-new-drawings-so-the-test-uses-simulated-tracings-from-a-second-independent-simulator) · 2026-11-23
- [Section 92: the frozen pipeline with REAL animators' sketches (Anita dataset; pre-registered before any triplet is dr...](#2026-11-23--section-92-the-frozen-pipeline-with-real-animators-sketches-anita-dataset-pre-registered-before-any-triplet-is-drawn-or-any-model-is-run) · 2026-11-23

<!-- toc end -->

## Summary of findings (as of 20 Oct 2026; sections cited in brackets)
1. **Flow guidance beats an image-only model on Vimeo.** On the 3,782 test triplets, three seeds each: B with flow ÷ 20 and flow-corruption augmentation 34.55 ± 0.03 dB, B with flow ÷ 20 34.39 ± 0.03,
   image-only A 33.51 ± 0.09 (+1.04 and +0.87 dB over A, same sign in every seed). The original raw-flow B ties A (one seed). The flow input needed rescaling (÷ 20) to train well (sections 10-12, 15, 17).
2. **Where flow helps and fails:** large motion (+2.0 dB in the fastest quartile, up to +12 dB per triplet); thin repetitive structures and wrong flow hurt (12, 14).
3. **The models are very sensitive to flow errors** (below the image-only model at about 1 px of smooth noise); training with corrupted flows removes most of that at no cost to clean accuracy. A learned selector
   would have to beat that, and its clean-data headroom is about zero (14-15).
4. **Model C (SEA-RAFT tuned through the interpolation loss) gave no measurable gain** over its frozen-SEA-RAFT control (test −0.001 dB); without the deviation penalty it diverged; the fine-tuned flow stays about as accurate
   on Sintel but its uncertainty output is damaged (16, 18). The requested checkpoint (TSKH432-M, scale 0) costs 0.08 dB against the spring540-M pipeline but is about 1.9× faster and 4.6× lighter.
5. **Sintel accuracy does not predict Vimeo interpolation quality** (16, 18).
6b. **Animation-stage training on ATD-12K, test (section 25):** with matched animation training, the flow-guided model (frozen SEA-RAFT) scores 29.15 dB and beats the image-only model by +1.13 dB (LPIPS −0.032) and the vanilla SEA-RAFT warp blend by +0.79 dB at every difficulty level; animation training itself adds only about +0.5 dB.
6a. **Animation, ATD-12K (zero-shot, 2,000 test triplets, section 24):** Model C beats the vanilla TSKH432-M warp blend by +0.50 dB PSNR and 0.008 LPIPS (both CIs exclude 0) and the image-only A by +1.30 dB; the gain over the warp blend shrinks from +0.82 (easy) to +0.06 (hardest level); no comparison with published methods yet.
6. **Animation (zero-shot, AnimeRun test scenes, section 20):** Model C beats the vanilla TSKH432-M warp blend by +0.40 dB PSNR on colour frames (LPIPS better on colour and contour) but not in PSNR on line-art contour frames, so "better than vanilla SEA-RAFT" is modest and mixed; our Vimeo-headline pipeline (spring540-M) is 0.6-0.7 dB behind the TSKH432-M pipelines on colour; Vimeo fine-tuning of SEA-RAFT did not help (EPE +0.59 px, PSNR slightly below the frozen control). Every SEA-RAFT checkpoint here was trained on Sintel, so zero-shot claims on animation are partly confounded (21).
7. **Estimator study (12 SEA-RAFT checkpoints, training-free, section 23):** benchmark accuracy (Sintel EPE) is a poor guide to interpolation quality on other domains (rank correlation about -0.4 with Vimeo PSNR); the team's proposed proxies (predicted uncertainty, forward-backward error) do not predict it; the photometric warp error between the two input frames does (rho -0.68 to -0.97 across four settings, partly by construction). On Vimeo all checkpoints with Chairs-and-Things pre-training or more are within about 0.2 dB.
8. **Bugs found and fixed along the way:** inverted uncertainty map (8), Model C benchmark timing (16). **Main limits:** three seeds is few; the validation split has four sequence folders and was optimistic by about 0.26 dB;
   most analyses are on Vimeo only.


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
  Nothing was committed yet at the time, so no commit hash could be cited for these first results (everything is committed since 13 Oct; later sections cite their commits).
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

### 14. Go/no-go tests for the selector idea: design (written BEFORE running)
Question: does a learned selector between the image-only model and the flow-guided model have anything to gain?
That needs (i) *spatial* headroom beyond the 0.1 dB triplet-level oracle of section 12, and (ii) evidence that wrong
motion actually hurts the flow-guided model, which the proposal assumes but clean data does not show.
Models: A, B, B_flow20 (best-validation checkpoints from section 11). No training in these tests.

**Hygiene.** Exploratory analysis uses the **validation split** (last 2,000 train-list triplets), not the test split,
so the test split stays clean for the final claim. Caveats: the checkpoints were chosen by validation PSNR (a mild,
equal optimism for all models), and the per-triplet oracle in section 12 already looked at test numbers. The corruption
types below are exploratory; the proposal's *held-out* corruptions must be defined separately, with fresh seeds.

**Experiment 1: spatial oracle.** For each pair of models, per triplet, split the image into g x g blocks, pick the
lower-MSE model per block, and report the mean per-triplet PSNR of the result, for g in {1 (pixel), 8, 16, 32, 64, whole
image}. Headroom = oracle PSNR minus the better single model's mean PSNR. The oracle is non-causal (an upper bound).
- Pairs: (B_flow20, A), (B_flow20, B), (A, B).
- **Controls** for "any two different predictors have headroom just from error noise": the same run's `best.pth` vs
  `last.pth` for B_flow20 and for A. A proper control (two seeds of one model) needs the extra seeds and is not yet possible.
- Predictability: at g = 32, label each block "A better than B_flow20" and measure how well cheap features predict it
  (ROC AUC): mean |F01|, mean forward-backward inconsistency, mean image gradient (texture).

**Experiment 2: flow-corruption sweep** (corrupted flows feed *both* the generator's flow channels and the splatting).
A ignores flows, so it is the constant reference. All corruptions seeded (fixed per batch); applied to F01 and F10
independently.
- Smooth noise: spatially smooth random field (correlation length ~16 px), std sigma in {0.5, 1, 2, 4, 8} px.
- Scaling: flow multiplied by s in {0.5, 0.75, 1.25, 1.5, 2}.
- Local patches: 4 random 64x64 patches per frame (about 14% of the area) replaced by a random constant vector of
  length m in {4, 8, 16, 32} px (random direction, independent for F01 and F10). Also reported *inside* vs *outside* the patches.
- Extremes: flows from another triplet (shuffled in the batch), and all-zero flow.
- Methods: A, B, B_flow20, and the training-free warp blend; clean (uncorrupted) numbers must reproduce the
  validation-split values before the corrupted ones are trusted.

**Experiment 3: failure analysis.** Figure of the validation triplets where each model is worst relative to the other,
and the largest-motion cases (inputs, ground truth, predictions, error maps, flow). Qualitative; no decision rule.

**Predictions (recorded in advance):**
- P1: block-level oracle headroom (g = 16-32) over B_flow20 is clearly larger than the 0.1 dB triplet-level number
  (guess 0.3-1.5 dB), the pixel-level oracle is much larger (> 2 dB) and largely noise-driven, and the best-vs-last
  control shows a non-trivial share (>= 30%) of the headroom.
- P2: B_flow20 degrades monotonically with corruption and drops below A for strong corruption (smooth noise >= 2-4 px;
  patch errors >= 8-16 px *inside the patches*), while mild scaling (0.75-1.25) leaves it above A. B raw behaves similarly.
  The models were trained on clean flows only, so I expect them to trust the flow.
- P3: cheap features predict "A better" only weakly (AUC about 0.55-0.7).

**Decision rules (thresholds are my own and arbitrary):**
- If the g = 32 headroom over B_flow20 is within 0.2 dB of the control, *and* B_flow20 stays above A under realistic
  corruption (sigma <= 2 px, patch m <= 16 px) -> a selector has little to fix on this data: do not train one; put the
  weight on the "when does explicit motion help" analysis (and Model C).
- If B_flow20 falls > 1 dB below A inside corrupted patches *and* the g = 32 headroom exceeds the control by > 0.3 dB
  -> the selector is worth trying, but it must beat the cheap baselines the proposal names (constant blend, learned
  gate, and plain training with flow-corruption augmentation, which may fix much of this by itself).
- Anything between: report as inconclusive and say what would settle it.

**Limits:** one seed per model; validation split used for both checkpoint selection and these tests; synthetic
corruptions are not SEA-RAFT's real error distribution; the oracle ignores that a real selector has to be learned.

**Results** (validation split, 2,000 triplets, 1 seed; raw outputs in `CSC490/diag_selector/`: `oracle.txt/json`,
`corrupt.txt/json`, `failure/`; reproduce with `scripts/diagnostics/selector_headroom.py {oracle,corrupt}` and
`failure_cases.py`). Sanity: clean single-model PSNRs reproduce the training-time best-validation numbers exactly
(A 33.690, B 33.613, B_flow20 34.663; warp blend 33.219).

*Experiment 1: oracle headroom over the better single model (dB).*

| Block | B_flow20 / A | B_flow20 / B | A / B | control B_flow20 best/last | control A best/last |
|---|---|---|---|---|---|
| pixel | +1.696 | +0.892 | +2.391 | +0.573 | +0.768 |
| 8x8 | +0.695 | +0.271 | +1.276 | +0.271 | +0.335 |
| 16x16 | +0.529 | +0.177 | +1.075 | +0.214 | +0.260 |
| 32x32 | +0.395 | +0.109 | +0.903 | +0.168 | +0.203 |
| 64x64 | +0.282 | +0.062 | +0.749 | +0.129 | +0.159 |
| whole image | +0.092 | +0.004 | +0.468 | +0.062 | +0.074 |

At 32x32, A is better than B_flow20 in 37.6% of blocks (vs 20.6% of whole triplets). Predicting "A is better" per
32x32 block from one cheap feature (ROC AUC, 0.5 = no information): mean motion 0.311 (i.e. 0.69 for "B_flow20
better" at high motion), image texture 0.373 (0.63 for "B better" in textured blocks), flow inconsistency 0.514 (none).

*Experiment 2: mean per-triplet PSNR (dB) under flow corruption.* A ignores flows, so it is constant.

| Condition (level) | A | B | B_flow20 | warp blend | B_flow20 − A | B_flow20 > A |
|---|---|---|---|---|---|---|
| clean | 33.69 | 33.61 | 34.66 | 33.22 | +0.97 | 79.3% |
| smooth noise 0.5 px | | 32.93 | 33.86 | 32.60 | +0.17 | 47.2% |
| smooth noise 1 px | | 31.53 | 32.49 | 31.26 | −1.20 | 16.4% |
| smooth noise 2 px | | 28.75 | 30.03 | 28.50 | −3.66 | 3.0% |
| smooth noise 4 px | | 25.39 | 27.11 | 25.16 | −6.58 | 0.6% |
| smooth noise 8 px | | 22.17 | 23.85 | 22.23 | −9.84 | 0.1% |
| scale 0.75 | | 31.74 | 32.60 | 31.64 | −1.09 | 22.9% |
| scale 1.25 | | 31.51 | 32.43 | 31.35 | −1.26 | 17.0% |
| scale 0.5 / 1.5 / 2 | | 28.9 / 28.7 / 25.7 | 30.3 / 29.9 / 27.2 | | −3.4 / −3.8 / −6.5 | 3.8 / 2.0 / 0.2% |
| 4 patches of 64x64, m = 4 px | | 30.44 | 31.82 | 30.07 | −1.88 | 10.4% |
| patches m = 8 / 16 / 32 px | | 29.5 / 27.8 / 25.9 | 30.9 / 29.0 / 26.7 | | −2.8 / −4.7 / −7.0 | 7.4 / 3.9 / 1.8% |
| flow from another triplet | | 30.07 | 31.49 | 29.88 | −2.20 | 28.3% |
| zero flow | | 25.77 | 27.41 | 25.44 | −6.28 | 0.4% |

PSNR inside / outside the corrupted patches (A is 34.5-34.7 inside and 33.8 outside, for every m):

| m (px) | B inside | B_flow20 inside | B_flow20 outside | B outside |
|---|---|---|---|---|
| 4 | 24.83 | 26.58 | 34.58 | 33.45 |
| 8 | 23.17 | 24.85 | 34.51 | 33.32 |
| 16 | 20.69 | 22.02 | 34.28 | 32.95 |
| 32 | 18.38 | 19.05 | 33.54 | 32.01 |

*Experiment 3: failure figures* (`failure/A_better.png`, `B_better.png`; 4 rows each, extreme cases, viewed by me):
- Where A beats B_flow20 most (up to -5.2 dB): moderate motion (5-9 px) with **thin, repetitive structure** (railing
  and fence pickets, a thin vertical door edge). B_flow20's error concentrates on those structures (doubling/smearing);
  A is also imperfect there but less so. Three of the four worst are neighbouring clips of one video (00077/0661, 0662, 0665).
- Where B_flow20 wins most (up to +12.4 dB): **large motion (14-34 px)**: a close-up with a 34 px pan, sparkling hair
  jewellery, and a person jumping on a log pile. A returns heavy blur/ghosting (22-29 dB); B_flow20 is sharp (32-42 dB).
- Over the 2,000 validation triplets, B_flow20 − A has mean +0.97, median +0.60, A better in 20.6%, and a correlation
  of +0.55 with motion magnitude.

**Predictions against outcome:**
- P1: block-level (16-32) headroom 0.3-1.5 dB: **held** (0.53 and 0.40). Pixel-level > 2 dB: **did not hold** (1.70).
  Control share >= 30%: **held** (43-51% at 32x32), i.e. about half the 32x32 headroom is also available between two
  checkpoints of the same run.
- P2: B_flow20 falls below A at sigma >= 2-4 px and stays above A for mild scaling: **did not hold, the models are far
  more sensitive than predicted.** They fall below A already at sigma = 1 px and scale 0.75/1.25, and lose most of their
  edge at 0.5 px. Inside 64x64 patches a 4 px wrong motion costs ~8 dB relative to A. B raw degrades the same way, always
  below B_flow20 by about 0.8-1.7 dB.
- P3: AUC 0.55-0.7: **held** for motion and texture (0.69, 0.63); flow inconsistency was uninformative (0.51).

**Verdict under the pre-registered decision rules: inconclusive, not a clear go or no-go.** Rule 1 (do not train a
selector) is not met, because B_flow20 does fall below A under mild corruption. Rule 2 (worth trying) requires both a
> 1 dB drop inside corrupted patches (met, 8-16 dB) and 32x32 headroom more than 0.3 dB above the control (not met:
0.395 minus 0.168-0.203 = 0.19-0.23 dB).

**Interpretation (my reading, not tested further):**
- **Clean data:** a spatial selector has about 0.2-0.3 dB of genuine headroom at 16-32 px blocks, once the control is
  subtracted, and the control understates the true noise floor (best/last checkpoints of one run are highly correlated;
  independent seeds would show more "headroom"). So the clean-data gain is probably smaller, and similar to what the
  oracle between B_flow20 and B (+0.11 dB) suggests.
- **Corrupted flows:** the flow-guided models trust the flow almost completely. A wrong motion of a few pixels in a
  patch is far worse than having no flow, locally by 8-16 dB. With zero flow, B_flow20 falls to 27.4 dB, not back to A's
  33.7 dB, so B did **not** learn an "A-like" fallback. That is exactly the situation where gating between A and B would
  help. But the damage is mostly local (outside the patches B_flow20 still beats A until m = 32), which is what a
  spatial selector would need to exploit.
- Together: the selector's value hinges on how often and how badly real flow errors occur, which these tests do not
  measure. On clean validation data the flow-guided model beats A in 79% of triplets, so such errors are not common.
- The "when does explicit motion help" side is well supported: large motion helps a lot (up to +12 dB per triplet),
  thin repetitive structures are where flow guidance fails.

**Caveats:**
- The validation split covers only **4 source-sequence folders** (about 00075-00078), and the extreme examples come
  from two of them, so the numbers cluster by video and triplet-level uncertainty is understated.
- One seed per model; the control is weak (see above); the oracle is non-causal; the synthetic corruptions are not
  SEA-RAFT's real error distribution, and the models were trained on clean flows only. A flow-corruption-augmented
  Model B, which the proposal lists as an ablation, may remove much of this sensitivity by itself and has **not** been trained.
- The failure figures show only 8 hand-selected extremes (viewed downscaled), not a systematic sample.
- Exploration used the validation split; these numbers should not be quoted as test results.

**Proposed next steps from this:** (1) train B with flow-corruption augmentation (needs a new, documented training
option) and re-run the same sweep, because a selector must beat this; (2) quantify real SEA-RAFT error on the data
(Sintel ground truth, and harder or custom clips) to place the synthetic corruption levels; (3) only then train a
benefit-supervised gate, evaluated on held-out corruption types and on the test split once; (4) seeds for A and
B_flow20 to give the headline numbers error bars.

### 15. Flow-corruption-augmented Model B: design (written BEFORE running)
Why this step: section 14 showed B and B_flow20 trust the flow almost completely, but they were only ever trained on
clean flows. The proposal lists "ordinary learned blending and augmentation" as the ablation a selector must beat. If
simply training B on corrupted flows removes the sensitivity, a selector has far less to fix. The real-error
measurement on Sintel ground truth cannot be done yet (no Sintel data on this machine; Rahul has it).

**The variant `B_flow20_aug`: exactly `B_flow20` plus flow augmentation, nothing else.** Same backbone, `--flow_scale 20`,
seed 0, batch 16, lr 1e-4, 100k steps, same data order (augmentation uses its own random generators, so the shuffles
match `B_flow20`). During training only, each sample is corrupted with probability 0.5 (half clean, half corrupted),
before both the flow channels and the splatting, with one of two families chosen equally often:
- *smooth noise*: spatially smooth field (correlation ~16 px), std sigma ~ Uniform(0, 3) px, independent for F01 and F10;
- *local patches*: 1-4 patches, side ~ 32-96 px, each replaced by a constant vector of length ~ Uniform(0, 24) px in a
  random direction (independent for F01 and F10).
Validation, checkpoint selection (clean validation PSNR), and the target are unchanged. Parameters were fixed before
any result and not tuned: `--aug_p 0.5 --aug_sigma 3 --aug_patch 24`.

**Held-out vs seen corruptions at evaluation** (same sweep as section 14, `selector_headroom.py corrupt`):
- *Seen families, partly out of training range:* smooth noise (0.5, 1, 2, 4, 8 px; training maximum is 3) and 64 px patches
  (m = 4, 8, 16, 32; training maximum is 24).
- *Held out (never in training):* flow scaling (0.5-2), flow from another triplet, zero flow.
Only the held-out rows say anything about robustness beyond what was trained on.

**Predictions (recorded in advance):**
- Pa: clean PSNR is slightly below B_flow20 (a cost of 0.1-0.5 dB).
- Pb: on the seen families the gap to A improves clearly: at 1 px noise `B_flow20_aug − A` is above 0 (>= +0.5 dB), and
  inside the corrupted patches (m <= 16) it is within a few dB of A instead of 8-16 dB below.
- Pc: on held-out corruptions it improves only partly: scaling 0.75/1.25 near A (within about 0.5 dB), other-triplet
  flow and zero flow still clearly below A.
- Pd: the oracle headroom (32x32) between `B_flow20_aug` and A is no larger than for `B_flow20`.

**Decision rule (thresholds arbitrary):**
- If clean PSNR is within 0.3 dB of B_flow20 *and* at 1 px noise and patches m <= 16 the model is no longer below A:
  augmentation alone gives most of the robustness; a selector must then beat `B_flow20_aug`, and its headroom over it
  must be shown (oracle, with the same-run control) before any selector training.
- If it is still clearly below A there (> 0.5 dB): augmentation as designed is not enough, and a gate or a different
  mechanism remains plausible.
- If clean PSNR falls by more than 0.5 dB: robustness costs accuracy, so report the trade-off, not a free win.

**Limits:** one seed; synthetic corruptions; the 0.5 mixing probability and ranges are single, untuned choices;
validation split with 4 sequence folders; checkpoint chosen by *clean* validation PSNR (a robustness-oriented selection
might pick differently).

**Results** (validation split, 2,000 triplets, 1 seed). Training ran to 100,000 steps, exit code 0, no errors;
commit state: uncommitted code (`flow_aug.py` etc.); log `CSC490/baseline_B_flow20_aug.log`; ~3 h 23 min. Best validation
PSNR 34.832 dB, reached at the final step, so `best.pth` and `last.pth` are the same model. Raw outputs in
`CSC490/diag_selector/aug_{oracle,corrupt}.{txt,json}`, produced with
`selector_headroom.py {oracle,corrupt} ... --extra B_flow20_aug=B_flow20_aug/best.pth`. **The A, B and B_flow20 columns
of both outputs match section 14 digit for digit**, so the sweep is reproducible and the new column is comparable.

Clean validation PSNR: `B_flow20_aug` 34.832 vs `B_flow20` 34.663 (+0.17 dB), A 33.690. It beats A in 88.6% of triplets
(B_flow20: 79.3%).

Difference to A (dB; A is constant at 33.690) under flow corruption:

| Condition | B_flow20 − A | B_flow20_aug − A | B_flow20_aug PSNR |
|---|---|---|---|
| clean | +0.97 | **+1.14** | 34.83 |
| smooth noise 0.5 px | +0.17 | +0.72 | 34.40 |
| smooth noise 1 px | −1.20 | +0.15 | 33.84 |
| smooth noise 2 px | −3.66 | −0.69 | 33.00 |
| smooth noise 4 px | −6.58 | −1.57 | 32.12 |
| smooth noise 8 px | −9.84 | −2.52 | 31.17 |
| patches m = 4 px | −1.88 | +0.37 | 34.06 |
| patches m = 8 px | −2.82 | +0.33 | 34.02 |
| patches m = 16 px | −4.66 | +0.19 | 33.88 |
| patches m = 32 px | −7.02 | −0.11 | 33.58 |
| scale 0.75 / 1.25 (held out) | −1.09 / −1.26 | −0.49 / −0.45 | 33.20 / 33.24 |
| scale 0.5 / 1.5 / 2 (held out) | −3.39 / −3.79 / −6.47 | −1.81 / −1.69 / −3.38 | |
| other-triplet flow (held out) | −2.20 | −0.57 | 33.12 |
| zero flow (held out) | −6.28 | −3.25 | 30.45 |

Inside / outside the corrupted 64x64 patches (A: 34.5-34.7 inside, 33.8 outside):

| m (px) | B_flow20 inside | B_flow20_aug inside | B_flow20_aug outside |
|---|---|---|---|
| 4 | 26.58 | 32.04 (A − 2.4) | 34.84 |
| 8 | 24.85 | 32.03 (A − 2.6) | 34.82 |
| 16 | 22.02 | 31.54 (A − 3.0) | 34.78 |
| 32 | 19.05 | 30.65 (A − 4.0) | 34.64 |

Oracle headroom on clean data over the better single model (dB; better single model is `B_flow20_aug` for the new rows):

| Block | B_flow20 / A (section 14) | B_flow20_aug / A | B_flow20_aug / B_flow20 |
|---|---|---|---|
| pixel | +1.696 | +1.417 | +0.920 |
| 8x8 | +0.695 | +0.496 | +0.404 |
| 16x16 | +0.529 | +0.355 | +0.309 |
| 32x32 | +0.395 | +0.246 | +0.234 |
| 64x64 | +0.282 | +0.163 | +0.172 |
| whole image | +0.092 | +0.042 | +0.063 |

The same-run control (best vs last) is **not available** for the augmented model: its best checkpoint is the final one, so
the pair is the identical model and shows 0.000. The earlier controls (+0.168 for B_flow20, +0.203 for A at 32x32) are
the nearest reference, so the 32x32 headroom net of control is about +0.04 to +0.08 dB, i.e. about nothing.

**Predictions against outcome:**
- Pa (clean PSNR drops 0.1-0.5 dB): **did not hold**: it rose by 0.17 dB (within single-seed noise, so no evidence of a gain).
- Pb (at 1 px noise at least +0.5 dB over A; inside patches within a few dB of A): **partly**: at 1 px it is +0.15 dB, above A but
  below the predicted +0.5 dB; inside patches it is 2.4-3.0 dB below A for m <= 16 (predicted "a few dB": holds).
- Pc (held-out corruptions improve only partly; scaling 0.75/1.25 within ~0.5 dB of A; other-triplet and zero flow still
  clearly below A): scaling **held** (-0.49 / -0.45); zero flow **held** (-3.25); other-triplet flow only slightly below (-0.57). The
  improvement on held-out types (e.g. +3.0 dB on zero flow, +1.6 dB on other-triplet flow versus B_flow20) was larger than
  "partly" suggested.
- Pd (oracle headroom no larger than for B_flow20): **held** (0.246 vs 0.395 dB at 32x32).

**Verdict under the pre-registered rules:** the first rule is met (clean PSNR within 0.3 dB of B_flow20, and at 1 px noise and
for patches m <= 16 the model is no longer below A). **Augmentation alone provides most of the robustness the proposal's
selector was meant to supply. Any selector must beat `B_flow20_aug`, not B_flow20,** and must show headroom over it before
training. On clean data that headroom is about nothing (previous paragraph).

**Interpretation (my reading, not tested further):**
- Training on corrupted flows is a strong, simple baseline: it removes the below-A regime for noise up to ~1 px and local
  errors up to ~16-24 px, makes B markedly less brittle even to corruption types it never saw (scaling, other-triplet and zero
  flow), and did not cost clean accuracy in this run. The remaining weaknesses are large noise (>= 2 px), large flow
  rescaling, missing flow (zero flow still 3.25 dB below A) and the inside of badly corrupted patches (2.4-4.0 dB below A).
- Those remaining local gaps are where a gate could still help under corruption. This was **not measured**: the
  oracle above is on clean data only. A same-style oracle on corrupted flows, between A and `B_flow20_aug`, is the number that
  would say whether a selector has a case.
- Because the headline model now looks better than B_flow20, final reporting needs the models listed clearly: A, B (raw),
  B_flow20, B_flow20_aug, each with its settings; the test-split numbers for `B_flow20_aug` have **not** been computed.

**Caveats:** one seed per model (the +0.17 dB clean gain is within noise); validation split of 4 sequence folders; the
augmentation settings (probability 0.5, noise <= 3 px, patches <= 24 px) were fixed in advance and not tuned, so other
settings could do better or worse; synthetic corruptions are not SEA-RAFT's real errors (real errors were later measured on Sintel, section 18);
checkpoint = last step; training only used two corruption families, and "held out" means only the three listed types.

### 16. SEA-RAFT checkpoint C-T-TSKH432x960-M: zero-shot swap and Model C fine-tuning (2026-10-19)
**Context.** Rahul's interim report (13 Oct) compared the 12 released SEA-RAFT checkpoints on 200 Sintel pairs per pass
and named `C-T-TSKH432x960-M` (mean EPE 0.494) as the top candidate; our default `...-spring540x960-M` scored 1.720 there.
The team wants that checkpoint trained on Vimeo, as the base for a later animation-sketch project (later changes to
hyperparameters, augmentation and experiments are explicitly deferred). Rahul's report notes the Sintel numbers are
partly in-distribution (the checkpoint saw Sintel) and that the Vimeo evaluation itself had not been run, because he could
not download Vimeo; we have it.

**What "train on Vimeo" can mean.** Vimeo-90K has no ground-truth flow, so SEA-RAFT's own loss (which needs `flow_gt`) cannot
be used. The option consistent with the proposal is Model C: fine-tune SEA-RAFT through the interpolation task (the
reconstruction loss flows back through the differentiable splatting into the flow network), with a penalty on deviation from
the frozen original flow. A purely self-supervised photometric flow loss is the other option and is **not** used here.

**Step 1: zero-shot estimator swap** (`scripts/diagnostics/estimator_swap.py`, validation split, live flows, nothing trained).
Feeds the already-trained generators flow from each estimator instead of the cached spring540-M flow they were trained on.
Live spring540-M flows reproduce the cached results exactly (warp blend 33.219, B 33.613, B_flow20 34.663, B_flow20_aug
34.832, A 33.690), so the live pipeline equals the cache. At the scale used so far (`--scale 1`):

| Estimator (scale 1) | warp blend | B | B_flow20 | B_flow20_aug | fwd-bwd error | mean abs flow | mean distance between the two flows |
|---|---|---|---|---|---|---|---|
| spring540-M | 33.219 | 33.613 | 34.663 | 34.832 | 0.483 px | 6.40 px | 0 |
| TSKH432-M | 32.784 | 33.059 | 34.289 | 34.590 | 1.356 px | 6.82 px | 0.883 px |

Even though TSKH432-M is about 3.5x more accurate on Sintel, its flow gives a lower interpolation PSNR on Vimeo validation:
the training-free warp blend, which involves no trained generator, loses 0.44 dB, and the generators lose 0.24-0.55 dB.
So this is not only a train/test mismatch of the generators. Caveat: scale 1 was chosen for the spring checkpoint and may not
suit TSKH432-M (its config was trained with a different `scale`); results at scales 0 and 2 are in the next paragraph.

**Results of the scale sweep** (validation split, 2,000 triplets, live flows; generators were trained on spring540-M at scale 1;
output `CSC490/diag_selector/swap_s01.txt`). The first attempt at scales 1/0/2 together failed because SEA-RAFT's
correlation sampler rejects batch x feature-map sizes above about 131k (cuDNN error); scale 2 needs batch <= 4. Scale 2 was
started but **stopped without a result**: it costs about 16x the compute of scale 0, so it could not be used for training anyway.

| Estimator, scale | warp blend | B | B_flow20 | B_flow20_aug | fwd-bwd error | mean abs flow |
|---|---|---|---|---|---|---|
| spring540-M, 1 (used so far) | 33.219 | 33.613 | 34.663 | 34.832 | 0.483 px | 6.40 |
| spring540-M, 0 | 33.036 | 33.412 | 34.466 | 34.719 | 0.493 px | 6.36 |
| TSKH432-M, 1 | 32.784 | 33.059 | 34.289 | 34.590 | 1.355 px | 6.82 |
| **TSKH432-M, 0** | 32.830 | 33.231 | 34.357 | 34.679 | **0.522 px** | 6.44 |

- The requested checkpoint is much more self-consistent at its own native scale 0 (forward-backward error 0.52 px vs 1.36 px at
  scale 1) and gives slightly better interpolation (+0.05 dB warp blend, +0.09 dB for `B_flow20_aug`). Scale 0 is also about 4x
  cheaper (no 2x upsampling). **Decision: TSKH432-M at scale 0.** This was chosen from validation numbers, not from the test split.
- At its best setting the requested estimator is still 0.39 dB below spring540-M (scale 1) on the training-free warp blend, and
  0.15 dB below with `B_flow20_aug`, which was trained on spring flows: it does **not** reproduce the Sintel ranking of Rahul's report
  on Vimeo interpolation, but the gap is small, and the generators have not yet adapted to its flow (what Model C and the
  control test). The Sintel ranking is partly in-distribution, as that report itself notes; flow accuracy is not what we measure here.
- `B_flow20_aug` is also the best generator under the new estimator (34.679 vs 34.357 `B_flow20`, 33.231 `B`), supporting it as the start
  (one seed, validation split; see the caveat in section 15).

**Step 2 pilot and final settings (decided 2026-10-19).** Pilot (300 steps, batch 16, scale 0, validation on the last 200
triplets only, outputs in scratch): 2.1 steps/s, peak GPU memory 24.6 GB of 32 GB, loss and gradient norm (0.1-0.13, below the clip of 1.0)
stable, mean flow deviation from the initial flow 0.07 px after 300 steps (so SEA-RAFT's weights are changing). Settings:
start generator `runs/B_flow20_aug/best.pth`; SEA-RAFT `Tartan-C-T-TSKH432x960-M`, config `sintel-M.json`, **scale 0**; batch 16,
256x256 crops, `lam` 0.01, generator lr 1e-4, SEA-RAFT lr 1e-5 (AdamW, wd 1e-5, clip 1.0), constant rates, seed 0, **8,000 steps**,
validation every 2,000 steps on the 2,000-triplet validation split with live flows. The 8,000-step budget (not the 100k used for A/B) was
chosen for time: from the pilot speed, Model C needs about 1.2 h and the control (no SEA-RAFT backward) about 0.7 h. It is a short
adaptation budget, so conclusions are limited to "short fine-tuning". Runs: control `C_control_tskh432` first (a usable
fallback that finishes early), then `C_tskh432`; the same generator, data order and settings; logs `CSC490/C_control.log` and `CSC490/C_ft.log`.
(Results of both runs follow further below in this section.)

**Step 2: Model C fine-tuning design (written BEFORE any fine-tuning result).**
- Script `scripts/train_flow_finetune.py`. Loss = L1(reconstruction) + `lam` x mean abs deviation of both flows from a frozen copy of
  the *initial* SEA-RAFT. Flow computed live, both directions, from the endpoint frames only. Generator initialised from a trained
  Model B checkpoint. SEA-RAFT BatchNorm statistics stay frozen; weights train with AdamW at one tenth of the generator rate
  (1e-5 vs 1e-4), gradient-norm clip 1.0 (as in SEA-RAFT's own training). Checkpoint selection: validation PSNR with live flows,
  and the step-0 model counts as the first candidate. Control (`--freeze_raft`): identical generator, data, steps and learning
  rate, SEA-RAFT frozen: the proposal's "continue B for the same extra steps".
- Fixed defaults, not tuned: `lam` = 0.01, batch 8, 256x256 crops, flips and temporal reversal as for A/B, constant learning rates.
  (The proposal says `lam` should be tuned on validation data; that is deferred as requested.)
- **Predictions (recorded in advance):**
  - P1: the control (frozen TSKH432-M, generator adapting) recovers most of the zero-shot loss, ending within about 0.3 dB of the
    pre-swap numbers, because the generator re-adapts to the new flow statistics.
  - P2: unfrozen fine-tuning (C) beats its control by 0.1-0.5 dB validation PSNR, since the flow net can learn to give flow that suits
    the splatting, at the cost of drifting from true motion (mean deviation from the initial flow grows, by roughly 0.2-1 px).
  - P3: any C-versus-control gain is small relative to seed noise (about 0.1-0.8 dB at short budgets in earlier runs), so with one seed it
    will probably not be decisive.
- **Decision rules (arbitrary thresholds):** C is worth keeping only if it beats the control by more than 0.3 dB on validation *and* the
  flow deviation stays moderate (mean below about 1 px); a gain accompanied by large drift would mean the flow no longer represents
  motion, which matters for the planned animation use, and is reported as such. The test split is used once, at the end, for the
  final model set.
- **Limits:** one seed; validation split of 4 sequence folders; `lam`, learning rates and budget untuned; the comparison is on
  interpolation quality only, **flow accuracy after fine-tuning is not measured** (no ground-truth flow on Vimeo; Sintel evaluation of
  the fine-tuned flow would be needed to check it still tracks real motion).

**Data and budget accounting (clarified 2026-10-19).** Model C and its control train on the **whole training split**: 49,313
triplets (the 51,313 of the official training list minus the 2,000 held-out validation triplets), sampled at random each epoch with
crop / flip / temporal-reversal augmentation. The 3,782 official test triplets are never used in training. The 8,000-step runs see
8,000 x 16 = 128,000 samples, about **2.6 passes** over the training split; the A, B and B_flow20_aug runs used 100,000 x 16 = 1.6 M
samples, about 32 passes. So the short budget is about the *number of passes*, not about data coverage, and the 8k runs are a
fast adaptation result, not a converged model. The validation triplets stay held out, so checkpoints can still be selected honestly;
retraining on train + validation for a final model would remove that option and is not planned.

**Timeline and plan for the longer run (decided 2026-10-19, before any result).**
1. 8,000-step control and Model C run first (about 17:00 and about 18:20 on 19 Oct). They tell us whether tuning SEA-RAFT helps at all and give
   a result for the presentation.
2. **Decision rule for a longer pair:** if Model C beats the control by more than 0.3 dB validation PSNR *and* the mean flow deviation from the
   initial flow stays below about 1 px, run a longer pair, planned as 40,000 steps (about 16 passes): Model C about 5.5 h and control about
   3 h at the pilot speed (extrapolated, not measured). If not, more steps would not change the conclusion and the GPU time is not spent.
3. The runs are not resumable (optimiser state is not saved). The longer pair would start from the 8k checkpoints (generator `last.pth` and
   `raft_last.pth`) with fresh optimisers; this needs a new option (`--init_raft`) that is **not yet implemented** and would be
   documented in CHANGES.md before use. Starting from the 8k checkpoints, the longer pair is a continuation, so its total budget is
   8k + 40k steps; the control must be continued the same way, or the comparison is not matched.
4. **Revised 2026-10-19 (16:30), before any Model C result.** (a) The **test split is used once, for the final model set only**, not on the 8k models
   and again later; until then Model C results are validation numbers and are labelled as such. (b) *Contingency, recorded in advance:* the control
   dipped below its own starting PSNR at step 2,000 (34.490 vs 34.679), which suggests a constant generator learning rate of 1e-4 may disturb an
   already-converged generator. If neither the control nor Model C ever beats the step-0 model on validation (so "best" is the start), the C-versus-control
   comparison is uninformative, and a lower-rate pair (`--lr_gen 1e-5`, SEA-RAFT rate 1e-6, otherwise identical, 8,000 steps) is run as a documented variant.
   (c) The longer pair (item 2) is run only if Model C passes the rule; otherwise the GPU time goes to extra seeds of A, B_flow20 and B_flow20_aug, the
   largest credibility gap in the headline comparison. (d) Not GPU-heavy and not yet queued: a visual comparison of Model C against the control, the Sintel
   check that fine-tuned flow still tracks real motion (needs Rahul's Sintel data), and the AMT reference. Running the control and Model C at the same time
   was rejected: peak memory is about 30 of 32 GB and both would slow down.
5. Final reporting: all models of the final set evaluated once on the test split with `inference/compare.py`.

**Open item (20 Oct): the spring540-M versus TSKH432-M comparison is not budget-matched.** `B_flow20_aug` with spring540-M flow had 100,000 training steps on
those flows; the TSKH432-M models (control, Model C) are that same generator plus only 8,000 steps of adaptation to the new flow. The 0.08 dB test gap in
favour of spring (section 16) may therefore partly reflect the short adaptation, not the estimator. Is 8,000 steps "enough"? For the question asked (does
tuning SEA-RAFT through the loss help at these conservative settings) yes: validation PSNR and flow deviation are flat after step 4,000 and the test
difference to the control is -0.001 dB. For a claim about which estimator is better for interpolation it is not. A matched test would cache TSKH432-M scale-0
flows for all triplets (about 1 h) and train `B_flow20_aug` from scratch on them for 100,000 steps (about 3.4 h solo); not run, not required for the team's
plan of using the 8k-step model as a base, to be run only if that claim matters.

**Later, not now: Model C on animation sketches (team goal stated 2026-10-19).** Feasible in principle because the loss needs triplets, not
ground-truth flow. Prerequisites and risks recorded here so they are not forgotten; nothing below has been checked or built:
- Data: triplets of consecutive frames; availability and licences of animation datasets (for example ATD-12K, **unverified**) or our own clips
  must be checked; "sketches" may require line-art extraction. Splits by film / scene to avoid leakage.
- Code: a dataset adapter (new, small), crop-based training for large frames, and `--init_raft` (planned, not implemented) to start from the
  Vimeo-tuned generator and SEA-RAFT. Decide which flow the deviation penalty references (Vimeo-tuned or original).
- Method risks: flow is harder on flat colour and thin lines; eased timing and held frames break the linear-midpoint assumption; zero-shot
  evaluation of the Vimeo-tuned Model C on animation frames (possible as soon as it finishes; inference loads its SEA-RAFT automatically) is the
  natural first baseline, with an animation-trained image-only model (A) as the reference.
- Relevance to the research question: if flow errors are common on drawings, our robustness and selector findings (sections 14-15) matter more there.

**Animation comparison: framing and plan (20 Oct, stated goal: Model C should beat SEA-RAFT on animation frames).**
- *What can be compared.* SEA-RAFT estimates flow and does not interpolate, so the like-for-like baseline is the **training-free warp blend with vanilla
  SEA-RAFT flow** (on Vimeo test: 32.96 dB with spring540-M flow; Model C 34.49 dB, +1.5 dB). Other references: the image-only model A trained on the same data, the
  frame average, and the pretrained AMT model (proposal). If ground-truth flow exists, flow error (EPE) of vanilla SEA-RAFT against Model C's SEA-RAFT is a second,
  separate comparison.
- *Expectation, stated honestly in advance.* Beating the vanilla warp blend on animation is plausible because the generator repairs warping artefacts; that is a weak
  bar. A better flow estimator after Vimeo tuning is **not** expected: Model C's flow moved only 0.1 px from the original (section 16). Gains on animation would have
  to come from training on animation data; more Vimeo steps are not the lever (curves flat after 4,000 steps). "Ours is better" is a hypothesis to test with a
  frozen split and baselines, not an outcome to engineer; a loss to a baseline is also a result.
- *Candidate data (found by web search 20 Oct; **licences and current download links not confirmed**, to be checked before use):* ATD-12K (Siyao et al., CVPR 2021,
  AnimeInterp): 12,000 animation triplets, about 10,000 train and 2,000 test, test set annotated with difficulty and motion regions, about 17 GB on a mirror;
  AnimeRun (Siyao et al., NeurIPS 2022 Datasets and Benchmarks): 2D-styled renderings of open-source 3D movies with ground-truth correspondence, usable for flow
  error. These are cartoon animation, not necessarily line-art "sketches"; sketches may need conversion or other data.
- *Order of work:* (1) verify licences and download; (2) a **zero-shot evaluation, no training**: vanilla SEA-RAFT warp blend, A, B_flow20_aug, the control and
  Model C on animation test triplets, to measure the domain gap and whether the claim already holds; (3) animation-stage fine-tuning only then, with a stable recipe
  (penalty on; the learning-rate / penalty middle setting is untested), split by film, evaluated once on a frozen test split.

**Results, control run** (`C_control_tskh432`: frozen TSKH432-M at scale 0, generator adapting; 8,000 steps; ran 16:13-16:42 on 19 Oct,
exit 0, about 5.4 steps/s, peak GPU memory 5.7 GB; log `CSC490/C_control.log`; validation split, 2,000 triplets, live flows):

| Step | 0 (start) | 2,000 | 4,000 | 6,000 | 8,000 |
|---|---|---|---|---|---|
| Validation PSNR (dB) | 34.679 | 34.490 | 34.664 | **34.749** | 34.650 |

Best checkpoint = step 6,000 (34.749 dB), 0.07 dB above the start; the final step is 0.03 dB below the start. For reference, `B_flow20_aug`
with its original spring540-M flows scores 34.832. So letting the generator adapt to the new estimator's flow recovers about half of the
0.15 dB zero-shot loss and ends 0.08 dB below the spring result. **Prediction P1 held** (within 0.3 dB of the pre-swap number). The step-2,000 dip
(-0.19 dB) recovered by step 4,000, so the contingency for a lower learning rate (item 4b above) is not triggered by the control. The
checkpoint-to-checkpoint wobble (about 0.1 dB) is the same size as the control's gain over its start, so the control's improvement is
**not distinguishable from noise**; the practical reading is that the control sits at about its starting level.

**Results, Model C** (`C_tskh432`: TSKH432-M at scale 0 fine-tuned, `lam` 0.01, SEA-RAFT lr 1e-5; 8,000 steps; ran 16:42-17:49 on 19 Oct,
exit 0, 2.1 steps/s, peak GPU memory 24.6 GB; log `CSC490/C_ft.log`; same validation split and live flows as the control):

| Step | 0 (start) | 2,000 | 4,000 | 6,000 | 8,000 | best |
|---|---|---|---|---|---|---|
| Model C, validation PSNR (dB) | 34.679 | 34.533 | **34.762** | 34.675 | 34.688 | 34.762 (step 4,000) |
| Control, validation PSNR (dB) | 34.679 | 34.490 | 34.664 | 34.749 | 34.650 | 34.749 (step 6,000) |
| Model C minus control | 0 | +0.043 | +0.098 | −0.074 | +0.038 | **+0.013** (best vs best) |
| Model C, mean flow deviation from initial flow (px) | 0 | 0.114 | 0.100 | 0.110 | 0.137 | |

- Model C is **not distinguishable from its control**: the differences (−0.07 to +0.10 dB, mean +0.03 dB over the four checkpoints, +0.01 dB best against
  best) are the same size as the ~0.1 dB checkpoint-to-checkpoint wobble. Both end about 0.07-0.08 dB above their common start, and 0.07-0.08 dB *below*
  `B_flow20_aug` with its original spring540-M flows (34.832). One seed, validation split only, no test number.
- The flow barely moved: mean deviation from the initial TSKH432-M flow is only 0.10-0.14 px, so the fine-tuned SEA-RAFT is, to within about
  a tenth of a pixel, the original one. That is good news for keeping real motion, but it also means the training did little to the flow network.
- **Predictions:** P2 (C beats the control by 0.1-0.5 dB, flow deviation 0.2-1 px) **did not hold**: the gain is about +0.01 to +0.04 dB, and the deviation is below
  the predicted range. P3 (any gain small relative to seed noise) **held**.
- **Pre-registered decision rule** (item 2 above): C must beat the control by more than 0.3 dB with deviation below ~1 px. The gain condition is
  **not met**, so the 40,000-step pair is **not run**. The lower-rate contingency (item 4b) is also not triggered.
- What this does and does not show: with a conservative setting (`lam` 0.01, SEA-RAFT lr 1e-5, 8,000 steps, ~2.6 passes) there is no measurable benefit
  from tuning SEA-RAFT through the interpolation loss. It does **not** show that no setting helps: whether the penalty or the small learning rate is
  what keeps the flow from moving is untested (next paragraph). Flow accuracy after fine-tuning is **not measured** (needs Sintel ground truth).

**Follow-up probe, designed before running (19 Oct, 17:55): is there any headroom at all?** One run `C_probe_tskh432`: identical to Model C except
`--lam 0` (no deviation penalty) and `--lr_raft 1e-4` (equal to the generator rate; SEA-RAFT's own training config used 4e-4). Two settings change at once on
purpose: it is an upper-bound probe of "does tuning the flow network help interpolation under permissive settings", not a tuning step. If it shows no
gain over the control, the null result is strong; if it does, the settings are disentangled afterwards.
- Predictions (in advance): validation gain over the control of at most 0.3 dB (best guess 0-0.2 dB); mean flow deviation well above Model C's, probably
  0.5-2 px, i.e. the flow drifts; a real chance of instability or of a worse result than the control.
- Decision rule: if the probe beats the control by more than 0.3 dB, there is headroom and the settings need separating (penalty versus rate) before
  a longer run; if it is within 0.3 dB, conclude that tuning SEA-RAFT through this loss has no practical headroom here, use Model C (or the control) as the
  Vimeo-adapted base, and spend the GPU time elsewhere. A probe with large flow drift would also be unsuitable as an animation base even if PSNR improves.
- Cost about 1.2 h (same speed as Model C). Not run in this order for any reason other than the team's stated goal being Model C: seeds of A, B_flow20
  and B_flow20_aug follow after it.

**Probe result** (`C_probe_tskh432`: `--lam 0 --lr_raft 1e-4`; started 17:50, ended 18:58 on 19 Oct, exit 0 but **the run diverged**; log `CSC490/C_probe.log`):

| Step | 0 | 2,000 | 4,000 | 6,000 | 8,000 |
|---|---|---|---|---|---|
| Validation PSNR (dB) | 34.679 | 33.922 | **34.710** | 12.306 | 12.160 |
| Mean flow deviation from initial flow (px) | 0 | 1.38 | 0.77 | 3.9e9 | 1.2e10 |

- The flow network drifted by 1.4 px by step 2,000, partly recovered, and then **blew up** between steps 4,000 and 6,000 (flow deviations in the billions of
  pixels, training loss about 0.2, validation PSNR 12 dB). The gradient-norm clip of 1.0 did not prevent it: logged gradient norms stayed around 0.03-0.13
  (the clip never acted), so the instability is not a large-gradient spike in the usual sense.
- Best valid checkpoint = step 4,000 at 34.710 dB, which is **below** the control's best (34.749) and Model C's best (34.762), and the surviving
  checkpoints are within the ~0.1 dB wobble of the control. The probe's `raft_last.pth` is unusable; its `best.pth` is the step-4,000 model.
- **Predictions:** gain at most 0.3 dB over the control: **held** (it is slightly below). Flow drift 0.5-2 px: **held** (1.4 px at 2,000 steps, then runaway).
  Instability: **occurred**.
- **Decision rule:** the probe is within 0.3 dB of the control, so there is no evidence of headroom; **conclusion: tuning SEA-RAFT through this loss has no
  measurable benefit here, and without the deviation penalty (or with a higher rate) it is unstable.** The probe changed two settings at once (penalty off,
  rate up), so it cannot say which one caused the divergence; a middle setting (`lam` 0.01 with lr 1e-4) was **not** tested. The penalty in Model C
  (as in the proposal) is therefore doing real work, or the lower rate is; which, is untested.
- Model C and its control are unaffected. The probe is **not** part of the final model set.

**Exact commands and artifacts for the three runs above** (all from `rtx4900/`, Git Bash, venv Python; common part
`--vimeo_root ../vimeo_triplet --init_gen runs/B_flow20_aug/best.pth --out runs --raft_scale 0 --bs 16 --steps 8000 --val_every 2000 --workers 8 --seed 0`):
- control: `python scripts/train_flow_finetune.py <common> --name C_control_tskh432 --freeze_raft`
- Model C: `python scripts/train_flow_finetune.py <common> --name C_tskh432`
- probe: `python scripts/train_flow_finetune.py <common> --name C_probe_tskh432 --lam 0 --lr_raft 1e-4`
- Code: `scripts/train_flow_finetune.py` and `models/frame_interp/vimeo90k.py` as committed in `6b64474`; neither was edited after the control
  run started (checked: unchanged in the working tree). SEA-RAFT weights `MemorySlices/Tartan-C-T-TSKH432x960-M`, config `config/eval/sintel-M.json`.
- Artifacts (gitignored, not in the repository): `runs/<name>/best.pth`, `last.pth` (generator, 31 MB each), `raft_best.pth`, `raft_last.pth`
  (SEA-RAFT, 79 MB each), `config.json`. Logs: `CSC490/C_control.log`, `C_ft.log`, `C_probe.log`. They must be shared with teammates by hand.
- Pilot (300 steps, batch 16, validation on the last 200 triplets) outputs were in a scratch folder and are not kept.

**Final model set, frozen before the test pass (19 Oct, 19:00):** A, B, B_flow20, B_flow20_aug (all with cached spring540-M flows at scale 1), the control
`C_control_tskh432` (best checkpoint, step 6,000) and Model C `C_tskh432` (best checkpoint, step 4,000), each evaluated once on the 3,782 test
triplets with `inference/compare.py` (the control and Model C use their own live TSKH432-M flows at scale 0). Best checkpoints are those chosen on
validation. The probe is excluded because it diverged. No result from the test split will be used to change this set or any setting.

**Test-split results of the frozen final set** (19 Oct, 18:59-19:06; 3,782 official test triplets; `inference/compare.py --split test --cache ../flows`,
four comparisons, run once; outputs `inference/results/final_{aug_vs_C,aug_vs_control,control_vs_C,A_vs_aug}/`, console logs `CSC490/final_test_c/`;
PSNR / SSIM are per-triplet means, LPIPS is AlexNet; CIs are bootstrap over triplets, so they do **not** include training randomness):

| Model | PSNR (dB) | SSIM | LPIPS (lower better) |
|---|---|---|---|
| Average of I0, I1 (no learning) | 25.613 | 0.7553 | 0.0989 |
| Warp blend, spring540-M flow (no learning) | 32.957 | 0.9521 | 0.0411 |
| A (image only) | 33.507 | 0.9455 | 0.0422 |
| B_flow20 (spring540-M flow, scale 1; section 12) | 34.386 | 0.9611 | 0.0262 |
| **B_flow20_aug** (spring540-M flow, scale 1) | **34.571** | **0.9617** | 0.0266 |
| Control (TSKH432-M frozen, scale 0, adapted generator) | 34.494 | 0.9614 | 0.0271 |
| Model C (TSKH432-M fine-tuned, scale 0) | 34.492 | 0.9613 | 0.0270 |

Paired differences (second minus first; 95% CI; "win" = share of triplets where the second is better):
- B_flow20_aug − A: **+1.063 dB** [+1.019, +1.111], win 88.8%; SSIM +0.0162; LPIPS −0.0156 [−0.0169, −0.0144].
- Model C − B_flow20_aug: −0.079 dB [−0.095, −0.062], win 40.5%; LPIPS +0.0004 [+0.0003, +0.0005].
- Control − B_flow20_aug: −0.077 dB [−0.094, −0.060], win 40.7%; LPIPS +0.0005 [+0.0004, +0.0006].
- **Model C − control: −0.001 dB [−0.011, +0.008], win 52.7%; LPIPS −0.0001 [−0.0002, −0.0000]: no difference.**

**Speed and memory** (RTX 5090, 448x256, batch 1, 50 iterations; `bench_fix` run after correcting the benchmark, see below):
B_flow20_aug with spring540-M at scale 1: generator 8.4 ms + SEA-RAFT, **46.8 ms end to end (21.4 fps), 939 MB peak**.
Model C with TSKH432-M at scale 0: **24.7 ms end to end (40.6 fps), 203 MB peak**; parameters 7.71M generator plus the 19.7M SEA-RAFT.
The TSKH432-M pipeline at scale 0 is about 1.9x faster and uses about 4.6x less memory, because scale 0 skips the 2x upsampling.

**Reading:**
- The pre-registered result is confirmed on the test split: fine-tuning SEA-RAFT through the interpolation loss gives **nothing measurable** (−0.001 dB
  against its budget-matched control).
- Our best interpolation quality remains `B_flow20_aug` with spring540-M flow (34.571 dB, +1.06 dB over A). The TSKH432-M pipelines are
  0.08 dB lower, a small but detectable difference over test triplets (one seed), for **almost half the latency and a fifth of the memory**.
  So the requested checkpoint is a usable base that trades a little PSNR for speed and memory; it does not improve interpolation.
- The same ordering held on validation, but validation was optimistic by about 0.26 dB for every B-type model (B_flow20_aug 34.832 vs 34.571 on test;
  control and Model C best 34.749 / 34.762 vs 34.494 / 34.492). Quote test numbers in the report; the validation split has only 4 source-sequence folders.
- Caveats: one seed per model (training variance not in the CIs); `lam`, learning rates and the 8,000-step budget untuned; flow accuracy of the
  fine-tuned network not measured at that point (done later, section 18); the Warp-blend row uses spring flow, TSKH432-M's own warp blend is about 0.13 dB lower on validation.

**Benchmark bug found and fixed while writing this up.** In the four `final_*` reports the end-to-end time and fps of Model C and the control are
**invalid**: for B-type models `compare.py` always added the *shared* SEA-RAFT's timing (spring540-M, scale 1, 38 ms), not the model's own network, so
they showed about 46 ms. Their peak memory (203 MB) was measured correctly. The timing now uses the model's own SEA-RAFT (CHANGES.md); the correct
figures are in the paragraph above (from `inference/results/bench_fix/`). PSNR / SSIM / LPIPS and the paired statistics in those reports are not affected.
Also: in those reports `B_flow20_aug` appears under the label "Model B (flow/20)" because the default label does not show the augmentation flag.

### 17. Extra seeds for A, B_flow20 and B_flow20_aug: design (written BEFORE running; 19 Oct 2026, 19:20)
Why: every headline gap so far rests on one seed (the test-set CIs cover test-triplet variation only). The claims that need replicating are
B_flow20_aug − A (+1.06 dB on test), B_flow20 − B (+0.99 dB; section 12) and the small B_flow20_aug − B_flow20 difference (+0.19 dB on test, +0.17 on
validation). Raw B is not rerun (the proposal's plain B is a tie with A on PSNR and not part of the headline).

**Runs.** Seeds 1 and 2 (seed 0 already exists) for A, B_flow20 and B_flow20_aug: six runs, each exactly the commands of section 11 / 15 with only `--seed`
changed and a new `--name` (`A_s1`, `A_s2`, `B_flow20_s1`, `B_flow20_s2`, `B_flow20_aug_s1`, `B_flow20_aug_s2`; 100,000 steps, batch 16, lr 1e-4,
`--workers 8`, same cache and validation split). Seed changes weight initialisation, loader shuffling, crop / flip / reversal draws and the
augmentation generator (seed + 7). About 3.3 h each when run alone, about 20 h in total. Two training lanes run in parallel on the one GPU
(peak memory of these runs is small; 32 CPU threads) **if** each lane keeps most of its solo speed; this is checked in the first minutes and the lanes are
made sequential otherwise. Order: lane 1 = A_s1, A_s2, B_flow20_s1; lane 2 = B_flow20_aug_s1, B_flow20_aug_s2, B_flow20_s2 (the headline pair first).

**Evaluation.** Each new run's `best.pth` (best validation PSNR) is evaluated once on the 3,782 test triplets with `inference/compare.py`; the numbers are
replicates, no setting or checkpoint is chosen from test. Summary per model: mean and sample standard deviation over the three seeds (seed 0 included) of
test PSNR, SSIM and LPIPS, plus the per-seed paired differences.

**Predictions (recorded in advance):**
- Seed-to-seed standard deviation of test PSNR within a model: 0.05-0.15 dB.
- B_flow20_aug − A stays above +0.8 dB in every seed (the +1.06 dB is not a seed accident).
- B_flow20 − B (the ÷20 effect) is not re-measured here (no new raw-B runs), so no prediction.
- B_flow20_aug − B_flow20 (+0.19 dB test) is **not** reliably reproduced: its mean over seeds is below +0.3 dB and its sign differs in at least one seed.

**Decision rules:** a difference between two models is reported as real only if it has the same sign in all three seed pairs and its mean exceeds
the larger of the two models' seed standard deviations; otherwise it is reported as "not distinguishable from seed noise". Three seeds give only a rough
standard-deviation estimate, which is stated wherever it is used.

**Limits:** three seeds per model is few; the seeds share the same data, split and cache; the validation split has four sequence folders; training
randomness is the only variation (not data-split variation); no Sintel flow-accuracy dimension.

**Results so far** (20 Oct, 10:35; A and B_flow20_aug have all three seeds; B_flow20 seeds 1 and 2 were still training: steps 56,000 and 28,000 of 100,000
at 10:23). Runs `A_s1`, `A_s2`, `B_flow20_aug_s1`, `B_flow20_aug_s2` ran 19 Oct 19:40 to 20 Oct 08:54 in the two lanes (exit 0, no errors; logs
`CSC490/seeds/*.log`; run time 5.7-7.0 h each). Concurrency note: the two lanes each ran at roughly 55-60% of the solo speed, so total throughput was
about the same as sequential runs; the check promised above (compare lane speeds in the first minutes) was **not** carried out at the time, and the
lanes simply ran to completion. Best validation PSNR (dB): A 33.690 / 33.556 / 33.744 (seeds 0/1/2); B_flow20_aug 34.832 / 34.823 / 34.799.

Test split (3,782 triplets; each run's best-validation checkpoint evaluated once with `compare.py --labels ... --no_bench`; outputs
`inference/results/seeds_{1,2,3}/`, console logs `CSC490/seeds/eval_*.txt`; aggregated with `scripts/diagnostics/seed_summary.py`):

| Model | PSNR seed 0 / 1 / 2 | mean | std (3 seeds) | SSIM mean | LPIPS mean |
|---|---|---|---|---|---|
| A | 33.507 / 33.431 / 33.604 | 33.514 | 0.087 | 0.9456 | 0.0420 |
| B_flow20_aug | 34.571 / 34.561 / 34.521 | 34.551 | 0.026 | 0.9615 | 0.0271 |

- **B_flow20_aug − A: +1.063 / +1.130 / +0.916 dB (mean +1.037)**: same sign in all three seeds and larger than either model's seed standard deviation,
  so it is **real by the decision rule** (three seeds; the standard deviations are rough). The prediction "above +0.8 dB in every seed" **held** (smallest +0.916).
- Seed standard deviation: A 0.087 dB (inside the predicted 0.05-0.15 range); B_flow20_aug 0.026 dB (below it, i.e. more stable than predicted).
  A varies more between seeds than the augmented model: A's range is 0.17 dB on test, B_flow20_aug's 0.05 dB.
- These replicate the seed-0 numbers (section 12, 15): A 33.507 and B_flow20_aug 34.571 were seed 0 and sit near the middle of their seed ranges.
- Still pending: the B_flow20 seeds, needed for the B_flow20_aug − B_flow20 comparison (prediction: not reliably reproduced) and for the B_flow20 mean and spread.

**Final seed results** (20 Oct, 13:46). `B_flow20_s1` ran 07:24-12:48 (best validation 34.684) and `B_flow20_s2` 08:54-13:45 (best validation 34.678), exit 0, no errors; each
best-validation checkpoint evaluated once on the 3,782 test triplets (`inference/results/seeds_{4,5}/`, aggregate `CSC490/seeds/summary.json`, produced by
`scripts/diagnostics/seed_summary.py "inference/results/seeds_*"`). All three models now have three seeds (0, 1, 2).

| Model | PSNR seed 0 / 1 / 2 | mean | std | SSIM mean | LPIPS mean (std) |
|---|---|---|---|---|---|
| A | 33.507 / 33.431 / 33.604 | 33.514 | 0.087 | 0.9456 | 0.0420 (0.0009) |
| B_flow20 | 34.386 / 34.416 / 34.356 | 34.386 | 0.030 | 0.9610 | 0.0266 (0.0007) |
| **B_flow20_aug** | 34.571 / 34.561 / 34.521 | **34.551** | 0.026 | 0.9615 | 0.0271 (0.0009) |

Per-seed paired differences in test PSNR (dB), same seed in both models:
- B_flow20_aug − A: +1.063 / +1.130 / +0.916, mean **+1.037**: same sign in all seeds, larger than both models' seed std: **real by the rule**.
- B_flow20 − A: +0.879 / +0.985 / +0.752, mean **+0.872**: **real by the rule** (the ÷20 flow scaling variant also beats A in every seed).
- B_flow20_aug − B_flow20: +0.184 / +0.145 / +0.165, mean **+0.165**: same sign in all seeds, larger than both seed stds: **real by the rule**, but small.

**Predictions against outcome:** seed std 0.05-0.15 dB: A 0.087 **held**; B_flow20 0.030 and B_flow20_aug 0.026 were *below* the predicted range (these models are more stable than
predicted). B_flow20_aug − A above +0.8 in every seed: **held** (smallest +0.916). B_flow20_aug − B_flow20 "not reliably reproduced: mean below +0.3 and sign differing in at least one seed":
the mean part **held** (+0.165), the sign part **did not** (all three positive): the augmentation gives a small but consistent gain.
**Conclusions that now have seed support:** flow guidance (÷20 scaling) beats the image-only model by about +0.9 dB and flow guidance trained with flow corruption by about +1.0 dB on the test
split; the augmentation adds about +0.17 dB on top of the scaling. **Caveats:** three seeds per model is few, so the standard deviations are rough (the rule compares a mean difference with them);
the seeds share data, split and flow cache; test-triplet confidence intervals in earlier sections do not include training variance, these seed results do for the three models. Raw B was not rerun
(one seed only), so statements about raw B remain single-seed.

### 18. Sintel check of the fine-tuned flow and of the uncertainty map: design (written BEFORE running; 20 Oct 2026, 12:30)
**Correction to earlier statements.** Sections 8, 14, 15 and 16 describe the Sintel checks as waiting on "Rahul's data and results". His interim report
(13 Oct, the only material he has) is already his full result, so nothing further is coming from him. What the report does give (200 Sintel training pairs per pass,
clean and final, native resolution, `--scale` as in the SEA-RAFT eval configs, mean EPE over both passes, occluded pixels not excluded; seen-in-training caveat as stated there):
TSKH432x960-M mean EPE 0.494 (clean 0.420, final 0.567), spring540x960-M 1.720; and, for uncertainty, a **model-level** rank correlation of +0.97 between the mean predicted
uncertainty and true EPE across the 12 checkpoints, with a **per-pixel** correlation within a single model of only about 0.41 on average, so uncertainty "is better for ranking
models than for locating individual mistakes". It does **not** contain: the EPE of *our* fine-tuned SEA-RAFT, the EPE of the pipeline we actually used (spring540-M at
scale 1 on Vimeo-sized frames), or per-pixel uncertainty measured with our `estimate_flow_unc` map. Those are what we still need.
We therefore obtain Sintel ourselves: the official `MPI-Sintel-complete.zip` (5.6 GB, public, free for research; terms to be confirmed on the Sintel site and used for
evaluation only, not redistributed) is downloaded to `CSC490/sintel_download/`, extracted (training folders only) to a separate new folder, and read with isolated Python.

**Questions and design** (200 evenly spaced training pairs per pass, clean and final, as in the report, no training, no Vimeo):
1. *Did fine-tuning damage the flow?* EPE (mean over pixels, then over pairs; also % pixels > 1 px and > 3 px) of: the original TSKH432-M at scale 0; Model C's
   fine-tuned SEA-RAFT (`raft_best.pth`, step 4,000); spring540-M at scale 1 (the flow our headline pipeline uses). The probe's SEA-RAFT is not evaluated (it diverged and is
   excluded from the final set).
2. *Does our uncertainty map track real error?* Per-pixel Spearman correlation between `estimate_flow_unc` and EPE per pair (mean over pairs), and a
   sparsification curve: EPE of the retained pixels as the most uncertain 10/20/50% are removed.
3. Native resolution first (comparable to the report), then a Vimeo-like 448x256 downscale with flow rescaled, to see whether conclusions change at our working size.

**Predictions (recorded in advance):**
- P1: Model C's EPE is within 0.02 px of the original TSKH432-M (the flow moved only 0.1 px on Vimeo; if Sintel moves it more, that is a flag), i.e. fine-tuning on Vimeo
  did not damage Sintel flow accuracy.
- P2: our pipeline's estimator (spring540-M, scale 1) has clearly higher EPE than TSKH432-M on Sintel, consistent with the report (1.72 vs 0.49), even though it interpolated
  slightly better on Vimeo; this decouples flow accuracy from interpolation quality.
- P3: per-pixel Spearman correlation between our uncertainty map and EPE averages 0.3-0.5 (the report found 0.41), and the sparsification curve falls monotonically (removing
  uncertain pixels lowers the EPE of the rest).
**Decision rules:** if Model C's EPE is more than 0.05 px above the original, report that fine-tuning degraded the flow; if the sparsification curve is not monotonic or the
correlation is below 0.2, the map is not usable as a selector input without a different formulation. Limits: Sintel is seen-in-training for both TSKH432-M and spring540-M
(Spring and Sintel respectively), so absolute EPE is optimistic, only comparisons between checkpoints are meaningful; synthetic data; 200 pairs per pass; one seed of
fine-tuning; no result here says anything about animation.

**Which SEA-RAFT parameters Model C trains (answered 20 Oct).** All of them: 19.66M of 19.66M parameters have `requires_grad` (one AdamW, lr 1e-5, weight decay 1e-5,
gradient clip 1.0), with the BatchNorm statistics frozen (the network runs in eval mode). A one-batch backward pass on a real Vimeo pair (scale 0) gave a gradient to every
module and a non-zero gradient to about 95% of individual weights: context encoder 94%, feature encoder 99%, update block 87%, initial convolution 100%, upsampling weights
100%, flow head 63% (single batch, indicative). So the small movement of the flow (0.1 px) comes from the small learning rate, the 0.01 deviation penalty and the short budget,
not from freezing layers.
**Decision (deferred, pre-registered):** keep full unfreezing with the penalty as the documented Model C, since it is the proposal's definition and the only stable setting found
(the permissive probe diverged). Partial unfreezing is **untested** and not chosen. On Vimeo the choice cannot be decided, because tuning the flow made no difference there (every
variant would tie). It becomes testable on animation, where the flow may need to change. Planned arms at that stage, with identical data, seed and step budget, selected on animation
validation and evaluated once on a frozen test split: (1) frozen SEA-RAFT (control; if it matches the others, freezing is the best choice), (2) all parameters with the penalty at
lr 1e-5, (3) encoders only (context and feature encoders, about 16.5M parameters; the domain shift to line art is mostly appearance, a hypothesis), (4) update block and
flow head only (about 2.1M parameters; least room to drift). Preconditions: the zero-shot animation evaluation and this Sintel check.

**Progress (20 Oct, 12:50).** Sintel downloaded (5,627,783,629 bytes, equal to the size the server advertised; every zip member passed its CRC check) and only
`training/clean`, `training/final`, `training/flow` extracted (23 sequences; 1,064 + 1,064 frames, 1,041 flow files) to `CSC490/sintel_data/`. The evaluation script is
`scripts/diagnostics/sintel_flow_check.py` (200 evenly spaced pairs per pass; `--down 0.4375` gives a Vimeo-like 448 px width). A 6-pair smoke test (not a result)
showed three things that change the design:
- The original TSKH432-M gave mean EPE 0.489 on those 6 pairs, close to the 0.494 of the report, so the evaluation path looks right.
- **Protocol:** spring540-M at scale 1 on native 1024x436 Sintel frames gave EPE about 9 px, because 2x upsampling to 2048 px is far outside its working range. That is
  not our pipeline's regime (Vimeo frames are 448 px wide, upsampled to 896). The fair test of our pipeline is therefore the **Vimeo-like protocol** (`--down 0.4375`); the
  native protocol is kept only for comparability with the report. Both are run.
- Model C's uncertainty map looked degraded on those 6 pairs (negative Spearman, a sparsification curve that rises again). This was **not** predicted, so it is added
  now as a prediction before the full run:
  P4 (added before the full results): the fine-tuned SEA-RAFT's *uncertainty* is worse than the original's (lower per-pixel Spearman with the true error, and a
  non-monotonic sparsification curve), even if its EPE is close to the original's, because the interpolation loss supervises only the two flow channels of the flow head's six
  output channels; the mixture-weight and log-scale channels, which share the same head, receive no supervision and can drift. If true, a fine-tuned SEA-RAFT must not be used as an uncertainty
  source (for example for a selector) without re-training or re-calibrating that part.

**Results** (20 Oct, 12:43-12:54; `scripts/diagnostics/sintel_flow_check.py --pairs 200`, 200 evenly spaced pairs of 1,041 per pass, clean and final; native run 8 min,
Vimeo-like run 3 min; raw outputs `CSC490/diag_sintel/{native,vimeolike}.{txt,json}`; no training; Sintel is in the training data of both checkpoints, so absolute EPE is
optimistic and only the comparison between variants is meaningful). EPE in px, mean over all pixels (occluded included) and then over pairs.

*Native resolution (1024x436), comparable to Rahul's report:*

| Variant | EPE clean / final / mean | > 1 px (clean / final %) | > 3 px (%) | Spearman(unc, EPE) clean / final |
|---|---|---|---|---|
| TSKH432-M original, scale 0 | 0.421 / 0.568 / **0.495** | 4.17 / 5.99 | 1.69 / 2.44 | +0.109 / +0.148 |
| Model C SEA-RAFT (tuned), scale 0 | 0.472 / 0.602 / **0.537** | 4.30 / 6.30 | 1.78 / 2.53 | **−0.184 / −0.156** |
| spring540-M, scale 0 | 1.284 / 2.162 / 1.723 | 7.28 / 13.11 | 3.57 / 6.63 | +0.255 / +0.293 |
| spring540-M, scale 1 (our pipeline's setting) | 3.022 / 3.760 / 3.391 | 8.31 / 15.19 | 5.90 / 10.75 | +0.249 / +0.260 |

*Vimeo-like (frames and flow rescaled to 448 px wide; our working size), the fair test of the pipeline we used:*

| Variant | EPE clean / final / mean | > 1 px (clean / final %) | > 3 px (%) | Spearman(unc, EPE) clean / final |
|---|---|---|---|---|
| TSKH432-M original, scale 0 | 0.495 / 0.847 / **0.671** | 6.42 / 8.86 | 2.51 / 4.20 | +0.137 / +0.184 |
| Model C SEA-RAFT (tuned), scale 0 | 0.487 / 0.808 / **0.647** | 6.48 / 8.86 | 2.54 / 4.23 | **−0.212 / −0.149** |
| spring540-M, scale 1 (our pipeline) | 0.565 / 1.000 / **0.782** | 5.17 / 9.10 | 2.60 / 4.68 | +0.223 / +0.272 |
| spring540-M, scale 0 | 0.696 / 1.073 / 0.884 | 7.75 / 10.98 | 3.29 / 5.38 | +0.229 / +0.268 |

Sparsification (mean EPE of the pixels left after removing the 0 / 10 / 20 / 50% most uncertain; clean | final), native: original 0.421 0.134 0.106 0.097 | 0.568 0.205 0.148
0.120; Model C 0.472 0.159 0.144 0.167 | 0.602 0.236 0.193 0.209. Vimeo-like: original 0.495 0.227 0.170 0.138 | 0.847 0.487 0.345 0.193; Model C 0.487 0.250 0.216 0.244 | 0.808 0.495 0.385 0.306.

**Checks:** the evaluation path reproduces the report: original TSKH432-M 0.495 vs 0.494 in the report (clean 0.421 vs 0.420, final 0.568 vs 0.567), spring540-M at scale 0
1.723 vs 1.720. Our per-pixel Spearman values (0.1-0.3) are lower than the 0.41 mean quoted in the report; the definitions differ (ours: the project's uncertainty map, rank correlation
over 50,000 random pixels per pair), so the numbers are not directly comparable.

**Predictions against outcome:**
- P1 (Model C within 0.02 px of the original): **did not hold, but the sign depends on the protocol**. Native: +0.042 px worse (0.537 vs 0.495, +8.5%); Vimeo-like: 0.024 px *better*
  (0.647 vs 0.671, -3.6%). Both are below the pre-registered 0.05 px "degraded" threshold, so fine-tuning on Vimeo neither clearly damaged nor clearly improved Sintel accuracy
  (200 pairs, no confidence intervals computed, one fine-tuning seed). The small shifts go in the direction one would expect from training on small frames.
- P2 (our pipeline's estimator clearly worse on Sintel than TSKH432-M): **held**: native 3.39 vs 0.50; Vimeo-like 0.782 vs 0.671 (+0.11 px, +17%). Yet on Vimeo interpolation the spring
  pipeline was slightly *better* (warp blend 33.22 vs 32.83 dB on validation; B_flow20_aug 34.83 vs 34.68). **Flow accuracy on Sintel does not rank the checkpoints by interpolation
  quality on Vimeo.**
- P3 (per-pixel Spearman 0.3-0.5, sparsification monotonic): **mostly not**: for the original and spring checkpoints the correlation is positive but only 0.11-0.29, while the
  sparsification curves are monotonic and strong (removing the 10% most uncertain pixels cuts the EPE by 54-68%); the rank correlation understates a map that is mostly near zero with a few large values.
- P4 (the fine-tuned uncertainty is worse): **held**: Model C's per-pixel correlation is *negative* in all four cells (-0.15 to -0.21), and its sparsification curve rises again beyond
  20% removal (native clean and final, Vimeo-like clean). It still finds the worst 10% of pixels (EPE 0.47 to 0.16 at native, clean).

**Decision-rule outcome and reading:** fine-tuning did **not** degrade the flow by the 0.05 px rule, so Model C's SEA-RAFT remains a usable flow estimator; its **uncertainty output is
damaged** and must not be used as an uncertainty source (for example for a selector) without re-training or re-calibrating that part of the head. The cause is not tested; the plausible one
is that the interpolation loss supervises only the two flow channels of the six-channel head. For presentations: our Vimeo pipeline's estimator (spring540-M at scale 1) is about 17% less
accurate than TSKH432-M on Sintel at our working size, and the Sintel ranking does not predict interpolation quality on Vimeo. Limits: Sintel is seen-in-training for both families; 200 pairs; no
CIs; one fine-tuned model; synthetic data; nothing here concerns animation.

### 19. Animation data: what was checked and the next step (20 Oct 2026, 14:00)
**Checked from the datasets' own pages (fetched 20 Oct; terms must still be read in full before any redistribution; both are used for evaluation and research only):**
- **AnimeRun** (project page `lisiyao21.github.io/projects/AnimeRun`): "Dataset is released under CC-BY-NC 4.0 License" (non-commercial; fine for coursework), code MIT. Content as stated on the
  page: renderings of three open-source films (Agent 327: 8 clips / 741 frames; Caminandes 3: 16 clips / 1,565 frames; Sprite Fright: 6 clips / 513 frames; total 30 clips, 2,891 frames),
  colour frames, **black-and-white contour-line frames**, and **pixel-level ground-truth optical flow** plus region-level segment matching. Frame size, flow format and train/test split are
  not stated on the page (to be checked after download). Download: one Google Drive file linked from the page.
- **ATD-12K** (`github.com/lisiyao21/AnimeInterp`): 12,000 animation triplets (folders `train_10k`, `test_2k_ann` imply about 10,000 train and 2,000 annotated test triplets, JSON
  annotations for the test set, precomputed SGM flows); download links on Google Drive and OneDrive; **the README states a licence only for the code (MIT), none for the data**; a third-party
  mirror lists the archive at about 17 GB. Not downloaded.
**Decision:** AnimeRun first. It is small, has ground-truth flow (so vanilla SEA-RAFT against Model C's SEA-RAFT can be compared as flow estimators, not only through interpolation) and has
contour-line frames, the closest thing to the "sketch" data of the team's goal. ATD-12K afterwards as the larger interpolation set once its terms are clearer. The archive is downloaded with
`gdown` (installed into the project venv, version 6.4.2; its CLI takes the file ID, not `--fuzzy`; the first attempt with `--fuzzy` failed with an argument error and downloaded nothing) into `CSC490/animerun_download/` (new empty folder, untrusted data), extracted to a separate folder and read with isolated Python.
**Plan after download (all zero-shot, no training; design to be written down with predictions before results):** (1) flow error (EPE) of vanilla SEA-RAFT (TSKH432-M and spring540-M) and Model C's
SEA-RAFT against the ground truth, on colour and on contour frames; (2) interpolation on consecutive-frame triplets (t, t+1, t+2) split by film: vanilla SEA-RAFT warp blend, A, B_flow20_aug, the control
and Model C; (3) only then decide on animation-stage training (the unfreezing ablation of section 16). Limits already known: 30 clips is small; consecutive rendered frames may not match the eased,
held-frame timing of hand-drawn animation; contour frames are rendered lines, not hand sketches.

**AnimeRun downloaded and inspected (20 Oct, 15:18).** `AnimeRun_data.zip`, 22,307,813,808 bytes (22.3 GB; much larger than the "small" the frame count suggested), via `gdown`; 51,368 files,
top folder `AnimeRun_v2/{train,test}/` with `Frame_Anime` (colour frames; per scene `color_1`, `color_2`, `color_3` for the Agent 327 scenes and `original` for the others), `contour` (one
line-art PNG per frame), `Flow/<scene>/{forward,backward}/*.flo` (ground-truth optical flow), `LineArea`, `Segment`, `SegMatching`, `UnmatchedForward/Backward`. **The split is by scene**: 20
train scenes and 10 test scenes (test: agent_basement1_descent, agent_indoor2_fighting, cami_02_05_A, cami_03_01_A, cami_06_04_A, cami_07_01_A_part1, cami_07_01_A_part2, cami_10_1_A,
sprite_050_0150_A, sprite_080_0010_A), but the same three films appear in train and test, so it is **not a film-level split**. The test subset needed for the zero-shot evaluation
(test `contour`, `Flow`, and `Frame_Anime` variants `color_1` / `original` only) is extracted by an isolated Python process (`-I`; `zipfile` verifies each member's CRC while reading) to
`CSC490/animerun_data/`. Not checked yet: frame size, `.flo` header, and which frame pair a flow file belongs to (the file numbering is not the same across scenes, e.g. `Image0187.flo`
versus `0092.flo`); this is verified with a warp test, as for the Vimeo flows, before any number is trusted.

### 20. Zero-shot animation evaluation on AnimeRun test scenes: design (written BEFORE any result; 20 Oct 2026, 15:19)
Question: on animation frames, how good is the Vimeo-trained pipeline, and does Model C beat the vanilla SEA-RAFT baselines? No training, no animation data used for fitting anything.
Data: AnimeRun test scenes only (10 scenes), two modalities: **colour** (`color_1` / `original`) and **contour** (line-art frames).

**Part 1, flow accuracy** (ground-truth flow, forward direction, endpoint error in px, mean over all pixels then over pairs, plus % above 1 and 3 px): vanilla TSKH432-M (scale 0), vanilla
spring540-M (scale 1 and 0), and Model C's SEA-RAFT (scale 0), on colour and on contour frames, at native frame size, on up to 300 evenly spaced pairs per modality.
**Part 2, interpolation** on consecutive-frame triplets (t, t+1, t+2; target t+1), up to 300 evenly spaced triplets per modality: PSNR, SSIM, LPIPS (AlexNet) of: the training-free warp blend
with vanilla TSKH432-M flow and with vanilla spring540-M flow; the image-only A; B_flow20_aug (live spring540-M flow, scale 1, as in our headline pipeline); the control; and Model C (own live
flow, scale 0), all as trained on Vimeo, plus the frame average. Paired differences with bootstrap CIs over triplets. Models are fully convolutional; frames are padded to a multiple of 8.

**Predictions (recorded in advance):**
- P1 (flow, colour frames): TSKH432-M has lower EPE than spring540-M (as on Sintel); EPE on animation is higher than on Sintel at comparable size (flat colour regions); Model C's EPE is
  within 0.1 px of the original's.
- P2 (flow, contour frames): EPE at least twice as high as on colour frames for every variant (line art has little texture to match).
- P3 (interpolation, colour): every learned model beats the vanilla warp blend of the *same* estimator; Model C is about equal to the control; B_flow20_aug is within 0.3 dB of Model C.
- P4 (interpolation, contour): the advantage of flow-guided models over the image-only A shrinks or reverses compared with colour frames (flow is less reliable on line art), and all models score
  lower on animation than on Vimeo (domain shift).
- P5 (the team's goal, "ours beats SEA-RAFT"): Model C beats the vanilla TSKH432-M warp blend by more than 1 dB on colour frames; on contour frames the margin is smaller and could be negative.
**Decision rules:** the statement "Model C is better than the vanilla SEA-RAFT baseline on animation" is made only if, on the same triplets, Model C is ahead in PSNR **and** LPIPS with a paired
95% CI excluding 0, on **both** modalities; otherwise the result is reported as mixed and per modality. Which flow estimator is better on animation is judged by the ground-truth EPE of Part 1, not by
interpolation PSNR (section 18 showed the two can disagree).
**Confound to state with any result (from the teammate's literature report, section 21):** every SEA-RAFT checkpoint used here was trained on data that includes MPI-Sintel ("S" in
TSKH, and the spring checkpoint is a TSKH fine-tune), a computer-animated open movie made with the same kind of pipeline as AnimeRun's sources (open-source 3D films). A "zero-shot on
animation" result is therefore partly confounded by prior exposure to rendered animation and must not be described as clean zero-shot generalisation.
**Limits:** 10 test scenes from three films, so triplets are strongly clustered by scene and the CIs over triplets are optimistic; zero-shot only; rendered 3D-to-2D animation, not hand-drawn
animation; contour frames are rendered lines, not hand sketches; consecutive rendered frames may not show the eased or held timing of hand-drawn animation; the generator and A were trained on
Vimeo only; Sintel-style checkpoints saw synthetic data, Model C's fine-tuning saw Vimeo.

**Results of the zero-shot AnimeRun evaluation** (20 Oct, flow 15:21-15:25, interpolation 15:25-15:33; `scripts/diagnostics/animerun_check.py {flow,interp} ... --n 300`; 300 evenly spaced pairs / triplets
per modality from the 10 test scenes; no errors; raw outputs `CSC490/diag_animerun/{flow.txt,interp.txt,interp_per_triplet.csv}`). Mean ground-truth motion of the sampled pairs 18.2 px (Vimeo: about 6 px;
Agent 327 scenes above 30 px). Flow files are named by source frame, forward `k.flo` maps frame k to k+1 (verified with a warp test, section 19).

*Part 1, flow error (EPE, px; all pixels; native frame size):*

| Variant | colour | contour | > 1 px / > 3 px (colour, %) | colour by film: agent / cami / sprite |
|---|---|---|---|---|
| TSKH432-M original, scale 0 | **5.53** | 6.68 | 30.2 / 17.1 | 7.39 / 5.98 / 1.02 |
| Model C SEA-RAFT (tuned), scale 0 | 6.12 | 6.94 | 30.6 / 17.5 | 9.33 / 6.22 / 1.03 |
| spring540-M, scale 1 (our headline pipeline) | 13.65 | 11.91 | 59.7 / 44.5 | 24.52 / 11.88 / 4.61 |
| spring540-M, scale 0 | 11.33 | 11.22 | 54.9 / 36.1 | 19.61 / 10.25 / 3.42 |

*Part 2, interpolation (mean over 300 triplets per modality; PSNR dB / SSIM / LPIPS; models are the Vimeo-trained ones, unchanged):*

| Method | colour PSNR / SSIM / LPIPS | contour PSNR / SSIM / LPIPS |
|---|---|---|
| Frame average | 20.99 / 0.732 / 0.209 | 17.49 / 0.650 / 0.219 |
| Warp blend, TSKH432-M flow (no learning) | 25.40 / 0.865 / 0.122 | 21.17 / 0.824 / 0.146 |
| Warp blend, spring540-M flow (no learning) | 24.64 / 0.850 / 0.167 | 21.26 / 0.823 / 0.180 |
| A (image only) | 24.43 / 0.839 / 0.194 | 20.79 / 0.808 / 0.206 |
| B_flow20_aug (spring flow, scale 1) | 25.20 / 0.856 / 0.150 | 21.49 / 0.833 / 0.155 |
| Control (TSKH432-M frozen) | **25.92** / 0.865 / 0.119 | **21.48** / 0.837 / 0.137 |
| Model C (TSKH432-M tuned) | 25.80 / **0.869** / **0.113** | 21.16 / **0.838** / **0.131** |

Per film, colour PSNR of Model C: agent 23.05, cami 28.53, sprite 19.13 (agent scenes have the largest motion; sprite frames are the hardest per pixel).
Paired differences, first minus second (95% bootstrap CI over triplets; **triplets are clustered by scene, so the CIs are optimistic**):
- Model C − warp blend TSKH432-M: colour PSNR **+0.396** [+0.263, +0.519] (win 67%), LPIPS −0.0088 [−0.0112, −0.0063]; contour PSNR −0.006 [−0.199, +0.161], LPIPS −0.0147 [−0.0174, −0.0119].
- Model C − warp blend spring540-M: colour PSNR +1.160 [+0.978, +1.351], LPIPS −0.054; contour PSNR −0.102 [−0.309, +0.080], LPIPS −0.048.
- Model C − A: colour +1.368 [+1.093, +1.626], LPIPS −0.082; contour +0.373 [+0.135, +0.622], LPIPS −0.075.
- Model C − control: colour −0.122 [−0.249, −0.011], LPIPS −0.0062; contour −0.321 [−0.380, −0.267], LPIPS −0.0061 (the control is slightly ahead in PSNR, Model C slightly ahead in LPIPS).
- B_flow20_aug − Model C: colour −0.598 [−0.796, −0.399], LPIPS +0.037; contour +0.332 [+0.231, +0.436], LPIPS +0.024.
- B_flow20_aug − A: colour +0.769, contour +0.704 (both with LPIPS clearly better).

**Predictions against outcome:**
- P1 (flow, colour): TSKH432-M below spring540-M **held** (5.5 vs 13.6 px); EPE far above Sintel's (0.5 px) **held** (animation: large motion, flat colour); Model C within 0.1 px of the original **did not hold**:
  it is **0.59 px worse** on colour (+11%, and 0.26 px worse on contour), so the Vimeo-tuned flow generalises slightly *worse* to animation.
- P2 (contour EPE at least twice the colour EPE) **did not hold**: contour is only about 1.2x colour for TSKH432-M (6.68 vs 5.53) and lower than colour for spring540-M scale 1; large-motion errors dominate on both.
- P3 (every learned model beats the vanilla warp blend of its own estimator; Model C about equal to its control; B_flow20_aug within 0.3 dB of Model C): partly. Model C beats the TSKH432-M warp blend by +0.40 dB and
  B_flow20_aug beats the spring warp blend by +0.56 dB on colour (**held**); Model C is within 0.12 dB of the control (**held**); B_flow20_aug is **0.60 dB below** Model C on colour (**did not hold**).
- P4 (flow-guided advantage over A shrinks on contour; everything scores lower than on Vimeo): **held**: Model C − A falls from +1.37 (colour) to +0.37 (contour); all methods score 21-26 dB against 34-35 dB on Vimeo.
- P5 (Model C beats the vanilla TSKH432-M warp blend by more than 1 dB on colour): **did not hold** (+0.40 dB). It beats the *spring540-M* warp blend (our headline estimator) by +1.16 dB.
**Decision rule for "Model C is better than the vanilla SEA-RAFT baseline on animation"** (ahead in PSNR and LPIPS, CI excluding 0, on both modalities): **not met**. Against the vanilla TSKH432-M warp blend, Model C is ahead on both
metrics on **colour** frames (+0.40 dB, LPIPS −0.009) but only ahead in LPIPS on **contour** frames (PSNR difference −0.006 dB, CI spans 0). Result to report: **modest and mixed**, better perceptually (LPIPS) on both modalities, a
small PSNR gain on colour only, no PSNR gain on line art.

**Reading:**
- On animation the *flow estimator* matters much more than on Vimeo: our Vimeo-headline pipeline (spring540-M, scale 1) has a 13.6 px EPE here and is 0.6-0.7 dB behind the TSKH432-M pipelines on colour, the reverse of
  the Vimeo ranking (section 16). Large motion (agent scenes, 18 px mean) is where all methods lose most.
- Fine-tuning SEA-RAFT on Vimeo did not help on animation either: the tuned network has a higher EPE than the original (+0.59 px colour) and Model C is slightly behind its frozen control in PSNR (−0.12 / −0.32 dB), though not in
  LPIPS. This supports keeping SEA-RAFT frozen as the default for the animation stage and testing unfreezing only as the planned ablation (section 16).
- Absolute quality is low (about 25 dB colour, 21 dB contour): a large domain gap plus large motion; the contour modality shows the smallest gains from flow guidance.
- **Caveats:** every checkpoint was trained on Sintel (section 21 confound); only 10 test scenes of three films, so scene-level clustering makes the CIs optimistic; 300 of about 1,000 triplets per modality; rendered 3D-to-2D
  animation, not hand-drawn; contour frames are rendered lines; consecutive frames, so no eased or held-frame timing; zero-shot, one seed per model; flow EPE is on all pixels including occluded ones.

### 21. Teammate literature report in `docs/` (pushed 20 Oct) and how it maps onto what exists
Two PDFs by a teammate: a two-page summary and a twelve-page report ("Better Metrics and Sketch Interpolation"; "Evaluation Metrics, Datasets, and Methods for Video/Animation Frame
Interpolation"). The text is written in the second person and states that the sources were checked via arXiv; it flags its own unverified items (the SNU-FILM original paper, the "AutoInbetween"
name, the author attribution of the "Improving the Perceptual Quality of 2D Animation Interpolation" paper). **I have not independently checked the citations or the quoted claims** (for example the
Spearman correlation below 0.6 of LPIPS with human ratings, or the 2025 PSNR-DIV and EDEN references); spot-check before citing in the report.
Its recommendations against the current state of the project:

| Recommendation (tier) | State |
|---|---|
| Report more than PSNR / SSIM / LPIPS: FloLPIPS, optionally DISTS (1) | **Not done**: only PSNR, SSIM and LPIPS(AlexNet). Candidate next step; no code yet. |
| Results by motion-size bucket, SNU-FILM style (1) | **Done on Vimeo** by motion quartile (section 12: +0.3 dB at small motion, +2.0 dB in the fastest quartile); not on animation yet. |
| tOF / temporal consistency over sequences (1) | Not done; AnimeRun has sequences, so it is feasible there. |
| Runtime and memory table (1) | **Done** (sections 12, 16; the benchmark timing bug for Model C was found and fixed). |
| Bootstrap CIs and at least 2 seeds (1) | **Done**: bootstrap CIs everywhere; three seeds for A, B_flow20, B_flow20_aug (section 17). |
| State the SEA-RAFT / Sintel training-data caveat (1) | **Done in the log** (sections 6, 16, 18, 20) and in the README; it is a limitation of any animation result. |
| Flow-corruption robustness (listed as "our design") (1) | **Already done** (sections 14-15: very sensitive to flow errors, largely fixed by augmentation). |
| Zero-shot cross-domain test on ATD-12K (2) | **Started on AnimeRun instead** (section 20); ATD-12K not downloaded, its README states no data licence. |
| Chamfer / weighted Chamfer distance on line maps (3) | **Not done.** AnimeRun's contour frames give line maps directly, so it is feasible for the contour modality. |
| Fine-tune on animation data, region/segment matching, distance-transform module, diffusion approaches, user study (3) | Not started; the unfreezing ablation for the animation stage is planned (section 16). |
The report's order of work (metrics and statistics now, zero-shot ATD-12K next, Chamfer and region matching later) agrees with the plan in section 19.

### 22. Quick novelty check and selector headroom on animation (20 Oct 2026, 16:10)
**Novelty check (three web searches; NOT a literature review, and an absence of hits is not evidence of novelty).**
- *Gating between flow-based and flow-free prediction by a confidence signal:* no paper found that does exactly this. Nearest neighbours: Zoom-In-to-Check (predicts a per-pixel blending mask between two warped images,
  interpretable as an occlusion confidence; arxiv.org/abs/1812.01210), FLAVR (flow-free, avoids flow sensitivity; WACV 2023), AdaCoF (adaptive kernels and offsets; arxiv.org/abs/1907.10244), and, from the proposal,
  error-aware ensembles (Chi et al.) and uncertainty guidance (Plack et al.). The proposed distinction "supervise the *relative benefit* under controlled motion errors" is not ruled out, and not confirmed.
- *Flow accuracy versus interpolation quality:* a Stuttgart study (elib.uni-stuttgart.de, "Analysing the quality of interframe interpolation with optical flow") reports that RAFT flow does not always give better interpolated frames
  than the less accurate ProFlow, on Middlebury, KITTI and Sintel. So "EPE does not predict interpolation quality" has precedent; a systematic multi-checkpoint, cross-domain version with label-free proxies was not found.
- *Training flow-guided interpolation with corrupted flow:* nothing found that does this directly (nearest: a thesis on robustness to obstructions, and a semi-supervised scheme that generates frames and flows, arxiv.org/abs/2403.18092).
  The search engine returned many patents, so coverage is poor; treat as "no direct precedent seen".
**Selector headroom on animation, triplet level (from `diag_animerun/interp_per_triplet.csv`, no new run).** Oracle choice per triplet between the image-only A and a flow model, gain over the better single model:
colour: Model C +0.15 dB (A better by more than 1 dB in 5% of triplets), `B_flow20_aug` +0.17, control +0.14, vanilla TSKH432-M warp blend +0.35; contour: Model C +0.48 (A better by more than 1 dB in 14%),
`B_flow20_aug` +0.14, control +0.24, warp blend +0.69. A three-way oracle (A, `B_flow20_aug`, Model C) gives +0.28 dB (colour) and +0.27 dB (contour) over the best single model. So even where flow errors are common, whole-triplet
gating has small headroom (0.15-0.5 dB, larger against the weakest flow model and on line art). **Spatial (per-block) headroom on animation is not measured**; on Vimeo the 32x32 oracle was about four times the triplet-level value
(section 14), so it could be larger here. Conclusion: the selector is not supported as a stand-alone contribution by the evidence so far; a spatial oracle on animation is the cheap test that would change that.

**Spatial selector oracle on AnimeRun** (20 Oct, 16:24-16:33; `animerun_check.py oracle ... --n 300`; same 300 triplets per modality; no errors; raw output `CSC490/diag_animerun/oracle.txt`). Per-block best-of-two-models PSNR, as
headroom over the better single model (dB); controls are the same run's `best.pth` versus `last.pth`; non-causal upper bound. Single-model mean PSNR: colour A 24.43, `B_flow20_aug` 25.20, Model C 25.81; contour A 20.76, `B_flow20_aug` 21.47, Model C 21.13.

| Modality, pair | 8x8 | 16x16 | 32x32 | 64x64 | whole triplet |
|---|---|---|---|---|---|
| colour: Model C / A | +0.865 | +0.695 | +0.548 | +0.435 | +0.153 |
| colour: B_flow20_aug / A | +0.802 | +0.656 | +0.523 | +0.417 | +0.173 |
| colour: B_flow20_aug / Model C | +0.849 | +0.712 | +0.584 | +0.479 | +0.230 |
| colour controls: Model C best/last, A best/last | +0.449, +0.504 | +0.377, +0.428 | +0.310, +0.353 | +0.252, +0.286 | +0.095, +0.158 |
| contour: Model C / A | **+0.978** | **+0.848** | **+0.747** | +0.665 | **+0.490** |
| contour: B_flow20_aug / A | +0.497 | +0.402 | +0.329 | +0.272 | +0.146 |
| contour: B_flow20_aug / Model C | +0.602 | +0.491 | +0.403 | +0.330 | +0.150 |
| contour controls: Model C best/last, A best/last | +0.298, +0.215 | +0.240, +0.165 | +0.194, +0.126 | +0.157, +0.094 | +0.079, +0.031 |

Reading: (i) on **colour** frames the headroom of 0.5-0.6 dB at 32x32 is only about 0.2 dB above the controls, the same as on Vimeo (section 14); (ii) on **line-art contour** frames the image-only A and Model C are genuinely complementary:
the 32x32 headroom (+0.75) exceeds the controls by about 0.55-0.62 dB, and even whole-triplet choice gains +0.49 dB (A is the better model in 60% of contour triplets); (iii) against the strongest single model on contour (`B_flow20_aug`, 21.47 dB), the
headroom is small (+0.33 over A at 32x32, about 0.15-0.2 dB above the controls). **Verdict:** a selector between A and the flow models has a real but modest ceiling on line art (about 0.5-0.7 dB over noise against the weakest flow model, 0.2-0.3 dB over the strongest
single model), none worth building as a headline contribution; it remains a documented negative / modest result. Caveats as for section 20 (10 test scenes, Sintel confound, one seed per model, the oracle is non-causal and ignores that a selector must be learned).

**ATD-12K download (20 Oct, 16:33): not obtained automatically.** Google Drive refused the request: "Too many users have viewed or downloaded this file recently" (a quota error, may last up to 24 hours; retry later). The README's OneDrive link redirects to a SharePoint
viewer and a direct request returns HTTP 403, so it needs a browser session. Neither mirror states a licence for the data (the README states only that the code is MIT). Options: retry `gdown` later; or download manually in a browser into
`CSC490/atd12k_download/` and extract from there.

**Estimator study, feasibility (20 Oct, 16:40):** all 12 SEA-RAFT checkpoints of the report exist on HuggingFace under `MemorySlices/` (Tartan480x640, Tartan-C368x496, Tartan-C-T432x960, Tartan-C-T-TSKH432x960, Tartan-C-T-TSKH-kitti432x960,
Tartan-C-T-TSKH-spring540x960, each in S and M), and the repository has `sintel-{S,M}.json`, `kitti-{S,M}.json` and `spring-{S,M}.json` evaluation configs. A training-free study of flow accuracy (Sintel) versus warp-blend interpolation quality (Vimeo,
AnimeRun) and label-free proxies across the 12 checkpoints is therefore possible without training.

### 23. Estimator study across the 12 released SEA-RAFT checkpoints: design (written BEFORE any run; 20 Oct 2026, 17:07)
Question: does flow accuracy on a benchmark (Sintel EPE) predict how well a checkpoint's flow interpolates on other domains, and can label-free proxies measured on the *target* domain (no ground-truth flow) choose a checkpoint better than Sintel EPE?
Motivation: section 16 and 20 showed the ranking spring540-M versus TSKH432-M inverts between Sintel (and AnimeRun) and Vimeo; the team's interim report (13 Oct) proposed forward-backward error and predicted uncertainty as ground-truth-free proxies and
validated them only against Sintel EPE. Precedent exists for "more accurate flow is not always better for interpolation" (a Stuttgart study on RAFT versus ProFlow, section 22); a multi-checkpoint, cross-domain version with label-free proxies was not found.
**Method (no training).** The 12 checkpoints `MemorySlices/{Tartan480x640, Tartan-C368x496, Tartan-C-T432x960, Tartan-C-T-TSKH432x960, Tartan-C-T-TSKH-kitti432x960, Tartan-C-T-TSKH-spring540x960}-{S,M}`, with the architecture config `sintel-S.json` / `sintel-M.json`
(the spring and kitti evaluation configs differ from sintel only in dataset name, image size, scale and step count, checked for spring-M in section 16). Primary setting: SEA-RAFT input scale 0 (native size) for all; a second setting at scale 1 on Vimeo only (our headline pipeline's setting).
Per checkpoint: (1) Sintel EPE, 200 evenly spaced pairs per pass at native size (as section 18); (2) **interpolation quality of the training-free warp blend** (splat both frames to the midpoint with that checkpoint's flows, average) on 500 evenly spaced Vimeo validation triplets
(PSNR, SSIM) at scale 0 and scale 1, and on 150 evenly spaced AnimeRun test triplets per modality (colour, contour) at scale 0, which also gives the **ground-truth EPE on AnimeRun**; (3) label-free proxies on each target set: mean predicted uncertainty (the project's map),
forward-backward error, and photometric warp error (all pixels). Then Spearman rank correlations across the 12 checkpoints between each predictor and the interpolation PSNR of the same domain. No generator is involved, so only the flow differs between rows.
**Predictions (recorded in advance):**
- P1: Sintel EPE correlates only weakly or moderately with Vimeo warp-blend PSNR (|rho| below 0.6), because spring540-M and kitti recipes interpolate well on Vimeo despite poorer Sintel accuracy.
- P2: on AnimeRun, ground-truth EPE correlates strongly with warp-blend PSNR (rho below -0.7, i.e. lower EPE gives higher PSNR), because motion is large there and flow errors dominate.
- P3: label-free proxies measured on the target domain predict that domain's interpolation PSNR better than Sintel EPE does; predicted uncertainty is the best of them (|rho| above 0.7 on both Vimeo and AnimeRun).
- P4: S versus M differences are small compared with differences between training recipes.
**Decision rules:** a proxy is called usable for estimator selection if |rho| is at least 0.7 with the interpolation PSNR of the same domain on **both** Vimeo and AnimeRun colour, and its sign agrees across domains; if it is below 0.5 or changes sign, it is reported as unreliable. Because n = 12, rank correlations carry wide
uncertainty (a rho of 0.7 has a 95% interval of roughly 0.2 to 0.9) and this is stated with every value. **Limits:** 12 checkpoints, one run each; Sintel is in the training data of the TSKH family (section 21 confound); the warp blend is one way of using flow (a trained generator may change the ranking, as the
generators of section 16 did slightly); Vimeo validation (4 sequence folders) and 10 AnimeRun scenes are small; scale 0 is not the best scale for every checkpoint (the spring checkpoint prefers scale 1 on Vimeo); AnimeRun frames are rendered animation.

**Results of the estimator study** (20 Oct, 17:09-17:53, exit 0, no errors; `scripts/diagnostics/estimator_study.py` with 200 Sintel pairs per pass, 500 Vimeo validation triplets, 150 AnimeRun triplets per modality; raw output `CSC490/diag_estimator/study.{txt,json}`;
warp-blend PSNR in dB, input scale 0 unless stated; the AnimeRun EPE is the ground-truth flow error in px):

| Checkpoint | Sintel EPE | Vimeo PSNR s0 / s1 | AnimeRun colour PSNR (EPE) | AnimeRun contour PSNR |
|---|---|---|---|---|
| Tartan480x640-S / -M | 3.59 / 3.70 | 32.22 / 32.09, 32.26 / 32.16 | 24.96 (7.44), 25.05 (7.01) | 20.34, 20.57 |
| Tartan-C368x496-S / -M | 3.11 / 3.44 | 32.24 / 32.10, 32.27 / 31.81 | 25.13 (6.69), 25.15 (6.47) | 20.14, 20.57 |
| Tartan-C-T432x960-S / -M | 2.36 / 2.51 | 32.96 / 33.05, 32.96 / 32.84 | 25.30 (5.65), 25.38 (5.33) | 20.83, 20.96 |
| Tartan-C-T-TSKH432x960-S / -M | 0.64 / **0.50** | 32.86 / 32.71, 32.81 / 32.74 | 25.33 (4.88), 25.38 (**4.42**) | 21.14, 21.18 |
| ...-TSKH-kitti432x960-S / -M | 1.24 / 0.76 | 32.91 / 32.81, 32.93 / 32.79 | 25.14 (8.15), 25.32 (5.79) | 21.08, 21.13 |
| ...-TSKH-spring540x960-S / -M | 2.13 / 1.72 | 32.95 / **33.20**, 33.00 / **33.21** | 24.54 (12.41), 24.97 (10.75) | 20.87, 21.18 |

Ranges across the 12 checkpoints: Sintel EPE 0.49-3.70 (7x), Vimeo warp-blend PSNR 32.22-33.00 at scale 0 (spread **0.78 dB**; 1.4 dB at scale 1), AnimeRun colour PSNR 24.54-25.38 (0.84 dB) while its GT EPE spans 4.4-12.4 px, contour PSNR 20.14-21.18. S versus M differs by at most 0.05 dB on Vimeo within any recipe.

Spearman rank correlation across the 12 checkpoints between a predictor and the interpolation PSNR of the same domain (a predictor of "worse flow" is expected to give a *negative* rho; n = 12, so a rho of 0.7 has a 95% interval of roughly 0.2-0.9):

| Predictor | Vimeo s0 | Vimeo s1 | AnimeRun colour | AnimeRun contour |
|---|---|---|---|---|
| Sintel EPE | −0.43 | −0.44 | −0.47 | −0.87 |
| ground-truth EPE on AnimeRun | | | −0.92 | −0.86 |
| predicted uncertainty | −0.31 | −0.42 | **+0.20** | −0.35 |
| forward-backward error | −0.28 | −0.50 | **+0.62** | **+0.22** |
| **photometric warp error** | **−0.68** | **−0.85** | **−0.97** | **−0.94** |

Extra correlations (same data): on AnimeRun, photometric error also tracks the ground-truth EPE (rho +0.89 colour, +0.87 contour) while uncertainty (−0.39, −0.08) and forward-backward error (−0.44, −0.47) point the *wrong way*; on Vimeo, Sintel EPE correlates with photometric error and uncertainty at +0.74 and with forward-backward error at +0.39; Sintel EPE versus the AnimeRun
ground-truth EPE: only +0.35.

**Predictions against outcome:**
- P1 (Sintel EPE weakly or moderately correlated with Vimeo PSNR, |rho| below 0.6): **held** (−0.43, −0.44).
- P2 (ground-truth EPE strongly correlated with PSNR on AnimeRun, rho below −0.7): **held** (−0.92, −0.86).
- P3 (label-free proxies on the target domain predict that domain's PSNR better than Sintel EPE, with uncertainty best and |rho| above 0.7 on both): **did not hold for uncertainty or forward-backward error** (weak on Vimeo, wrong sign on AnimeRun). The **photometric warp error** was the best predictor of all, better than Sintel EPE and on AnimeRun better than the ground-truth EPE itself.
- P4 (S versus M small compared with recipes): **held** (at most 0.05 dB within a recipe on Vimeo, against 0.8 dB between recipes).
**Decision rule** (usable if |rho| is at least 0.7 with same-domain PSNR on both Vimeo and AnimeRun colour with agreeing sign): photometric warp error **meets it at three of four settings** (Vimeo s1 −0.85, AnimeRun colour −0.97, contour −0.94) and **just misses at Vimeo scale 0 (−0.68)**; uncertainty and forward-backward error are **unreliable** (below 0.5 on Vimeo, wrong sign on AnimeRun).

**Reading:** (1) On natural video, flow accuracy barely matters for warp-based interpolation here: a 7x spread in Sintel EPE moves Vimeo PSNR by under 1 dB, and every checkpoint with Chairs-and-Things pre-training or more lands within about 0.2 dB. On animation the flow errors are much larger and rank-correlate strongly with PSNR, but the PSNR spread is still only about 1 dB. (2) The benchmark
ranking (Sintel EPE) is a poor guide to other domains, even for flow accuracy itself (+0.35 against the AnimeRun EPE). (3) The proxies the team's interim report proposed, predicted uncertainty and forward-backward consistency, which were validated against Sintel EPE only, do **not** predict interpolation quality across checkpoints on Vimeo or AnimeRun; the simple **photometric error between the two input frames after warping**
did, and needs no ground truth and not even the middle frame. **Important caveat:** the photometric error is close to what the warp blend's PSNR measures (agreement of the warped frames), so its high correlation with interpolation PSNR is partly by construction; it is still a label-free selector for warp-based interpolation, and its correlation with the true flow error on AnimeRun (+0.88) shows it is
not only a restatement. (4) Practical guideline suggested by this study (not yet validated beyond these domains): to pick a SEA-RAFT checkpoint for warping-based interpolation on a new domain without ground truth, rank candidates by photometric warp error on a few hundred unlabeled frame pairs, not by benchmark EPE or predicted uncertainty.
**Caveats:** only 12 checkpoints and one run each, so every rank correlation is imprecise and differences between neighbouring checkpoints are within noise; the training-free warp blend is one use of flow (a trained generator reshuffled the ranking slightly in section 16); Sintel is in the training data of the TSKH family (section 21); the Vimeo validation split has four sequence folders and AnimeRun has 10 scenes; scale 0 is not each checkpoint's best scale;
no confidence intervals were computed for the correlations. Novelty is **not** established (section 22: precedent exists for accuracy not predicting interpolation quality; no precedent seen for the proxy comparison, from three quick searches only).

### 24. ATD-12K: provenance and zero-shot evaluation design (written BEFORE any result; 20 Oct 2026, 17:34)
**Provenance and checks.** Obtained from the authors' own OneDrive link in the AnimeInterp README (`github.com/lisiyao21/AnimeInterp`, "Data (OneDrive)"), by `curl` with `download=1` and a browser-like user agent (Google Drive refused the request: "Too many users have viewed or downloaded
this file recently"; the Kaggle copy `marafey/atd-12-dataset` was **not** used, it is a third-party upload that could not be inspected). The server advertised `atd_12k.zip`, 18,602,477,985 bytes; the transfer was cut at 18,474,036,660 bytes (curl error 56, connection reset, 17:27) and was resumed with
`curl -C -`; the final size equals the advertised size exactly (17:33). The archive opens as a zip with 56,000 files (45.8 GB uncompressed): `train_10k` (30,000 JPG = 10,000 triplets of `frame1/2/3`), `test_2k_540p` (6,000 PNG = 2,000 triplets at 540p), `test_2k_original` (6,000 JPG, original size),
`test_2k_annotations` (2,000 JSON) and `test_2k_pre_calc_sgm_flows` (34 GB, not needed). This matches the official description (12,000 triplets, about 10,000 train and 2,000 annotated test). Extracted to `CSC490/atd12k_data/` with an isolated Python process (`zipfile` verifies each member's CRC): only `test_2k_540p` and
`test_2k_annotations` (8,000 files, 2.2 GB); the whole-archive CRC test was not run and `train_10k` is not extracted yet. **Licence:** none stated for the data in the README (code MIT); used for evaluation and research only, not redistributed.
Each annotation JSON has `triplet`, `level` (difficulty), `motion_RoI` (x, y, width, height, in the 1920x1080 frame; the 540p frames are half size), `image_size`, `general_motion_type` (for example "Deformation") and `behavior` (for example "Speaking").
**Question:** how do the Vimeo-trained models and vanilla SEA-RAFT baselines do, zero-shot, on the standard animation interpolation benchmark, and is Model C better than the vanilla SEA-RAFT warp blend there? This is the comparison that connects to published animation methods (not run here; their numbers are not in this log and must be taken from their papers under the same protocol).
**Design (no training):** all 2,000 test triplets, 540p PNG, target `frame2`; methods exactly as in section 20 (frame average; warp blend with vanilla TSKH432-M flow at scale 0 and with spring540-M flow at scale 1; image-only A; `B_flow20_aug` with spring flow; control; Model C), metrics PSNR, SSIM, LPIPS (AlexNet) on the full frame, plus PSNR on the annotated motion region of interest;
breakdowns by difficulty `level` and by `general_motion_type`; paired bootstrap CIs over triplets (triplets come from many different clips, so clustering is weaker than in AnimeRun, but several triplets can share a clip, stated as a limit).
**Predictions (recorded in advance):**
- P1: absolute scores are far below Vimeo (about 34 dB): all methods fall in roughly 24-31 dB PSNR on the full frame.
- P2: the ordering follows AnimeRun colour: Model C and the control (TSKH432-M flow) at or above `B_flow20_aug` (spring flow, scale 1); Model C within 0.3 dB of the control; Model C ahead of the vanilla TSKH432-M warp blend by 0.2-0.8 dB; A below all flow-guided learned models.
- P3: the advantage of flow-guided models over A grows with the difficulty level (hard above easy).
- P4: PSNR on the motion region of interest is lower than on the full frame for every method.
**Decision rule:** "Model C is better than the vanilla SEA-RAFT baseline on ATD-12K" is stated only if Model C is ahead in PSNR **and** LPIPS over all 2,000 triplets with 95% CIs excluding 0 against the vanilla TSKH432-M warp blend; the breakdown by level is reported descriptively. Which flow estimator is better is judged by interpolation here (no ground-truth flow is used from ATD-12K).
**Limits:** zero-shot, one seed per model; every SEA-RAFT checkpoint was trained on Sintel (section 21 confound); 540p frames, models run at native 960x540; the difficulty levels and RoI are the dataset authors' annotations; license unstated; evaluation only, no animation-trained model yet.

**Results of the ATD-12K zero-shot evaluation** (20 Oct, 17:35-19:10, exit 0, no errors; `scripts/diagnostics/atd12k_check.py`, all 2,000 test triplets at 540p, target `frame2`; raw output `CSC490/diag_atd12k/{atd12k.txt,atd12k_per_triplet.csv}`).
Levels in the test set: 798 triplets of level 0, 634 of level 1, 568 of level 2; motion types: Translation 1,056, Rotation 556, Deformation 275, Scaling 113.

| Method | PSNR | SSIM | LPIPS | PSNR on motion RoI | PSNR level 0 / 1 / 2 |
|---|---|---|---|---|---|
| Frame average | 24.82 | 0.871 | 0.124 | 21.86 | 26.47 / 24.52 / 22.84 |
| Warp blend, TSKH432-M flow (no learning) | 28.37 | 0.9225 | 0.0898 | 25.33 | 30.61 / 27.98 / 25.64 |
| Warp blend, spring540-M flow (no learning) | 27.96 | 0.9216 | 0.0962 | 24.91 | 30.59 / 27.45 / 24.83 |
| A (image only) | 27.57 | 0.9168 | 0.1173 | 24.51 | 30.49 / 26.82 / 24.30 |
| B_flow20_aug (spring flow, scale 1) | 28.24 | 0.9241 | 0.0933 | 25.19 | 31.17 / 27.75 / 24.69 |
| Control (TSKH432-M frozen) | 28.68 | 0.9211 | 0.0905 | 25.65 | 31.38 / 28.29 / 25.31 |
| **Model C** (TSKH432-M tuned) | **28.87** | **0.9258** | **0.0817** | **25.79** | **31.43 / 28.47 / 25.70** |

Paired differences, first minus second (95% bootstrap CI over triplets; win = first better; by level 0 / 1 / 2):
- Model C − warp blend TSKH432-M: PSNR **+0.500** [+0.451, +0.546], win 79%, LPIPS −0.0081 [−0.0092, −0.0070]; by level +0.82 / +0.49 / +0.06.
- Model C − warp blend spring540-M: PSNR +0.906 [+0.850, +0.960], LPIPS −0.0146; by level +0.84 / +1.02 / +0.86.
- Model C − A: PSNR +1.295 [+1.212, +1.386], win 86%, LPIPS −0.0356; by level +0.95 / +1.64 / +1.40.
- Model C − control: PSNR +0.189 [+0.144, +0.234], win 59%, LPIPS −0.0089 [−0.0104, −0.0075]; by level +0.06 / +0.18 / +0.38.
- B_flow20_aug − Model C: PSNR −0.620 [−0.673, −0.567], LPIPS +0.0116; B_flow20_aug − A: PSNR +0.675 [+0.613, +0.742], LPIPS −0.0240.

**Predictions against outcome:** P1 (24-31 dB): **held** (24.8-28.9). P2 (Model C and the control at or above `B_flow20_aug`; Model C within 0.3 dB of the control; Model C ahead of the vanilla TSKH432-M warp blend by 0.2-0.8 dB; A below all flow-guided learned models): **held on every part**
(28.87 and 28.68 against 28.24; +0.19; +0.50; A 27.57 below 28.24-28.87). P3 (flow advantage over A grows with the difficulty level): **only partly**: Model C − A rises from +0.95 (level 0) to +1.64 (level 1) but falls to +1.40 (level 2), and `B_flow20_aug` − A is not monotonic (+0.68 / +0.92 / +0.39).
P4 (RoI PSNR below full-frame PSNR for every method): **held** (by about 2.5-3.0 dB).
**Decision rule** ("Model C is better than the vanilla SEA-RAFT baseline on ATD-12K": ahead in PSNR **and** LPIPS over all 2,000 triplets with 95% CIs excluding 0): **met**, against the vanilla TSKH432-M warp blend (PSNR +0.50, LPIPS −0.008) and against the vanilla spring540-M warp blend (+0.91 dB, LPIPS −0.015).

**Reading and caveats:**
- On ATD-12K the claim from the team's goal holds, modestly: **+0.5 dB and a lower LPIPS over vanilla SEA-RAFT (TSKH432-M) warping, +1.3 dB over the image-only model**. This is better than on AnimeRun (section 20), where the PSNR gain was only +0.40 on colour and none on contour; ATD-12K has real anime frames and many more triplets.
- The advantage over the plain warp blend is **largest on easy triplets (+0.82 dB at level 0) and almost vanishes on the hardest (+0.06 at level 2)**: where flow is hardest, the Vimeo-trained generator adds nothing on top of the warp. Frame average and A degrade fastest with difficulty, as expected.
- Model C is ahead of its frozen control here (+0.19 dB, growing with difficulty), whereas on AnimeRun colour the control was ahead by 0.12 dB (section 20) and on Vimeo they were identical (section 16). So the effect of fine-tuning on Vimeo is small and **dataset-dependent (±0.2 dB)**, from a single fine-tuning run each; the CIs cover test triplets only, not fine-tuning randomness, so no firm conclusion about fine-tuning.
- **No comparison with published methods was made.** Their numbers are not in this log; the protocol (resolution, full frame versus region of interest, per-triplet versus pooled PSNR, which test split) must be checked in their papers before any comparison, and our models are zero-shot from Vimeo with a SEA-RAFT trained on Sintel (section 21 confound).
- Other limits: one seed per model; 540p frames; license of the data unstated; no animation-trained model yet; `B_flow20_aug` was run with scale-1 spring flow at 1920x1080 internally.

### 25. Animation-stage training on ATD-12K (SEA-RAFT frozen): design (written BEFORE any training; 20 Oct 2026, 19:45)
Question: how much does training on animation data help, and does a flow-guided generator keep its advantage over an image-only generator that gets exactly the same animation training? (Section 24's zero-shot comparison is unfair to the image-only model, which never saw animation.)
**Data:** `train_10k` of ATD-12K (10,000 triplets from 9,916 distinct clips; 1920x1080 JPG frames, Disney 5,119, Japan 4,543, Hayao 338), extracted to `CSC490/atd12k_data/`. Frames are scaled (area) so that their height is 540 px, then random 256x256 crops with the usual flips and temporal reversal. **Correction made before any training (same day):** the first version of this design said "downscaled 2x to 960x540", assuming all training frames are 1080p. A check of all 10,000 triplets showed 6,154 are 1920x1080 and the rest have other sizes and aspect ratios (for example 1216x720, 1280x720, 1920x1040, 1792x1080, 1912x1440, 1920x816); the test set is uniformly 960x540. The rule is therefore "scale to height 540, keep the aspect ratio" (identical to a 2x downscale for 1080p frames). The first smoke test failed because a validation batch mixed frame sizes (PyTorch reported it as "Trying to resize storage that is not resizable"); validation therefore uses batch size 1 with padding to a multiple of 8.
Validation: 500 training triplets (every 20th triplet of the sorted list; clips are nearly unique per triplet, so there is no clip leakage inside the training set), full 960x540 frames. **The 2,000 test triplets are not used for training or selection.** Training frames are JPG and test frames PNG (a small compression mismatch, stated as a limit).
**Models, both initialised from Vimeo-trained generators, 20,000 steps, batch 16, Adam lr 1e-4 constant, L1, seed 0, validation every 2,000 steps, best checkpoint by validation PSNR (step 0 included as a candidate):**
- `A_atd`: image-only generator, from `runs/A/best.pth` (6 input channels), animation images only.
- `B_atd_frozen`: flow-guided generator, from `runs/C_control_tskh432/best.pth` (the generator already adapted to TSKH432-M flows, flow input divided by 20), with the **frozen** TSKH432-M SEA-RAFT at scale 0 computing both flows live from the endpoint frames. SEA-RAFT is not trained (it was no better than frozen in sections 16 and 20; the unfreezing ablation of section 16 is a possible follow-up).
No flow-corruption augmentation is used in this stage (an ablation candidate). Script `scripts/train_animation.py`, new dataset class `models/frame_interp/atd12k.py`; run as two parallel lanes on the one GPU.
**Evaluation (after training, once):** the 2,000 ATD-12K test triplets, as in section 24, with the same baselines (the vanilla TSKH432-M warp blend, the Vimeo-trained control and Model C) and the two new models; paired bootstrap CIs; breakdown by difficulty level.
**Predictions (recorded in advance):**
- P1: both models improve clearly on ATD-12K test over their Vimeo-trained starts: `A_atd` by at least +1.0 dB over `A` (27.57), `B_atd_frozen` by at least +1.0 dB over the control (28.68).
- P2: the gap between flow-guided and image-only models **shrinks** after animation training (zero-shot gap +1.1 dB between the control and A): `B_atd_frozen` stays ahead of `A_atd` by 0.3-1.0 dB.
- P3: `B_atd_frozen` beats the vanilla TSKH432-M warp blend by more than the zero-shot margin of +0.5 dB (predicted +1.5 to +3 dB).
- P4: the gains are larger at the higher difficulty levels than at level 0.
**Decision rules:** "animation training helps" is stated if the paired 95% CI of `A_atd` minus `A` and of `B_atd_frozen` minus the control excludes 0 in the positive direction on the test set; "flow guidance still helps after animation training" if `B_atd_frozen` minus `A_atd` has a CI above 0 in PSNR and LPIPS. Otherwise the result is reported as mixed.
**Limits:** one seed per model; one training set and one test set (the authors' split; the same studios appear on both sides); frozen SEA-RAFT trained on Sintel (section 21 confound); lr and steps untuned; 540p only; the test PNG versus training JPG mismatch; no comparison with published methods.

**Results of the animation-stage training** (20 Oct). Training: `A_atd` 19:50-20:51 (61 min, 6.6 steps/s) and `B_atd_frozen` 19:50-21:38 (3.5-5.3 steps/s), 20,000 steps each, no errors; logs `CSC490/anim_train/`; checkpoints `runs/A_atd`, `runs/B_atd_frozen`
(gitignored). Validation PSNR on the 500 held-out training triplets, step 0 (the Vimeo-trained start) to the best checkpoint: `A_atd` 29.231 to 29.675 (step 16,000); `B_atd_frozen` 30.244 to 30.648 (step 16,000); both curves are flat after about 2,000 steps (checkpoint-to-checkpoint wobble about 0.1-0.4 dB).
**Test evaluation, once** (21:38-21:52; `atd12k_check.py --skip_spring --extra_gen A_atd=... B_atd_frozen=...`; 2,000 triplets; raw output `CSC490/diag_atd12k_anim/`; the five rows that overlap with section 24 reproduce it to the third decimal):

| Method | PSNR | SSIM | LPIPS | RoI PSNR | PSNR level 0 / 1 / 2 |
|---|---|---|---|---|---|
| Frame average | 24.82 | 0.871 | 0.124 | 21.86 | 26.47 / 24.52 / 22.84 |
| Warp blend, TSKH432-M flow (no learning) | 28.37 | 0.9225 | 0.0898 | 25.33 | 30.61 / 27.98 / 25.64 |
| A (Vimeo-trained, zero-shot) | 27.57 | 0.9168 | 0.1173 | 24.51 | 30.49 / 26.82 / 24.30 |
| Control (Vimeo, TSKH432-M frozen) | 28.68 | 0.9211 | 0.0905 | 25.65 | 31.38 / 28.29 / 25.31 |
| Model C (Vimeo, TSKH432-M tuned) | 28.87 | 0.9258 | 0.0817 | 25.79 | 31.43 / 28.47 / 25.70 |
| **A_atd** (image-only, animation-trained) | 28.03 | 0.9263 | 0.1178 | 24.97 | 30.67 / 27.41 / 25.00 |
| **B_atd_frozen** (flow-guided, animation-trained, frozen SEA-RAFT) | **29.15** | **0.9335** | 0.0859 | **26.08** | 31.42 / 28.72 / **26.45** |

Paired differences (first minus second; PSNR dB, 95% bootstrap CI over triplets; LPIPS; by level 0 / 1 / 2):
- A_atd − A: **+0.456** [+0.426, +0.487], win 78%, LPIPS +0.0005 (unchanged); +0.18 / +0.59 / +0.70.
- B_atd_frozen − control: **+0.474** [+0.422, +0.529], win 75%, LPIPS −0.0047 [−0.0062, −0.0032]; +0.04 / +0.43 / +1.13.
- B_atd_frozen − A_atd: **+1.125** [+1.052, +1.203], win 84%, LPIPS −0.0319 [−0.0345, −0.0296]; +0.75 / +1.31 / +1.45.
- B_atd_frozen − warp blend TSKH432-M (vanilla SEA-RAFT): **+0.786** [+0.750, +0.823], win 90%, LPIPS −0.0039 [−0.0049, −0.0029]; **+0.81 / +0.74 / +0.81** (steady across levels; Model C's advantage over the same baseline was +0.82 / +0.49 / +0.06).
- B_atd_frozen − Model C: +0.286 [+0.251, +0.321] in PSNR but LPIPS +0.0042 (Model C is better perceptually); A_atd − warp blend TSKH432-M: −0.339 [−0.423, −0.260], LPIPS +0.028; A_atd − control −0.651.

**Predictions against outcome:** P1 (both models improve by at least +1.0 dB over their Vimeo-trained starts): **did not hold** (+0.46 and +0.47). P2 (the flow-versus-image-only gap shrinks to 0.3-1.0 dB after animation training): **did not hold**: the gap is +1.125 dB, the same as before (control − A = +1.11 dB), neither smaller nor in the predicted range. P3 (B_atd_frozen beats the vanilla TSKH432-M
warp blend by +1.5 to +3 dB): **did not hold** (+0.79). P4 (gains larger at higher difficulty): **held** (B_atd_frozen − control +0.04 / +0.43 / +1.13; A_atd − A +0.18 / +0.59 / +0.70).
**Decision rules:** "animation training helps" (CIs of A_atd − A and B_atd_frozen − control above 0): **met**, modestly (about +0.5 dB each). "Flow guidance still helps after matched animation training" (B_atd_frozen − A_atd above 0 in PSNR and LPIPS): **met strongly** (+1.125 dB, LPIPS −0.032). "Better than vanilla SEA-RAFT": **met** (+0.79 dB, LPIPS −0.004), now at every difficulty level.

**Reading:**
- The best animation system tested is `B_atd_frozen` (29.15 dB on ATD-12K): the Vimeo-trained flow-guided generator, adapted for 20,000 steps to animation, with a frozen off-the-shelf SEA-RAFT. It beats the vanilla SEA-RAFT warp blend by +0.79 dB and the matched image-only model by +1.13 dB; unlike the Vimeo-trained Model C, its advantage over the warp blend does not disappear on the hardest triplets (+0.81 dB at level 2).
- Animation training helps only about half a dB with this setup, mostly on hard triplets, and does **not** improve the image-only model's LPIPS (0.1173 to 0.1178) although its PSNR and SSIM rise: image-only training mainly reduces pixel error, not perceptual error.
- The flow-guided advantage is robust to matched training: it is about +1.1 dB before and after, so the gap between flow-guided and image-only models is **not** just a domain-gap artefact.
- The gains flatten after about 2,000 steps (validation curves), so this setup may be saturated; a higher learning rate, longer training, more capacity, or training from scratch were **not** tried and could give more.
- **No comparison with published methods was made** (protocol not yet checked); one seed per model; frozen SEA-RAFT trained on Sintel (section 21); frames in training are JPG and in the test PNG; the checkpoint was selected on 500 held-out training triplets (test used once); not tested: unfreezing SEA-RAFT in the animation stage (section 16 plan: frozen / all / encoders / heads).

### 26. Overnight queue: seeds and SEA-RAFT unfreezing for the animation stage (design written BEFORE any run; 20 Oct 2026, 23:14)
Goal: (a) put error bars on the animation-stage headline (section 25: flow guidance gives +1.13 dB over matched image-only training) and (b) run the one experiment that could change it: does training SEA-RAFT in the animation stage help? Everything is queued to run **sequentially in one lane** (a tuned SEA-RAFT run needs
about 25 GB of GPU memory, so it cannot share the 32 GB GPU with other runs) and unattended; results are evaluated at the end in one pass.
**Queue (in this order):**
1. Seeds 1 and 2 of `A_atd` and `B_atd_frozen`: exactly the commands of section 25 with only `--seed` changed (names `A_atd_s1`, `B_atd_frozen_s1`, `A_atd_s2`, `B_atd_frozen_s2`); 20,000 steps each (about 1 h for A, 1.5 h for B).
2. Three unfreezing arms with the same starting generator (`runs/C_control_tskh432/best.pth`, the start of `B_atd_frozen`), same ATD-12K data, 20,000 steps, batch 16, seed 0, generator lr 1e-4, SEA-RAFT TSKH432-M scale 0, the Model C recipe of section 16 (SEA-RAFT AdamW lr 1e-5, weight decay 1e-5, clip 1.0, deviation penalty `lam` 0.01 against a frozen copy of the original),
   differing only in which SEA-RAFT parameters train (BatchNorm statistics stay frozen in all): `B_atd_all` (all 19.66M), `B_atd_enc` (context and feature encoders and the context input convolution, about 17.1M), `B_atd_heads` (update block, flow head and upsampling weights, about 2.6M). `B_atd_frozen` (seed 0) is the matched control. `train_flow_finetune.py` gets `--dataset atd12k` and `--train_parts`.
3. One consolidated test pass on the 2,000 ATD-12K test triplets of all new models plus the existing baselines, now also with an edge-based **Chamfer distance** (Canny edges of prediction and target, symmetric mean distance in px, 540p; a stand-in for the line-art metric recommended in the team's literature report; lower is better), and the ground-truth flow error (EPE) of each tuned SEA-RAFT on AnimeRun colour and contour.
**Predictions (recorded in advance):**
- S1 (seeds): the seed standard deviation of test PSNR is 0.03-0.10 dB for both `A_atd` and `B_atd_frozen`; `B_atd_frozen` minus `A_atd` stays between +0.9 and +1.3 dB in every seed.
- U1: `B_atd_all` beats `B_atd_frozen` by 0.1-0.5 dB test PSNR (the domain gap of SEA-RAFT on animation is large: 5.5 px EPE on AnimeRun colour).
- U2: of the partial arms, `B_atd_enc` gives more of the gain than `B_atd_heads` (the shift to line art is mostly appearance, which the encoders handle); `B_atd_heads` is within 0.15 dB of the frozen control.
- U3: the tuned SEA-RAFTs do not diverge at lr 1e-5 with the penalty (as on Vimeo), and drift further from the original flow than on Vimeo (mean 0.3-1.5 px instead of 0.1-0.14 px).
- U4: the tuned flows have lower AnimeRun ground-truth EPE than the original (5.5 px colour) by at least 0.2 px for `B_atd_all`.
**Decision rules:** an arm "helps" if its paired 95% CI against `B_atd_frozen` is above 0 in PSNR **and** LPIPS, "harms" if below 0 in both, otherwise mixed; seed claims follow the rule of section 17 (same sign in all seeds and the mean exceeds the larger seed standard deviation, three seeds). The arms are one seed each, stated with every number.
**Limits:** one seed for the arms; frozen-versus-tuned differences below about 0.1 dB are within the seed noise of the previous stage (to be quantified by the seeds); SEA-RAFT checkpoints saw Sintel (section 21); ATD-12K train frames are JPG and test frames PNG; the Chamfer distance on Canny edges of colour frames is only an approximation of a line-art metric; no comparison with published methods; the test set is evaluated once per model (the models of section 25 are evaluated again in the consolidated pass with identical settings; their old numbers must reproduce).

### 27. What are we improving, and where could novelty come from? (discussion; 20 Oct 2026, 23:25; nothing below has been run except the one check marked as such)
**Question raised by the team:** training SEA-RAFT (or a generator) on animation data will certainly improve animation interpolation; that is expected, not novel. What could be genuinely new?
**What we are improving, precisely:** the quality (PSNR, LPIPS, edge fidelity) of the midpoint frame for animation, using a warping pipeline whose weak point, according to our own measurements, is the off-the-shelf flow (ground-truth EPE 4.4-12.4 px on AnimeRun against 0.5 px on Sintel; sections 20, 23) and whose generator is very fragile to flow errors (section 14). Fine-tuning a flow network or a generator on animation is standard practice
in animation interpolation (the AnimeInterp and AnimeRun papers do it), so by itself it is **not** a contribution; the contribution has to be a finding or a component that a reader would not predict.
**Findings of ours that are non-obvious and already evidenced:** (1) the flow input has to be rescaled and the generator trained on corrupted flows, otherwise flow guidance does not beat an image-only model (+1.04 dB with three seeds; sections 10-17); (2) benchmark flow accuracy and the proxies proposed by the team (uncertainty, forward-backward error) do not predict interpolation quality across estimators, photometric warp error does (section 23);
(3) after matched animation training the flow-guided advantage stays +1.1 dB (section 25); (4) tuning SEA-RAFT through the interpolation loss gave nothing on Vimeo and its uncertainty output degrades (sections 16, 18). Precedent for (2) in part exists (section 22).
**A candidate method tested and rejected tonight (cheap check on existing per-triplet results, no new run):** choosing the better flow *estimator* per triplet (TSKH432-M versus spring540-M). Oracle headroom over the better single estimator: ATD-12K +0.20 dB for the warp blend (+0.09 dB for the trained generators), AnimeRun colour +0.06, contour +0.16; so per-triplet estimator selection is not worth building (spatial selection not measured).
**Candidate directions that could carry novelty (not run; to be decided; each would be pre-registered first):**
- *Error-matched flow augmentation:* measure the real error statistics of SEA-RAFT on animation with AnimeRun's ground-truth flow (magnitude, spatial extent, concentration in flat regions) and train generators on corruptions sampled from those measured statistics (or on transplanted real error fields), instead of the generic noise and patch corruptions of section 15; compare with no corruption and generic corruption on ATD-12K, AnimeRun and under controlled corruption sweeps. Evidence for plausibility: generic corruption alone gave a large robustness gain and +0.17 dB clean (section 15).
- *Hybrid flow adaptation:* adapt SEA-RAFT with ground-truth flow where it exists (AnimeRun, rendered) and with the interpolation loss where it does not (ATD-12K real anime frames), anchored by the deviation penalty; the partial-unfreezing arms of section 26 are half of this experiment.
- *A flow-robustness protocol for flow-guided interpolation:* a defined set of corruption sweeps and metrics (sections 14-15) proposed as a diagnostic, with the finding that a rescaled input and corruption-aware training change fragility by a large factor.
- *Practical estimator-selection guideline* from section 23 (rank estimators by photometric warp error on unlabeled frame pairs), presented as a finding with its caveats, not as a method.
**Honest position:** nothing here is guaranteed to be novel (the literature check was three searches); "extraordinary" cannot be promised, a well-evidenced combination of the findings above with one new component tested against pre-registered predictions is what the data can support. Per-triplet estimator selection and the proposal's relative-benefit selector have low measured headroom and are not the way.

### 28. Frame-rate multiplier (suggested by the team) and a measurement of repeating the midpoint model (20 Oct 2026, late evening)
**Feature.** `inference/interpolate.py --multiplier {2,4,8,16}`: powers of two only, implemented by applying the midpoint model recursively (`between`: the midpoint of a pair, then of each half), so a clip of N frames becomes (N−1)·multiplier + 1 frames and the video frame rate is multiplied. Default 2 reproduces the old behaviour. Other multipliers (3, 5, 2.5, for example 12 to 60 fps = 5x, or 24 to 60 = 2.5x) need a model that predicts
arbitrary times and are rejected with an explanatory message. Tested on a 5-frame AnimeRun clip with a `B_atd_frozen` checkpoint: 9, 17 and 33 frames at 2x, 4x and 8x (as expected), about 5 frames per second at 960x540; an invalid multiplier (3) is rejected. Not tested: video files end to end with a fresh clip at 4x, CPU or MPS.
**Measurement (`scripts/diagnostics/multiplier_check.py`, 80 clips of 5 consecutive AnimeRun test frames, evenly spaced; inputs = frames k and k+4, targets = the real frames k+1..k+3 at times 1/4, 1/2, 3/4; PSNR dB; no training; smoke check of the feature, not a pre-registered experiment):**

| Method | colour 1/4, 1/2, 3/4 (mean) | contour 1/4, 1/2, 3/4 (mean) |
|---|---|---|
| `A_atd` (image-only, recursive) | 21.80, 21.00, 21.90 (21.57) | 18.92, 18.61, 18.93 (18.82) |
| `B_atd_frozen` (recursive) | 22.44, 21.84, 22.41 (22.23) | 18.91, 18.84, 18.82 (18.86) |
| Control (recursive) | 22.62, 21.75, 22.52 (22.30) | 19.46, 19.03, 19.42 (19.30) |
| **time-aware warp blend, vanilla TSKH432-M flow, no learning** | 22.56, 21.66, 22.55 (**22.26**) | 19.34, 18.90, 19.39 (**19.21**) |
| linear blend of the two inputs | 19.40, 18.56, 19.42 (19.13) | 16.43, 16.20, 16.47 (16.37) |
| nearest input | 18.57, 18.56, 18.55 (18.56) | 15.58, 16.20, 15.61 (15.80) |

Reading: (i) the learned models beat the naive baselines by about 3 dB, so the feature is useful; (ii) **repeating the midpoint model gives no gain over the training-free time-aware warp blend at a four-frame gap** (22.23-22.30 versus 22.26 dB on colour; 18.86-19.30 versus 19.21 on contour): the generator, trained on one-frame gaps, adds almost nothing when the gap is larger and the input
to the second level is a generated frame; (iii) the frames at 1/4 and 3/4 score higher than the midpoint for every method, including the baselines, because they are closer to an input frame, so the per-time PSNR cannot by itself show error accumulation; the like-for-like comparison is against a method given the same two inputs, as here.
**Implication (hypothesis, not tested):** a generator trained for arbitrary times and larger gaps (conditioned on t, trained on real intermediate frames such as AnimeRun's consecutive frames, or on a multi-frame dataset such as Vimeo septuplets, not downloaded) could improve on the warp baseline at four-frame gaps; this is also the arbitrary-time prediction that the proposal needs for 24-to-60 fps conversion. Caveats: 80 clips from 10 test scenes (clustered), rendered 3D-to-2D animation, models trained on colour frames evaluated on contour frames, a four-frame gap is a hard setting.

### 29. Focus on animation: benchmark against published methods, then close the gap (design written BEFORE any external model is run; 20 Oct 2026, 23:39)
**Decision (team):** concentrate on animation and try to outdo other methods. We do not know where we stand: the proposal's external reference (AMT) has not been run, and no published animation method has been run under our protocol.
**Step 1 (this entry): measure the others under our protocol.** Same data and metrics as section 24-25: the 2,000 ATD-12K test triplets at 540p, input `frame1` and `frame3`, target `frame2`, PSNR / SSIM / LPIPS(AlexNet) / PSNR on the annotated motion region / edge Chamfer distance, per-triplet files so that paired confidence intervals against our models can be computed.
Methods: **AMT-S, AMT-L, AMT-G** (Vimeo-90K weights from `huggingface.co/lalala125/AMT`; code `github.com/MCG-NKU/AMT`, CC BY-NC 4.0, non-commercial use only; zero-shot on animation); then, if they can be run on this machine, **AnimeInterp** (the animation-specific method of the ATD-12K paper; its public weights are linked from its README) and **RIFE**.
Code obtained from the public repositories is third-party and treated as untrusted: cloned into its own folder `CSC490/external/`, outside our repository and not committed, run only for evaluation.
**Predictions (recorded in advance):**
- E1: AMT zero-shot on ATD-12K scores 28.0-30.5 dB; AMT-G is at least as good as AMT-L, which is at least as good as AMT-S.
- E2: the best AMT model beats our animation-trained flow-guided model `B_atd_frozen` (29.15 dB) in PSNR by 0.3-1.5 dB (a much larger architecture trained on far more optimisation), but is not better than it in every difficulty level.
- E3: our animation-trained models beat the Vimeo-trained models of Section 24 (28.87 dB) so the animation-trained small model is competitive with or above the *zero-shot* general models, which is a fair, narrow claim ("a small model trained on animation beats a stronger Vimeo-trained model zero-shot on animation"), not the same as beating an animation-trained method.
- E4: if AnimeInterp runs, it beats AMT zero-shot and our `B_atd_frozen`.
**Decision rules:** "we outdo method X on ATD-12K" is stated only if our model is ahead in PSNR **and** LPIPS with paired 95% CIs excluding 0 over all 2,000 triplets; each comparison names its training data (zero-shot Vimeo-trained versus animation-trained) because the comparisons are not equal in what the models have seen. A model that has not been run is not claimed to be beaten.
**Step 2 (after Step 1, depends on the gap):** the levers with evidence behind them for animation, to be pre-registered one at a time: a stronger generator and longer training (the animation-stage validation curves flatten after 2,000 steps, so capacity or the learning rate may be the limit); the flow (the SEA-RAFT unfreezing arms of section 26 and, later, ground-truth flow from AnimeRun); perceptual and edge-fidelity losses (the Chamfer distance of the team's report); test-time augmentation by flips and time reversal; error-matched flow augmentation (section 27).
**Limits:** external models were trained on other data (Vimeo-90K, or ATD-12K for AnimeInterp), so differences mix architecture and data; one seed for our models except where section 26 adds seeds; licence of ATD-12K data unstated; AnimeInterp may not run on this machine (custom CUDA operators) and then stays unevaluated.

### Current status and open items (20 Oct 2026)
**Done:** data and flow cache (section 3-4); Models A, B, B_flow20, B_flow20_aug and seeds (9-12, 15, 17); selector go/no-go (14); Model C, control and probe (16); Sintel flow and uncertainty check (18);
AnimeRun downloaded and the zero-shot evaluation run (19-20).
**Open:** (1) animation: decide the training recipe for the animation stage (frozen SEA-RAFT is the default after section 20; unfreezing ablation in section 16), and a larger or second animation test set (ATD-12K) because 10 scenes are few; (2) ATD-12K download and its terms; (3) FloLPIPS / DISTS and Chamfer-style metrics, tOF, a small
user study (21); (4) animation-stage training with the unfreezing ablation (16); (5) the budget-matched TSKH432-M baseline, if the claim "which estimator is better for interpolation" matters (16); (6) the AMT
reference model required by the proposal (not run); (7) an oracle for a selector under corrupted flows, and the selector decision (14-15); (8) the full `--unc` pass (not run, and the fine-tuned network's
uncertainty is degraded, 18); (9) raw-flow Model B has a single seed; (10) the validation split is not exactly sequence-aligned (5); (11) the literature check on the selector's novelty (proposal references 10-12).

### Open questions
- Can Model C beat vanilla SEA-RAFT on animation frames, and by what measure? (20)
- Does the augmentation's +0.17 dB survive other seeds of the generator and on animation? (17)
- Is a selector worth building at all once flow-corruption augmentation is used? (14-15)

## 2026-10-20 — Section 30: fine-tune a pretrained AMT on animation (pre-registered, written before any result)

**Decision (user, 20 Oct):** we do not train new networks from scratch; we take existing pretrained models and improve them. This supersedes the
"stronger generator and longer training" lever in section 29 Step 2 (that lever is dropped). The proposal's A / B / C comparison is unchanged
(it already starts from pretrained SEA-RAFT); this section adds an extension track on a state-of-the-art backbone.

**Design.** `scripts/finetune_amt.py` starts from the released AMT-S / AMT-L weights (Vimeo-trained) and fine-tunes on the same ATD-12K training split and
validation subset as our other animation runs. Loss: AMT's Charbonnier + Ternary (flow loss omitted: no ground-truth flow). AdamW, lr 2e-5 cosine to 2e-6,
batch 8, 256 crops, grad-clip 1.0; AMT-S 15,000 steps, AMT-L 8,000 steps (budget-limited). Checkpoint = best validation PSNR, step 0 (zero-shot) is a candidate.
Evaluation: full ATD-12K test (2,000 triplets) by `external_baselines.py --ft`, paired with our per-triplet results. Smoke test (200 steps, 20 val triplets,
GPU shared with the running queue): runs, 2.7 GB, validation 31.955 -> 32.096 (tiny sample; not evidence of anything).
Queue: `overnight/driver2.sh` waits for the first queue to finish (GPU memory: tuned SEA-RAFT arms need ~25 GB).

**Pre-registered predictions.**
- F1: fine-tuned AMT-S beats zero-shot AMT-S on the ATD-12K test by +0.3 to +1.0 dB (our own Vimeo->ATD stage gave about +0.5 dB).
- F2: fine-tuned AMT-L gains less than AMT-S or a similar amount (fewer steps), in the same range.
- F3: fine-tuned AMT-S/L reach or exceed our best animation model (B_atd_frozen, 29.15 dB) -- uncertain; I put it at roughly even odds, higher for L.
- F4: the gain is largest on the hardest level (L2) because large motion is where the Vimeo prior is weakest.
Decision rule: a gain counts if the paired bootstrap CI excludes 0 and LPIPS does not worsen. Caveats: single seed; checkpoint selection on a validation
subset of the training folders (optimistic by about 0.26 dB for the earlier split); AMT is CC BY-NC (research use only); not run: flow-guided AMT
(next lever, only if F1 holds).

### Section 29 result: AMT zero-shot on the ATD-12K test set (2,000 triplets; raw output `diag_external/amt.txt`)
| model | PSNR | SSIM | LPIPS | RoI PSNR | Chamfer | L0 / L1 / L2 |
|---|---|---|---|---|---|---|
| AMT-S | 28.880 | 0.9361 | 0.0725 | 25.82 | 10.17 | 31.69 / 28.54 / 25.32 |
| AMT-L | 28.949 | 0.9373 | 0.0720 | 25.88 | 10.64 | 31.77 / 28.64 / 25.34 |
| AMT-G | 29.066 | 0.9380 | 0.0716 | 26.00 | 11.00 | 31.83 / 28.80 / 25.48 |
Ours (same test set): A_atd 28.03, Control 28.68, Model C 28.87, B_atd_frozen 29.15.
Paired differences (AMT minus ours, 95% bootstrap CI): vs B_atd_frozen PSNR S -0.271 [-0.336, -0.206], L -0.201 [-0.272, -0.132], G -0.084 [-0.154, -0.020]; LPIPS better for all three AMT models by 0.013-0.014 (CIs exclude 0). vs A_atd PSNR +0.85 to +1.04. vs Model C: S +0.015 (CI includes 0), G +0.20.

**Against the pre-registered predictions.** E1 confirmed (all in 28.0-30.5; G >= L >= S). **E2 refuted:** the best AMT model does NOT beat `B_atd_frozen` in PSNR; it is 0.08-0.27 dB below it (CIs exclude 0), though AMT is clearly better in LPIPS and Chamfer is lower for AMT-S (10.2 vs. ours not compared here; unverified). E3 confirmed (animation-trained B_atd_frozen is above every zero-shot AMT model in PSNR). E4 not tested (AnimeInterp not run).
**Reading.** A small flow-guided model trained on animation matches or exceeds zero-shot AMT in PSNR but is perceptually worse (LPIPS). That is a trade-off, not a win; the claim must be reported with both metrics. Caveats: single seed for B_atd_frozen at this point (seeds are in the overnight queue); AMT trained on Vimeo only; PSNR vs LPIPS disagreement is not yet explained. Consequence for section 30: F3 (fine-tuned AMT reaches B_atd_frozen) is now plausible, since the zero-shot gap in PSNR is only 0.08-0.27 dB.

## 2026-10-21 — Section 31: literature check (web search, abstracts/snippets only; full papers NOT read, so details below are unverified)

Done because the earlier plan called a distance-transform / Chamfer-style loss for animation interpolation "novel" without a search. **That claim is withdrawn.**
- Siyao et al., *Deep Animation Video Interpolation in the Wild* (AnimeInterp, CVPR 2021, arXiv 2104.02495): introduces ATD-12K; trained with L1; reports PSNR/SSIM.
- Chen & Zwicker, *Improving the Perceptual Quality of 2D Animation Interpolation* (EISAI, ECCV 2022, arXiv 2111.12792): already (a) uses a distance-transform module and an auxiliary line-proximity loss on top of an LPIPS-dominated objective, (b) argues PSNR/SSIM are poor indicators of perceived quality and uses LPIPS and Chamfer distance for evaluation, and (c) fine-tunes existing models (ABME, RIFE, DAIN, AnimeInterp) with LPIPS on the ATD training set for fair comparison.
- Line-art inbetweening work (e.g. arXiv 2408.09131, thin-plate-spline inbetweening) uses a differentiable convolutional distance-transform loss and an effective-line-pixel-count loss; it notes Chamfer distance is not differentiable and can be gamed (deleting lines lowers it).
- Not found (searches only, absence of evidence): a paper that trains with a literal differentiable Chamfer loss for frame interpolation; a head-to-head of fine-tuned AMT/RIFE/EMA-VFI on ATD-12K.
- A public ATD-12K RoI leaderboard (sota2.com, snippet) lists AnimeInterp at about 26.27 dB RoI PSNR. Our fine-tuned AMT has RoI PSNR 26.28 (section 29/30 results). NOT comparable until the protocol (resolution, RoI definition, crop) is checked.

**Consequences.** (1) A distance-transform line loss is prior art (EISAI); we may NOT call it novel. Our fine-tuning-with-LPIPS direction is also prior art for older backbones. (2) What remains as honestly defensible, each to be framed as replication/extension: reproducing the EISAI finding (line-proximity + LPIPS fixes the Chamfer/LPIPS regression of pixel-loss fine-tuning) on a modern backbone (AMT); a controlled loss comparison (Charbonnier, Sobel edge L1, LPIPS, distance-transform, combinations) reported as a PSNR/LPIPS/Chamfer trade-off with count-matched edge metrics so Chamfer cannot be gamed; our matched flow-guidance ablation on animation; the flow-error-does-not-track-frame-quality result. (3) Time-conditioned animation interpolation stays a candidate, still unsearched.

## 2026-10-21 — Section 32: broader literature scan for levers that could improve results (web search; abstracts/snippets only, numbers are authors' self-reports, unverified)

Findings (each is a CANDIDATE, nothing below has been run by us):
1. **Stronger backbones exist to fine-tune** (natural-video benchmarks): VFIMamba (NeurIPS 2024), EMA-VFI, SGM-VFI, GIMM-VFI (NeurIPS 2024). VFIMamba reports 34.30 dB average vs 34.14 (EMA-VFI) and 33.96 (SGM-VFI) in its own table. None has a known ATD-12K fine-tune in what I found.
2. **GIMM-VFI** uses a pretrained flow model (RAFT or FlowFormer) as a motion prior and predicts flow at arbitrary timesteps; its authors say it can plug into flow-based VFI such as AMT. Directly relevant to our SEA-RAFT guidance and to arbitrary-time interpolation. Reported gain over EMA-VFI: +0.18 dB (XTest-2K), +0.67 dB (4K).
3. **Generative / diffusion interpolators** lead on perceptual quality: ToonCrafter (cartoon), Time-adaptive residual diffusion (2025; alphaxiv summary claims ATD-12K test PSNR 29.82, LPIPS 0.0322 vs best competitor 29.66 / 0.0349 -- NOT verified against the PDF, protocol unknown), TLB-VFI. Slower, multi-step sampling. Our fine-tuned AMT: 29.36 dB / 0.083 LPIPS under our protocol.
4. **Gaps I did not find in the search:** SAM / semantic-region guidance for animation interpolation (AnimeInterp uses colour-piece matching, no SAM); LoRA or synthetic-data adaptation of VFI to animation; per-scene test-time adaptation for animation (meta-learned TTA exists for natural video, Choi et al.).
5. **Metrics:** PSNR correlates poorly with perceived quality; FloLPIPS (flow-weighted LPIPS), DISTS, and a 2025 motion-divergence metric exist; a subjective study found no metric above ~0.6 rank correlation with human judgments on interpolated content. A human preference study is therefore the only reliable evidence for perceptual claims.

Candidate levers, ranked by expected gain and cost (to be pre-registered one at a time):
(a) fine-tune a stronger backbone (AMT-G, EMA-VFI, VFIMamba) on ATD-12K: expected larger raw gain than our U-Net work; (b) test-time augmentation (flips, time reversal): cheap; (c) perceptual / line-proximity loss on top of (a) (prior art: EISAI); (d) SEA-RAFT flow prior in the GIMM style: tests our flow-guidance finding on a strong backbone; (e) SAM-region consistency loss or input for flat-colour regions: possible novelty, uncertain gain; (f) more animation data (AnimeRun) and colour/scale augmentation; (g) per-scene test-time adaptation on AnimeRun sequences; (h) evaluation with LPIPS/DISTS/FloLPIPS/Chamfer plus a small human preference study.
Open checks before any claim: verify the diffusion paper's numbers and protocol; check licences and weight availability of each backbone; check that RoI/resolution protocols match before comparing to published ATD-12K numbers.

## 2026-10-21 — Section 33: project plan (written before any of these experiments; deadline not known to me, so phases are ordered by priority, not dated)

**Thesis.** Adapting pretrained interpolators to animation: what motion guidance, line-fidelity losses and stronger backbones each contribute, evaluated honestly (PSNR + LPIPS + Chamfer + human preference). Nothing is trained from scratch (user decision, 20 Oct). Novelty is claimed only where the literature check (sections 31-32) found a gap.

**Phase 0 - protocol and feasibility (cheap, gates everything).** Reproduce AMT's published Vimeo-90K PSNR with our metric code (pipeline validation, "duplicate a paper"). Check ATD-12K evaluation protocol of published numbers (resolution, RoI). Check weights, licences and ability to run: EMA-VFI, VFIMamba, GIMM-VFI, RIFE, AnimeInterp. Zero-shot benchmark all runnable models on the ATD-12K test set with per-triplet CSVs. Backbones are chosen on VALIDATION fine-tune pilots, not on the test set.
**Phase 1 - strongest fine-tuned baseline.** Fine-tune the best 2 backbones (Charbonnier + ternary, as for AMT); small learning-rate check; test-time augmentation (flips, time reversal) as one separate change; 3 seeds for the headline model. Predictions to be written per run before running.
**Phase 2 - loss study (EISAI-style replication on a modern backbone).** One change at a time on the Phase-1 winner: Charbonnier only; + Sobel edge L1; + LPIPS; + distance-transform line-proximity; best combination; weight sweep as a PSNR/LPIPS/Chamfer trade-off curve; count-matched edge F-score so Chamfer cannot be gamed. Prior art: EISAI (must be cited).
**Phase 3 - motion prior (links back to the proposal's A/B/C).** (a) distil SEA-RAFT flow as pseudo-label for the backbone's own flow loss; (b) GIMM-VFI-style flow prior if the code runs; (c) compare with our U-Net A/B result (+1.1 dB) to test whether motion guidance still helps on a strong backbone. Kill rule: if no gain beyond seed noise, report as a negative result.
**Phase 4 - exploratory novelty.** SAM-region consistency (flat colour regions must stay flat) as loss or input. Masks precomputed on a bounded subset first; kill rule: abandon if the pilot on that subset shows no validation gain.
**Phase 5 - arbitrary time / frame-rate multiplier.** Build t = 1/3, 2/3 training triplets from AnimeRun sequences; fine-tune the time-conditioned backbone; compare with recursive midpoint interpolation; demo through `interpolate.py --multiplier`. Literature on time-conditioned animation VFI still to be searched.
**Phase 6 - evaluation and evidence.** Metrics: PSNR, SSIM, LPIPS, FloLPIPS or DISTS, Chamfer + edge F-score, RoI PSNR; breakdown by difficulty level and motion type; cross-dataset check on AnimeRun; failure-case gallery. Human preference study: blind randomised 2AFC, about 30 clips, at least 10 raters, informal (no personal data), reported with confidence intervals.
**Phase 7 - deliverables.** Report mapped to the course rubric (previous work, novelty, data, training, testing, fallback); strengths/weaknesses table of compared methods; figures; short demo video; reproducible configs and seeds; licence notes (AMT is CC BY-NC); manual checkpoint sharing with teammates.

**Evidence rules (unchanged).** Predictions and decision rules written before each run; test split only for final claims; three seeds for headline results; paired bootstrap CIs; report negative results; state what is unverified.
**Risks.** A backbone may not run on Windows or may be licence-restricted (fallback: AMT-G); loss gains may be within seed noise; SAM masks may be costly; human study needs recruits; published numbers may use a different protocol.
**Rough cost.** AMT-S fine-tune about 22 min, AMT-L about 15 min (13 steps/s alone). Larger backbones unknown until Phase 0.

## 2026-10-21 — Section 34: novelty assessment of the planned work (web search, snippets only; full papers not read; absence of a hit is NOT proof of absence)

| Planned component | Prior art found | Verdict |
|---|---|---|
| Line-proximity / distance-transform loss for animation VFI | EISAI (ECCV 2022, DT module + LPIPS-weighted loss); thin-plate-spline line inbetweening (differentiable DT loss, line-pixel-count loss); gradient / Laplacian losses are classic anti-blur losses | NOT novel. Only a replication on a modern backbone with a controlled loss comparison. |
| Fine-tune existing VFI models on ATD-12K | EISAI fine-tuned ABME, RIFE, DAIN, AnimeInterp with LPIPS on ATD train | NOT novel for older backbones; applying it to AMT/EMA-VFI/VFIMamba not found. |
| Distil an external flow model into the interpolator's flow loss | IFRNet and AMT do exactly this with LiteFlowNet pseudo-labels (AMT flow-loss weight 0.002; `external/AMT/flow_generation`) | NOT novel as a method. Possible small contribution: effect of TEACHER choice (LiteFlowNet vs SEA-RAFT vs animation-tuned SEA-RAFT) on animation fine-tuning, linked to our finding that flow EPE does not track frame quality. |
| SAM region priors in VFI | Han et al., arXiv 2312.15868 (SAM2 region-distinguishable priors injected into VFI encoder, natural video, restoration-oriented); "Aligning Anything" builds on it | SAM-guided VFI is NOT novel. Unfound: animation-specific use, or a flat-region consistency LOSS rather than an encoder module. Weak/partial. |
| Time-conditioned interpolation | GIMM-VFI and AMT already take arbitrary t; no animation-specific paper found | Method not novel; animation twist open: non-uniform timing ("on twos", held frames) in a frame-rate multiplier. Needs one more targeted search. |
| Matched flow-guided vs image-only ablation on animation | Sources give only indirect evidence (ToonCrafter claims flow-based methods fail on cartoons); no clean flow-free vs flow-guided ablation found | Plausible gap; our A vs B result (+1.1 dB, 3 seeds, paired CIs) would fill it, with the caveat that it is a small U-Net. |
| Flow error vs interpolation quality | AnimeRun benchmarks flow methods and notes all struggle with large motion and flat regions; no paper found relating flow EPE to interpolation quality | Plausible gap; our estimator study (Sintel/AnimeRun EPE poor guide, photometric proxy better) is a candidate, still needs a careful read of AnimeRun/LinkTo-Anime papers. |
| Human preference study on ATD-12K | EISAI ran an exploratory study (323 triplets, 2 systems) | Not novel; replication on stronger models is useful evidence. |

**Verdict.** No single new method is defensible. The honest package is a controlled empirical study (flow guidance, loss, backbone, teacher choice) with a few small gap-fills; the course rubric accepts "improve upon a paper, even a small improvement". Report must cite EISAI, Han et al., IFRNet/AMT, GIMM-VFI, AnimeInterp, FloLPIPS. Candidate gap-fills to pursue: (1) flow-vs-no-flow plus flow-error-vs-quality decoupling on animation; (2) pseudo-flow teacher choice for animation fine-tuning; (3) hold-aware frame-rate multiplier. Before final claims: read EISAI and Han et al. in full, search "teacher" and "on twos" more specifically, check LinkTo-Anime.
**Environment note.** WSL (Ubuntu, GPU visible: RTX 5090, 32 GB, 849 GB free) is available for backbones that do not run on Windows; WSL default Python is 3.14, so a separate environment (e.g. 3.11/3.12) is needed for PyTorch.

## 2026-10-21 — Section 35: timing probe (pre-registered exploratory measurement, written before the run)

**Idea under test (candidate novelty).** In hand-drawn animation the ground-truth middle drawing need not sit at the temporal midpoint (easing, holds, "on twos"). If so, an interpolator that estimates the effective time of the target frame would beat one that assumes t = 0.5. This probe only measures whether the effect exists; it trains nothing. `scripts/diagnostics/timing_probe.py`: warp the endpoints to time t on a grid 0.30-0.70 with vanilla SEA-RAFT TSKH432-M flow, blend, and record the best t per triplet and the oracle gain over t = 0.5; 400 evenly spaced triplets each from the ATD-12K test set and Vimeo-90K test (Vimeo is the control: its middle frame is the true temporal midpoint, and the per-triplet best t also absorbs flow errors).
**Predictions.** P1: on ATD-12K the best t is spread more widely than on Vimeo (std at least 0.02 larger) and at least 30% of ATD triplets have |best t - 0.5| >= 0.10. P2: the oracle-t gain on ATD exceeds the Vimeo gain by at least 0.15 dB. **Kill rule:** if the excess over Vimeo is below 0.15 dB, or best t clusters at 0.5 on ATD like on Vimeo, drop the timing idea. Caveats: oracle selection per triplet is optimistic (it uses the ground truth); a deployable estimator would gain less; TSKH432-M flow only; coarse 0.05 grid; evenly spaced subsets of the test set (an exploratory look, not a final test claim).

### Section 35 result: timing probe (`diag_timing/log.txt`; 400 evenly spaced triplets each)
ATD-12K: best t mean 0.509, std 0.053; 12.0% of triplets have |best t - 0.5| >= 0.10; 56.5% best at exactly 0.5; oracle-t gain over t = 0.5: mean 0.275 dB (median 0, 90th percentile 0.84). Vimeo control: best t mean 0.495, std 0.037; 5.0% deviate >= 0.10; oracle gain mean 0.213 dB. Excess oracle gain animation minus Vimeo +0.062 dB; excess best-t std +0.016; by level 0.22 / 0.26 / 0.39 dB (level 2 largest).
**Against the pre-registration:** P1 refuted (12% < 30%; std excess 0.016 < 0.02). P2 refuted (+0.062 < 0.15 dB). **Kill rule triggered: the timing idea is dropped.** The ground-truth middle frame is, on average, at the temporal midpoint; the small excess spread on ATD-12K is within what flow errors on harder content produce. Unverified: a finer time grid or a learned estimator might still find structure, but the oracle upper bound is too small to justify it.

## 2026-10-21 — Section 36: weight-space interpolation between zero-shot and fine-tuned AMT (pre-registered, before any run)

**Motivation (our data, section 30).** Fine-tuning AMT-S on ATD-12K raised PSNR (28.88 to 29.33) but worsened LPIPS (0.0725 to 0.0838) and Chamfer (10.2 to 15.9). Literature: WiSE-FT (interpolating zero-shot and fine-tuned weights) and ESRGAN network interpolation (a continuous perception/fidelity knob by blending the weights of two same-architecture networks) exist for classification and super-resolution; my two searches found no application to frame interpolation or animation (absence of evidence only).
**Design.** `scripts/diagnostics/wise_amt.py`: theta(a) = (1-a) theta_zero-shot + a theta_finetuned for AMT-S (checkpoint `runs/AMT-S_atd/best.pth`), a in {0, 0.25, 0.5, 0.75, 1, 1.25}. Selection on the 500 held-out VALIDATION triplets (PSNR, LPIPS, Chamfer); the test set is touched once, for the chosen a and the endpoints. No training.
**Predictions.** W1: at least one intermediate a (0.25-0.75) keeps validation PSNR within 0.10 dB of a = 1 while recovering at least one third of the LPIPS and Chamfer regression, i.e. lies above the straight line between the endpoints in the PSNR-vs-Chamfer plane. W2: extrapolation a = 1.25 does not help. **Kill rule:** if all three metrics change monotonically and no intermediate point is above the chord, report a negative result and stop. Caveats: single seed, one backbone size, Chamfer on Canny edges is gameable (a count-matched edge F-score is still to be added), and the zero-shot and fine-tuned weights must be linearly connected (this is what WiSE-FT assumes, not guaranteed).

### Section 36 result: weight interpolation, AMT-S zero-shot -> ATD-12K fine-tuned (`diag_wise/val.txt`, `diag_wise/test.txt`)
| alpha | val PSNR | val LPIPS | val Chamfer | test PSNR | test LPIPS | test Chamfer |
|---|---|---|---|---|---|---|
| 0 (zero-shot) | 30.544 | 0.0576 | 8.75 | 28.880 | 0.0725 | 10.17 |
| 0.25 | 30.735 | 0.0580 | 9.10 | 29.064 | 0.0727 | 11.35 |
| 0.50 | 30.882 | 0.0600 | 10.91 | 29.204 | 0.0747 | 12.51 |
| 0.75 | 30.973 | 0.0637 | 12.39 | 29.300 | 0.0784 | 13.75 |
| 1 (fine-tuned) | 30.984 | 0.0690 | 13.77 | 29.330 | 0.0838 | 15.91 |
| 1.25 (extrapolated, val only) | 30.917 | 0.0753 | 15.28 | - | - | - |
**Against the pre-registration.** W2 confirmed (a = 1.25 is worse than a = 1 in PSNR and worse in LPIPS and Chamfer). Kill rule NOT triggered: all three metrics are monotonic, but intermediate points lie well above the chord between the endpoints in the PSNR-vs-Chamfer plane (about +0.15 dB at a = 0.5 on both splits). W1 as literally stated: on VALIDATION it narrowly fails at every a (a = 0.5: PSNR 0.102 dB below a = 1, limit 0.10; a = 0.75: Chamfer regression recovered 27%, limit one third); on the TEST set a = 0.75 satisfies it (PSNR 0.03 dB below a = 1; recovers 48% of the LPIPS and 38% of the Chamfer regression). Note the deviation: the whole curve was evaluated on test (a descriptive curve, all points reported), not one validation-chosen a, so the test numbers support a curve shape, not a tuned operating point. On test a = 0.5 keeps 72% of the PSNR gain (+0.324 of +0.450 dB) while paying 19% of the LPIPS regression and 41% of the Chamfer regression. Descriptive only (no paired CI computed): AMT-S at a = 0.5 has test PSNR 29.20 and LPIPS 0.0747 vs B_atd_frozen 29.15 / 0.0859. Caveats: single seed, AMT-S only, Chamfer is gameable, no human check. Prior art: WiSE-FT, model soups, ESRGAN network interpolation (techniques known); application to frame interpolation / animation not found in two searches.

## 2026-10-21 — Section 37: flow-gated per-sample weight interpolation (pre-registered, before any run)

**Novelty check (2 searches, snippets only).** Per-sample dynamic weight interpolation exists for classification (DaWin, arXiv 2410.03782: coefficient chosen per sample from the models' own outputs); test-time adapters for VFI (arXiv 2306.13933), output-level multi-scale fusion gated by flow motion maps (CVPRW 2026) and uncertainty-guided VFI (Plack et al.) exist. I found NO paper that interpolates the weights of a pretrained and a fine-tuned VFI model, per sample or globally, or that gates such weights with optical-flow magnitude or uncertainty. Absence of evidence from searches only; the claim stays "not found", not "first".
**Hypothesis.** The best interpolation coefficient a differs per triplet: fine-tuning on animation helps large-motion, hard triplets more (section 30: +0.58 dB at difficulty level 2 vs +0.34 at level 0), while easy triplets pay the perceptual cost of fine-tuning with little gain. A coefficient that grows with a SEA-RAFT statistic of the endpoint frames (mean flow magnitude, or mean SEA-RAFT uncertainty) should beat any single global coefficient.
**Design (`scripts/diagnostics/dynamic_alpha.py`, no training).** Per-triplet PSNR / LPIPS / Chamfer for a in {0, .25, .5, .75, 1} (AMT-S zero-shot vs `AMT-S_atd`), plus the two statistics from vanilla TSKH432-M flow. Policies: split triplets into terciles by the statistic (thresholds from the validation split), assign one a per tercile with a_low <= a_mid <= a_high (35 policies per statistic). ALL 35 policies are evaluated on test and ALL are reported (none is picked on test). Success metric: Chamfer saved relative to the constant-a curve at equal mean PSNR (linear interpolation over a), compared with the same a-mix assigned at random (control: a random mix lies on a chord of the constant curve, so it shows what mixing alone buys).
**Predictions.** D1: Spearman correlation between each statistic and the per-triplet PSNR gain of a = 1 over a = 0 is positive (>= +0.15) on both splits. D2: the best tercile policy on test saves at least 0.5 Chamfer units at equal PSNR vs the constant curve and beats its random control. D3: mean gain over all policies is positive and larger than the mean random-control gain. D4: the per-triplet oracle a (by PSNR) is far above the constant curve (upper bound only, not deployable). **Kill rule:** if D1 fails (|rho| < 0.15) or the best policy does not beat its random control, report a negative result and keep only the global-a curve. Caveats: single seed, AMT-S only, statistics from one flow model, Chamfer gameable (no count-matched edge F-score yet), coarse terciles, offline evaluation (per-sample weight switching at inference not implemented), no human check.

### Section 37 result: flow-gated per-sample weight interpolation (`diag_dynalpha/analysis.txt`) — NEGATIVE
Per-triplet oracle a (by PSNR): val 31.089 (mean chosen a 0.79), test 29.417 (mean a 0.82), vs the best constant a = 1 at 29.330: the upper bound is only +0.09 dB. Spearman between the statistic and the PSNR gain of a = 1 over a = 0 (val / test): flow magnitude +0.056 / +0.040; SEA-RAFT uncertainty +0.130 / +0.086. Tercile policies (35 per statistic, all evaluated on test): the best policy by magnitude is a constant one (gain 0 by construction); by uncertainty the best non-constant policy [0.75, 0.75, 1.0] saves +0.007 Chamfer units at equal PSNR (random control -0.168). Mean gain over all policies is negative (magnitude -0.941, uncertainty -0.806), also for the random controls (-0.492, -0.481): off-curve mixtures lie on chords below the concave constant-a curve.
**Against the pre-registration.** D1 refuted (all |rho| < 0.15 except val uncertainty +0.130, which is also < 0.15; test +0.086). D2 refuted (best policy saves 0.007, needed 0.5). D3 refuted (mean gain negative). D4: the oracle is only +0.09 dB above the best constant a, so there is little per-triplet headroom at all. **Kill rule triggered: per-sample gating dropped; the global a curve (section 36) stays as the finding.** Interpretation (not tested further): the preferred coefficient does not vary enough across triplets, or not in a way the two flow statistics see, to beat a global setting. Run note: AMT and SEA-RAFT both define a top-level package named `utils`, so the probe runs in two processes (`--stage stats`, then `--stage metrics`).

## 2026-10-21 — Section 38: scan of recent methodology for a genuinely new method (web search, snippets only; every "not found" is absence of evidence)

Found: one-step pixel diffusion for VFI (SPEED, arXiv 2607.15585: generates from noise, not a refiner of a regression output); one-step video distillation (CVPR 2026 adaptive video distillation; mentions anime fine-tuning, not interpolation); preference optimization (DPO / GRPO / DanceGRPO, VideoDPO, OnlineVPO) and an anime video-generation human-feedback paper (arXiv 2504.10044), none applied to frame interpolation; Wan 2.1 first-last-frame video model (14B, heavy); DINO / DINOv2 / DINOv3 features for anime correspondence in colourisation (DACoN: DINOv2 plus segment pooling for flat regions), not found used for interpolation motion; per-video test-time training for interpolation only in medical 4D images and meta-learned TTA for natural video, none for animation; AnimeRun reports that all flow methods struggle with large motion and flat regions.
Candidate methods, ranked by novelty x feasibility (none run):
(A) **Regress-then-refine**: a one-step generative refiner (LoRA-tuned pretrained image diffusion, e.g. a few-step SD model) conditioned on the fine-tuned AMT prediction and both endpoint frames, trained on ATD-12K to restore line sharpness; targets the PSNR-vs-LPIPS/Chamfer trade-off of section 36. Highest potential, highest cost and risk (hallucination, PSNR loss, licence/weights, WSL).
(B) **Per-scene test-time training**: adapt the pretrained interpolator on the target clip's own frames (predict frame t+1 from t and t+2 inside the clip, excluding the evaluated target) for a few hundred steps before interpolating; tested on AnimeRun scenes (consecutive frames); ties to the multiplier tool. Cheap.
(C) **Foundation-feature flow prior for flat regions**: dense matching from DINOv2 patch features (open weights; DINOv3 is gated) fused with SEA-RAFT, measured per region type on AnimeRun ground truth, then fed to our flow-guided U-Net. Cheap probe first.
(D) Preference or reward fine-tuning: a regression network is deterministic, so DPO / GRPO do not apply directly; differentiable-reward fine-tuning reduces to perceptual losses (prior art). Deprioritised.
Plan: pre-register and run (C) and (B) as short probes, check feasibility of (A) (weights, licence, memory, WSL), then commit to (A) if the budget allows.

## 2026-10-21 — Section 39: deep check of candidates A, B, C (web search, snippets only; abstracts not full papers)

**(B) Per-scene test-time training.** Direct prior art: Choi et al., "Scene-Adaptive VFI via Meta-Learning" / "Test-Time Adaptation for VFI via Meta-Learning" (CVPR 2020 / TPAMI 2021; model-agnostic, fine-tunes the interpolator on each test video, meta-learned so one gradient step suffices). arXiv 2306.13933 reports that naive test-time adaptation can make a model WORSE than the pretrained one and that cycle-consistency adaptation helps. TTA-EVF (CVPR 2024, events), video SR self-supervised adaptation (arXiv 2103.10081) also exist. Not found: anything for animation. Verdict: method NOT novel; only the animation application is unclaimed; overfitting risk documented.
**(C) Foundation-feature flow.** DINOv2-based dense flow is an active 2025-2026 line: arXiv 2605.08000 (DINOv2 + depth features in a GMFlow-style matcher), arXiv 2610.26690 (Foundation Model Driven Optical Flow, DINOv2 + Depth Anything V2), UFM (arXiv 2506.09278), DA-Flow (2603.23499); animation-specific flow: AniUnFlow-T (unsupervised, 2026). AnimeRun reports fine-tuning RAFT on AnimeRun lowers flat-region EPE (3.75 to 3.05) and GMFlow (3.21 to 2.43); fine-tuning on another animation set (CreativeFlow+) made RAFT worse (+23% EPE). Verdict: a DINO flow method is NOT novel; whether better flow gives better animation INTERPOLATION is not addressed in what I found (AnimeRun/LinkTo-Anime benchmark flow only).
**(A) Regress-then-refine.** Close prior art: time-adaptive residual diffusion VFI (arXiv 2504.05402) contains a diffusion refinement stage after a synthesizer and its ablation shows removing it lowers PSNR less than LPIPS (perceptual gain); SPEED (2607.15585) one-step pixel diffusion from noise (abstract: SNU-FILM and 4K benchmarks, no ATD-12K, no code stated). One-step LoRA restoration on SD exists for SR (OSEDiff, DLoRAL for video SR) with no line-art case. Verdict: partially novel (reference-conditioned one-step refinement of a regression interpolator on animation not found) but combination-level, heavy, high risk.
**Protocol warning.** The residual-diffusion paper reports ATD-12K test PSNR 29.82 and LPIPS 0.0322 (alphaxiv summary, unverified); our fine-tuned AMT has 29.36 dB and AlexNet LPIPS 0.083. A twofold-plus LPIPS difference suggests a different LPIPS backbone or crop; our numbers are NOT comparable to published ones until a released method (AnimeInterp, EISAI) is run through our evaluation code. This is a Phase 0 task.
**Conclusion.** Every candidate has close prior art; a clearly new method is unlikely and no result so far supports claiming one. The best-supported open question in what I found: does better optical flow give better animation interpolation? (flow benchmarks exist; the link to interpolation quality was not found; our estimator study already points to "not necessarily".)

## 2026-10-21 — Section 40: candidate flagship — human-preference-aligned loss/reward for animation interpolation (literature check only; nothing run; snippets, not full papers)

**Prior art found.** Human-rated VFI quality data and metrics exist for NATURAL video: BVI-VFI (540 sequences, >10,800 ratings; none of 8 metrics incl. PSNR/SSIM/LPIPS correlated acceptably, best LPIPS SROCC < 0.6), VFIPS (ECCV 2022: learned metric on 25,887 triplets; authors note such metrics target natural-video artifacts), FloLPIPS (flow-weighted LPIPS), motion-based metrics (2025). Animation: EISAI ran an exploratory user study (323 triplets, 2 systems); an anime video-GENERATION human-feedback paper (arXiv 2504.10044); an animated-human quality dataset (AHQA, 2025). Reward-feedback fine-tuning exists for generation and restoration (ReFL, DRaFT, DiffusionReward for blind face restoration, which reports reward hacking unless the reward model is updated). Weight averaging as a reward-hacking guard is known from language-model alignment (recalled from memory, not searched here).
**Not found (absence of evidence, three searches):** a human-preference dataset or learned metric for ANIMATION frame interpolation; reward- or preference-based fine-tuning of a frame-interpolation network; human-learned weights for the loss of an animation interpolator (EISAI hand-tuned its LPIPS weight at 30).
**Candidate project.** (1) Collect blind pairwise human preferences on animation interpolation (ATD-12K triplets; outputs of our many systems incl. the weight-interpolation slider a in {0,.25,.5,.75,1}; reference frame shown). (2) Test which metric (PSNR, SSIM, LPIPS, DISTS, Chamfer, count-matched edge F-score, FloLPIPS) agrees with humans; fit a Bradley-Terry combination of DIFFERENTIABLE components as the human-aligned loss. (3) Fine-tune pretrained AMT with that loss vs Charbonnier vs an EISAI-style hand-tuned loss; validate on held-out raters and pairs; use the weight-interpolation slider as the reward-hacking guard. Maps to the course slide "modify the cost function: introduce learnable parameters into a cost function".
**Honest novelty.** Components exist; the animation-interpolation preference data, the human-learned loss and the guard are not found in my searches, so the claim would be "first in what I found", not "first". Risks: number of raters, rater agreement, overfitting a small preference set, reward hacking, copyright of frames (keep local/private), whether any gain survives a held-out human round.

## 2026-10-21 — Section 41: direction change under discussion — improve ToonCrafter itself (user request; rented GPUs possible). Feasibility facts only; nothing run.

**Facts found (README / issue titles / snippets; unverified beyond that).** ToonCrafter: Apache-2.0; 512x320, up to 16 frames; about 24 GB (community builds about 10-12 GB); about 24 s per clip on an A100 with 50 DDIM steps; README describes inference only; GitHub issue #55 (VAE training code) is open without an answer in what I saw. DynamiCrafter (its base) has official fine-tuning code including interpolation (`configs/training_512_v1.0/run_interp.sh`); an open issue reports CUDA out-of-memory on a 32 GB GPU; a community LoRA fork exists. ToonCrafter's own ablation (paper) says tuning the whole denoiser damages the motion prior, so tune the context projector and spatial layers, or use adapters. Competing work: ToonComposer (arXiv 2508.10881, ICLR 2026, sparse-sketch post-keyframing on a newer video foundation model), LayerAnimate (ICCV 2025, layer-level control). Data: Sakuga-42M (1.2-1.4 M cartoon clips, licence not confirmed, source videos are copyrighted); AnimeRun sequences (Blender open movies); ATD-12K has triplets only.
**Direction considered (user-suggested):** line/colour-consistency fine-tuning of ToonCrafter. Plan with go/no-go gates: (1) Week 1, rented A100/H100 80 GB: reproduce ToonCrafter inference; score zero-shot on ATD-12K triplets (middle output frame vs ground truth) with PSNR, LPIPS, Chamfer and a count-matched edge F-score against our AMT results; check the DynamiCrafter interpolation trainer runs with the ToonCrafter checkpoint on a small clip set (kill if not). (2) Pilot: plain fine-tune on the same clips (control, separates adaptation from the loss) vs fine-tune with a line-aware loss on decoded x0 predictions (ReFL-style, few frames per step); weight interpolation between original and fine-tuned weights as the prior-preservation knob. (3) Evaluate on held-out clips by motion level; small human check (5-8 raters, system-level ranking only, no learned metric). Risks: no clip dataset for supervision (AnimeRun/Sakuga subsets), 5090 vs old pinned environment (rented A100/H100 avoids it), memory when backpropagating through the VAE, novelty uncertain (ReFL-style rewards exist for image generation, a line-aware reward for cartoon video interpolation was not found in my searches), and the AMT track (sections 29-37) stays as the fallback and as the comparison.
**Human study:** with few raters, drop the learned-loss idea of section 40; keep a small blinded system-level preference test as validation only.

### Section 41 addendum — Sakuga-42M (KytraScript/SakugaDataset README, read 21 Oct)
Licence CC BY-NC-SA 4.0, "designed only for academic research purposes"; copyright of the videos stays with their creators (removal on request). Access: direct links removed; academics apply through a form and receive parquet files by email; a script then downloads the videos (README: at least 15 hours). Subsets: Training Small 111,790 clips / 3.8 M keyframes / about 45 GB; Aesthetic 139,989 clips / about 56 GB; Full 1,117,898 clips / about 441 GB; Validation and Testing 59,717 clips each (about 25 GB each). Clip resolution and frame rate not stated in the README; keyframes are deduplicated by the provided `detect_keyframes.py`. Implications: enough clip data for a ToonCrafter-style fine-tune pilot (ToonCrafter used about 271 K clips) and held-out clip test sets; duplicated or held frames ("on twos") must be handled before building triplets for interpolation training; share-alike terms on derived artifacts are unclear (not a legal reading); keep data private and local. The application needs the user's academic details and has not been submitted.

## 2026-10-21 — Section 42: external proposal ("Where to Draw Next?" — predict which extra sketch best repairs a generative cartoon inbetweening), checked; nothing run

Source: text pasted by the user from another assistant; its citations were NOT assumed correct. Verified by fetching the arXiv abstracts: ProactGen (arXiv 2610.22608, submitted 15 Oct 2026; RL-trained clarification questions for text-to-video, reward from alignment with a reference; no sketches/animation/cartoons mentioned) and PreCoG (arXiv 2610.13174, submitted 9 Oct 2026; preview-based correction of text-to-video failures reusing cached trajectories; no sketches/animation/cartoons mentioned). Not verified by me: TDtoon, LayerAnimate (earlier search: ICCV 2025), ToonComposer (arXiv 2508.10881; Wan 2.1 based, sparse sketches, demo uses at most four sketches; confirmed earlier), "Animating on Twos", Active Colorization, C3, the uncertainty-guided interpolation paper (found earlier as Plack et al.).
**Additional prior art found by me (not in the proposal):** arXiv 2012.12554 (video annotation: the choice of the second keyframe changes interpolated-annotation quality by up to 70% best vs worst; it selects the next keyframe expected to maximise the quality of the interpolated annotations); optimal and interactive keyframe selection for motion capture (shortest-path / dynamic programming, Ramer-Douglas-Peucker-like). The objective "which key should the human supply next" therefore has non-generative precedents; what remains is a learned predictor of the effect of a candidate key on the unkeyed frames, for animation. Provisional novelty: moderate, domain-level.
**Feasibility concerns for the generative version:** a sketch-conditioned generator is required (the official ToonCrafter README read earlier describes inference only; a community repo re-implements its sketch guidance, which suggests the sketch encoder may not be in the public release, UNVERIFIED; ToonComposer is a 14B-class video model); data generation needs thousands of generations at about 24 s each (ToonCrafter, A100); artist effort needs a proxy (stroke count) or real drawings.
**Cheap premise test with our fast interpolators (to pre-register, not run):** on sequences from AnimeRun (and Sakuga clips when access arrives), with first and last frames fixed and a budget of k extra key frames, compare the reconstruction quality of the remaining frames for key placement at the midpoint, at random, by largest motion, and by exhaustive oracle search; the premise holds only if the oracle placement beats the midpoint placement by a clear margin and the best placement varies from clip to clip. Requires a time-conditioned interpolator (arbitrary t); its quality is unverified in our setup. Kill rule and thresholds to be written in the pre-registration before running.

## 2026-10-21 — Section 43: loss study on pretrained AMT-S (EISAI-style replication; pre-registered before any run)

**Why.** Fine-tuning AMT-S on ATD-12K with Charbonnier + ternary raised PSNR but worsened LPIPS and edge fidelity (section 30). Prior art (EISAI, ECCV 2022; line-inbetweening work) says line-proximity and perceptual terms address this on older backbones; we test it on AMT with a controlled comparison. Not a new loss: `models/frame_interp/line_loss.py` (Sobel-gradient L1, and a line-proximity term; unit test: aligned < shifted line < blurred line, passes).
**Design.** Same data, steps (15,000), batch 8, lr 2e-5, seed 0 as `AMT-S_atd`. Seven arms: base (existing run), plus one extra term (edge L1, LPIPS with the VGG net, line proximity) at weight multiplier 1 and 3, where weight = mult x (mean base loss) / (mean extra term) measured with the zero-shot model on 32 training batches at step 0 (calibration printed and stored in config.json). LPIPS is trained with VGG and evaluated with AlexNet. Checkpoint = `last.pth` for ALL arms (not the best-validation-PSNR checkpoint, which would favour pixel-loss arms). Evaluation: full ATD-12K test (2,000 triplets), PSNR, SSIM, LPIPS (Alex), RoI PSNR, Chamfer, plus new count-matched edge metrics: edge F-score at 2 px tolerance (EdgeF) and the ratio of predicted to target edge pixels (EdgeN); paired bootstrap CIs against the base arm.
**Predictions.** L1: at mult 1 every extra term lowers Chamfer and raises EdgeF relative to base; line proximity gives the largest Chamfer/EdgeF change and LPIPS(VGG) the largest LPIPS(Alex) change. L2: PSNR cost at mult 1 is at most 0.15 dB; at mult 3 larger. L3: the line-proximity term beats the plain edge L1 term on Chamfer and EdgeF by a margin whose paired CI excludes zero (if not: the simple gradient loss suffices and no claim is made for the line term). L4 (gaming check): any arm whose Chamfer improves while EdgeN falls below 0.8 is flagged as deleting edges, not as an improvement.
**Decision rule.** A term "helps" if LPIPS and Chamfer both improve against base with paired CIs excluding zero, PSNR falls by at most 0.2 dB, and EdgeN stays in [0.8, 1.25]. Single seed for screening; the base arm and the best one or two helping arms are then repeated with seeds 1 and 2 before any claim. Caveats: single seed in the screen, Canny edges at fixed thresholds, one backbone size, ATD-12K only, no human check; the weight-interpolation slider is not yet combined with these arms.

## 2026-10-21 — Section 44: novelty verification of two proposed ideas, and a correction to section 39 (web search, snippets only; "not found" = absence of evidence)

**Idea 1: decoupled adaptation (freeze motion modules, adapt appearance; module-wise swap analysis; two weight-space knobs).**
Prior art: (a) module-wise freezing in natural-video VFI is studied: Disentangled Motion Modeling (arXiv 2406.17256: flow frozen then synthesis trained, then flow fine-tuned, as teacher ablation); Enhanced Correlation Matching VFI (arXiv 2111.08869: fine-tuned flow beat frozen flow, attributed to a domain gap); MEMC-Net (fixing the flow network hurts a lot); Boost VFI via Motion Adaptation (BMVC 2023, arXiv 2306.13933: freezes everything and trains only a small adapter in the MOTION estimation module for domain gaps); Reda et al. ICCV 2019 (unsupervised domain transfer by fine-tuning with cycle consistency). (b) layer-wise or per-module weight interpolation exists in other domains: layer-wise WiSE-FT (DWiSE-FT, arXiv 2509.00614), Model Stock (ECCV 2024), MonoSoup / LiNeS (2026), DaWin (per-sample). Not found: a module-wise localisation of the animation domain gap in a flow-based interpolator; two-knob (motion vs appearance) weight interpolation for VFI. Note the literature's expectation (adapting motion helps under domain shift) is OPPOSITE to our section 25-26 result (unfreezing SEA-RAFT gave no reliable gain on ATD-12K); our setup differs (SEA-RAFT inside a U-Net pipeline, not AMT's internal modules), so it is contrary evidence worth testing on AMT, not a settled contradiction. Verdict: technique not novel; the animation-specific localisation finding is modest.
**Idea 2: ground-truth-flow supervision of the interpolator's internal flow (AnimeRun).**
Prior art: the AnimeRun paper itself tests whether AnimeRun-fine-tuned flow networks improve interpolation on ATD-12K (RAFT swapped into AnimeInterp's motion module); AniUnFlow-T (2026, unsupervised flow for animation) reports lower AnimeRun EPE and higher ATD-12K interpolation PSNR (31.01 to 31.54 in its own setup, not comparable with ours); LinkTo-Anime also reports interpolation PSNR/SSIM. IFRNet and AMT supervise intermediate flow with LiteFlowNet pseudo-labels. Not found: exact (rendered ground-truth) flow supervising the INTERPOLATOR's intermediate flows. Verdict: largely pre-empted; marginal novelty.
**Correction to section 39.** I wrote that the link between flow accuracy and interpolation quality was not found in the literature. That was overstated: AnimeRun and AniUnFlow-T do evaluate flow quality against interpolation on ATD-12K (with their own interpolators), and they report that better flow helps. Our estimator study (EPE a poor guide; matched generator; 12 SEA-RAFT checkpoints) is therefore a contrasting controlled data point, not a gap-filler, and must be compared with their setups before any claim.
**Sakuga-42M and interpolation.** The dataset paper reports fine-tuning Video CLIP, Video Mamba and SVD; cartoon generation papers (a ToonCrafter-related paper, SketchKeyAnime on the Aesthetic subset, AniSora) use it; no flow-based VFI fine-tuning on it with ATD-12K or other interpolation benchmarks was found. This is the only combination in this round where "new dataset + method" looks open: large-scale animation fine-tuning of flow-based interpolators on a filtered Sakuga subset (access requested 21 Oct; not received).
**Compute is no longer the binding constraint (rental possible).** Binding constraints: data access and filtering time, absence of released decoder training code for ToonCrafter, setup risk, evaluation protocol comparability, and the 6.5 weeks before 8 Dec.

## 2026-10-21 — Section 45: Sakuga data source decision (user decision; provenance recorded)

**What was inspected.** The user chose the Hugging Face repository `DSULT-Core/i-love-anime-sakuga` (recommended to her). It is an UNOFFICIAL mirror of the Sakuga-42M dataset (Pan et al., arXiv 2405.07425; official licence CC BY-NC-SA 4.0, academic research only, official access by application; the user also applied on 21 Oct). Mirror facts: not gated; 41 tar shards (10-26.8 GB each, 1.08 TB total) holding the source videos (members named like `./215219.mp4`, one source video per member, apparently by post id) and parquet metadata (train_small 111,790 clips, train_aesthetic, train_full, val and test 59.7 k clips each, same splits as the official dataset). The dataset card is a joke text (a non-standard "licence" and "Uses: Just don't."; the uploader says they mirrored it because the official site was slow and objects to data requests). The mirror's "licence" has no legal standing over the underlying rights; the official CC BY-NC-SA terms and the original creators' copyright still apply. Decision: use for non-commercial coursework only, keep the data private and local, do not redistribute, cite the official Sakuga-42M paper as the source and state in the report that the copy came from a third-party mirror; switch to or verify against the official copy if access arrives. The risk (access terms of the official dataset) was explained to the user, who decided to proceed.
**Scope.** The full 1 TB is NOT downloaded. Only the first 8 GB of `data/sakuga-split-00.tar` (partial tar, last member truncated and skipped) plus the small metadata parquets (train_small 56 MB, val 30 MB) in `CSC490/sakuga_meta` (untrusted data folder, read with `python -I`; pyarrow and pandas were added to the venv). Metadata columns: identifier (post id : scene), hash_identifier, url_link, scene_start_time, scene_end_time, frame_number, key_frame_number, tags, text_description, aesthetic_score, dynamic_score, rating, text_prob, width, height, file_ext, fps, taxonomy fields. In train_small: rating general 49,734 / sensitive 61,532 / questionable 445 / explicit 79; median resolution 852x480; fps mostly 23.98 (73,695), 24.0, 29.97; text_prob almost always 0.
**Filtering plan (before any training).** Keep only rating == general; height >= 480; fps between 23 and 30; text_prob < 0.1; dynamic_score >= 0.3; aesthetic_score >= 0.5. Cut triplets from scenes (scene_start/end times); drop held or duplicated frames (frame-difference threshold, "on twos"); drop near-duplicates of ATD-12K test frames (perceptual hash) to avoid leakage; keep official val/test splits for evaluation. Triplet spacing and the animation frame rate (many clips run at 12 drawings per second inside 24 fps video) must be checked on real clips before choosing a stride. Pre-registration of the ATD-12K versus ATD-12K plus Sakuga comparison to be written before any training on it.

## 2026-10-21 — Section 46: Sakuga slice, triplet building and checks (data preparation; no training yet)

**Slice.** First 8 GB of shard 00 (partial tar; truncated last member skipped) gave 1,027 source videos (7.5 GB), extracted with `scripts/sakuga_extract.py` (only members named exactly `./<digits>.<mp4|webm|gif>`; never extracted by stored path; size-capped). All 1,027 videos matched metadata (8,992 scene rows over the five parquet files). Official splits are by SCENE, and the same videos occur in train, validation and test scenes (train_full 1,019 videos, val 332, test 296), so training on train scenes and evaluating on test scenes would leak characters and style. Decision: split BY VIDEO (md5 of the post id): 8% test, 4% validation, 88% train.
**Filters** (metadata): rating general, height >= 480, fps 23-30, text_prob < 0.1, dynamic_score >= 0.3, aesthetic_score >= 0.5, at least 12 frames: 2,089 scenes in 619 videos.
**Held frames measured** on 40 random filtered scenes (1,699 consecutive pairs): 16.7% of consecutive frame pairs are near-duplicates (mean abs gray difference < 1), 11.8% < 0.5, 25% < 2; per-scene share of duplicates has median 6% and 90th percentile 53% (some scenes run on twos or threes); the median difference between non-duplicate consecutive frames is 10.8 gray levels (large motion). Hence triplets use three consecutive DISTINCT drawings (`scripts/sakuga_build_triplets.py`: scene cuts split sequences at mean abs difference > 40; frames closer than 1.5 to the last kept drawing are dropped; endpoints must differ by 4-45; at most 10 triplets per scene; JPEG quality 95, native height 480).
**Result.** 15,729 triplets from 611 videos: train 13,796, val 924, test 1,009 (`CSC490/sakuga_triplets`, manifest.csv). A visual montage of four random triplets shows consecutive drawings with genuine motion (camera zoom, hand, face). Compare ATD-12K: about 9,500 training triplets.
**Leakage check** (`scripts/sakuga_leak_check.py`): dHash (64 bit) of every Sakuga middle frame against the 2,000 ATD-12K test middle frames: 546 triplets (3.5%) within Hamming distance 8 (minimum-distance quantiles 0 / 5 / 9 / 16 at the 0 / 1 / 5 / 50 percentile). dHash on flat animation frames produces false matches, so this is a conservative flag, not proof of overlap; all 546 are excluded from training (`leak_flagged.csv`).
**Caveats.** Data come from only one 8 GB slice of one shard (one tar shard may not be a random sample of the dataset; not checked); lower resolution than ATD-12K (480p vs 540p); JPEG source (re-compressed web video); no check yet that Sakuga distinct-drawing triplets are comparable in motion size to ATD-12K triplets (endpoint difference distribution not compared); the mirror provenance (section 45).
**Next.** Pre-register the ATD-12K versus ATD-12K plus Sakuga comparison before training; the fine-tuning script needs a mixed-dataset option (Atd12k loader with height=480 for Sakuga).

## 2026-10-21 — Section 47: rented GPU (Vast.ai) and day-1 jobs (pre-registered before running)

**Decision (user confirmed 21 Oct).** Rent one A100 SXM4 80 GB (offer 53572331 at the time of the search, about 1.46 USD/hour, 32 vCPU, 126 GB RAM, North Carolina, reliability 99.5%), standard instance, budget cap 100 USD, destroy when idle. Only ATD-12K and code go to the machine; the Sakuga data (unofficial mirror) stays local. `rtx4900/deploy/` holds the scripts. Local smoke tests passed for fine-tuning AMT-L and AMT-G (30 steps).
**Day-1 jobs (`deploy/run_day1.sh`).** Base loss (Charbonnier + ternary), 15,000 steps, batch 8, lr 2e-5, seeds 0, 1, 2 for AMT-S, AMT-L and AMT-G, three lanes in parallel on one GPU, then evaluation of all nine fine-tunes plus the three zero-shot models on the full ATD-12K test set (same environment and code for every arm). Purpose: (a) the seed spread of the base fine-tune, (b) whether the fine-tuning gain depends on backbone size, (c) a stronger absolute model. The local AMT-L run used 8,000 steps; the remote runs standardise to 15,000.
**Predictions.** R1: every fine-tune beats its zero-shot model on test PSNR by +0.2 to +0.6 dB. R2: the gain shrinks with backbone size (S larger than L larger than G) because the stronger zero-shot model leaves less to adapt. R3: the seed standard deviation of test PSNR is at most 0.05 dB. R4: the fine-tuned AMT-G is the best absolute model (test PSNR at least 29.4, versus 29.33 for the local fine-tuned AMT-S). R5: LPIPS and edge scores worsen after fine-tuning for all sizes, as in section 30. No kill rule: these are descriptive, seed-controlled baselines for the later loss and data comparisons. Caveats: first use of this machine and software stack (the check that remote results match local ones is the AMT-S seed 0 run against the local `AMT-S_atd`); 15,000 steps may not suit the larger backbones.
**Instance lifecycle (user instruction, 21 Oct, supersedes "destroy when idle" above).** The rented instance (ID 57127330, about 1.62 USD/hour including the 200 GB disk) is NOT destroyed or stopped unless the user says so. When the queue is idle the cost is reported against the 100 USD cap and the user decides.
**Day-1 launch notes (22 Oct 00:30 remote clock, 21 Oct 20:30 local).** The remote image has Python 3.11 but our pins (numpy 2.5.x, scipy 1.18, pandas 3.0) need Python >= 3.12, so `deploy/setup_remote.sh` uses uv to install a standalone Python 3.12; torch 2.11.0+cu128 sees the A100. A 60-step AMT-G smoke test passed. First launch was far too slow: the container is limited to 32 vCPUs but `nproc` reports the host's 256 cores, so every library started 256 threads and three jobs thrashed (no step-0 validation after 5 minutes). Fix: cap OMP/MKL/OpenBLAS threads at 4 and OpenCV at 2 in `deploy/run_day1.sh`; after the fix AMT-S ran at about 4.3 steps/s with three jobs sharing the GPU (GPU 100%). Helper scripts: `deploy/status.sh`, `deploy/restart_day1.sh`, `CSC490/vast_remote.sh` (outside the repo).

## 2026-10-21 — Section 48: "pick, don't blend" — mask-sharpening probe (pre-registered before any run)

**Observation (our own showcase).** On hard large-motion triplets (e.g. the Alice triplet, level 2) every model draws a faint double image. AMT builds its output as `mask * warp(frame0) + (1 - mask) * warp(frame1)` with a sigmoid mask (three flow/mask sets averaged, then a refinement block); when the motion estimate is wrong the two warped copies disagree and a soft blend shows both.
**Idea.** In animation a pixel of the true middle frame usually comes from one endpoint, so sharpening or binarising the mask should reduce double images. **Literature (searches, snippets only):** quasi-binary masks exist (PerVFI, CVPR 2024, which also warns that fully hard masks fail where the motion estimate is wrong), per-pixel source selection exists in multi-image interpolation, ghosting from blending is a known failure; not found: entropy-style mask prior on a pretrained AMT, or a study for animation with edge-count ghosting metrics. Claim level: application with a controlled test, not a new principle.
**Probe (no training), `scripts/diagnostics/mask_probe.py`.** Sharpen the mask at inference, mask' = sigmoid(tau * logit(mask)), tau in {1 (original), 2, 4, 8, inf (hard)}, for AMT-S zero-shot and AMT-S fine-tuned (`runs/AMT-S_atd/best.pth`), full ATD-12K test set. The vendored `models/AMT/networks/blocks/multi_flow.py` was modified (module variables `MASK_TAU`, `LAST_MASK_ENTROPY`; default behaviour unchanged); the upstream copy in `external/AMT` and the rented-machine copy are untouched. Metrics: PSNR, LPIPS (Alex), Chamfer, edge F-score, EdgeN (predicted/target edge pixels; above 1 = extra edges), per level; paired bootstrap CIs against tau = 1.
**Predictions.** M1: moderate sharpening (tau 2-4) lowers EdgeN toward 1 and Chamfer by at least 5% relative, with PSNR within +/-0.1 dB and LPIPS not worse. M2: the hard mask (tau = inf) lowers Chamfer further but costs PSNR (0.1-0.5 dB), mostly at level 2 where the motion is wrong. M3: the effect is larger for the fine-tuned model (whose Chamfer regressed from 10.2 to 15.9), recovering at least one third of that regression at some tau.
**Decision rule.** Signal if some tau lowers Chamfer by at least 5%, raises EdgeF, and costs at most 0.15 dB PSNR with LPIPS not worse, all with paired CIs excluding zero; then fine-tune with a mask-entropy penalty (`LAST_MASK_ENTROPY`) as a second pre-registered step. Otherwise report a negative result and stop. Caveats: one backbone size (S), one seed, Canny edges at fixed thresholds, inference-time thresholding changes what the following refinement block sees (it was trained on soft masks), PSNR is not expected to rise.

### Section 43 result: loss study on AMT-S (`overnight/loss_eval/`, full ATD-12K test, 2,000 triplets, `last.pth` of every arm, single seed)
| Arm (weight mult) | PSNR | LPIPS | Chamfer | EdgeF | EdgeN | L0 / L1 / L2 PSNR |
|---|---|---|---|---|---|---|
| base (Charbonnier + ternary) | 29.330 | 0.0838 | 15.91 | 0.775 | 0.695 | 32.03 / 29.00 / 25.90 |
| + Sobel edge L1 (x1) | 29.292 | 0.0808 | 14.91 | 0.791 | 0.723 | 31.99 / 28.99 / 25.85 |
| + Sobel edge L1 (x3) | 29.239 | 0.0796 | 15.08 | 0.797 | 0.734 | 31.96 / 28.93 / 25.76 |
| + LPIPS-VGG (x1) | 29.106 | 0.0607 | 8.41 | 0.842 | 0.842 | 31.85 / 28.80 / 25.60 |
| + LPIPS-VGG (x3) | 28.932 | 0.0580 | 7.18 | 0.856 | 0.896 | 31.71 / 28.58 / 25.43 |
| + line proximity (x1) | 29.048 | 0.0739 | 11.89 | 0.817 | 0.790 | 31.65 / 28.72 / 25.76 |
| + line proximity (x3) | 24.133 | 0.2188 | 11.34 | 0.828 | 1.327 | 24.91 / 24.02 / 23.17 |
Paired differences against base (95% CI) all exclude zero, e.g. LPIPS(x1): PSNR -0.224 [-0.242, -0.207], LPIPS -0.0230 [-0.0239, -0.0222], Chamfer -8.61 [-9.71, -7.57], EdgeF +0.0665; edge(x1): PSNR -0.038 [-0.054, -0.022], LPIPS -0.0030, Chamfer -1.37 [-1.96, -0.86], EdgeF +0.0155.
**Against the pre-registered predictions and rule.** L1 PARTLY REFUTED: at x1 every term lowers Chamfer and raises EdgeF (as predicted), LPIPS-VGG gives the largest LPIPS(Alex) gain (as predicted), but the line-proximity term does NOT give the largest Chamfer/EdgeF change; the plain LPIPS term does (Chamfer -8.6 vs -4.8). L2 partly refuted: PSNR cost at x1 is 0.038 (edge, within 0.15) but 0.224 (LPIPS) and 0.282 (line); larger at x3, and the line x3 arm FAILED (PSNR 24.13, LPIPS 0.219, EdgeN 1.33: over-weighted, extra edges and artifacts; one run, cause not investigated). L3: at x1 line proximity beats edge L1 on Chamfer (11.89 vs 14.91) and EdgeF (0.817 vs 0.791); the CIs against base do not overlap, a direct paired line-vs-edge CI was not computed; but the plain LPIPS term beats both, so no claim is made for the line term as such. L4 (gaming check) as worded is mis-specified: the base arm itself has EdgeN 0.695 (< 0.8, blur removes edges), and every arm RAISES EdgeN toward 1, so no arm deletes edges relative to base. **Decision rule, applied strictly: no arm "helps"**: each misses exactly one criterion (edge x1 and x3: EdgeN below 0.8; LPIPS x1: PSNR cost 0.224 > 0.2 by 0.024 dB; line x1: PSNR 0.282 and EdgeN 0.79). Stated honestly, the criteria were too tight for the base arm's own blur; this is not changed retroactively.
**Against the published model (paired over triplets, 95% CI; zero-shot AMT-S from `diag_external`):** base: PSNR +0.450 [+0.424, +0.478], LPIPS +0.0113 (worse), Chamfer +6.56 (worse). **LPIPS x1: PSNR +0.226 [+0.202, +0.249], LPIPS -0.0117 [-0.0125, -0.0110], Chamfer -2.29 [-2.91, -1.78] (better on all three at once).** LPIPS x3: PSNR +0.052 [+0.031, +0.075], LPIPS -0.0145, Chamfer -3.76 (better on all three). Edge x1: PSNR +0.412, LPIPS +0.0083 (worse), Chamfer +5.22 (worse). Line x1: PSNR +0.168, LPIPS +0.0014 (worse), Chamfer +1.91 (worse). EdgeF of the zero-shot model is not in this table (to come from the mask probe's tau = 1 row).
**Reading.** The perceptual (LPIPS-VGG) term removes the fine-tuning regression and goes beyond it: the fine-tuned model is then better than the published AMT-S on PSNR, LPIPS and Chamfer together. Single seed; Chamfer and EdgeF use fixed Canny thresholds; LPIPS(Alex) is evaluated while LPIPS(VGG) is trained, so the metric itself is not the training loss but both are LPIPS-family; no human check. Next (to be pre-registered before running): seeds 1 and 2 of LPIPS x1 (local), an intermediate weight (x0.5), and the weight-interpolation slider on the LPIPS arm; no claim before the seeds.

## 2026-10-21 — Section 49: LPIPS-term follow-up on AMT-S (pre-registered before running)

**Design.** Same recipe as section 43 (15,000 steps, batch 8, lr 2e-5, `last.pth`), LPIPS-VGG term with weight = mult x (mean base loss)/(mean term at step 0). New runs: seeds 1 and 2 of mult 1 (`AMT-S_lpips_m1_s1`, `_s2`), mult 0.5 (`AMT-S_lpips_m05`) and mult 2 (`AMT-S_lpips_m2`), seed 0. Evaluation: full ATD-12K test, PSNR / SSIM / LPIPS(Alex) / Chamfer / EdgeF / EdgeN with paired CIs against `AMT-S_base` (local seed 0) and against the published zero-shot AMT-S.
**Predictions.** P1 (replication): in all three seeds of mult 1, PSNR is above the published AMT-S by at least +0.15 dB and LPIPS and Chamfer are below it; the seed standard deviation of test PSNR is at most 0.05 dB. P2 (dose response): PSNR, LPIPS and Chamfer move monotonically with the multiplier (0.5, 1, 2, 3): PSNR falls, LPIPS and Chamfer fall. P3: mult 0.5 keeps PSNR within 0.15 dB of the base arm (29.33) while improving LPIPS by at least 0.01 relative to base (this would meet the section-43 PSNR criterion). **Kill rule / claim rule:** the "better than published on every metric" claim is made only if P1 holds in all three seeds; if one seed fails it is reported as seed-dependent. Caveats: AMT-S only; ATD-12K only; fixed Canny thresholds; LPIPS family overlap between training (VGG) and evaluation (Alex); no human check; the weight-interpolation slider on the LPIPS arm is a separate later step.

### Section 48 result: mask-sharpening probe (`diag_maskprobe/log.txt`, full ATD-12K test, AMT-S, tau = 1 is the original model)
| model, tau | PSNR | LPIPS | Chamfer | EdgeF | EdgeN | L0 / L1 / L2 PSNR |
|---|---|---|---|---|---|---|
| zero-shot, 1 | 28.880 | 0.0725 | 10.18 | 0.8325 | 0.823 | 31.69 / 28.54 / 25.32 |
| zero-shot, 2 | 28.798 | 0.0719 | 9.76 | 0.8343 | 0.832 | 31.63 / 28.46 / 25.20 |
| zero-shot, 4 | 28.710 | 0.0710 | 9.54 | 0.8362 | 0.847 | 31.56 / 28.37 / 25.08 |
| zero-shot, 8 | 28.641 | 0.0704 | 8.89 | 0.8374 | 0.882 | 31.51 / 28.31 / 24.98 |
| zero-shot, hard | 28.542 | 0.0716 | 8.55 | 0.8373 | 1.009 | 31.41 / 28.23 / 24.87 |
| fine-tuned, 1 | 29.330 | 0.0838 | 15.75 | 0.7753 | 0.695 | 32.03 / 29.00 / 25.90 |
| fine-tuned, 2 | 29.253 | 0.0825 | 15.05 | 0.7788 | 0.703 | 31.97 / 28.93 / 25.80 |
| fine-tuned, 4 | 29.177 | 0.0809 | 14.67 | 0.7832 | 0.714 | 31.91 / 28.85 / 25.71 |
| fine-tuned, 8 | 29.121 | 0.0798 | 14.33 | 0.7867 | 0.725 | 31.85 / 28.80 / 25.64 |
| fine-tuned, hard | 29.047 | 0.0794 | 13.11 | 0.7908 | 0.784 | 31.77 / 28.73 / 25.58 |
Paired differences against tau = 1 (95% CI), fine-tuned: tau 2: PSNR -0.077 [-0.081, -0.074], LPIPS -0.0013, Chamfer -0.86 [-1.18, -0.60], EdgeF +0.0036; tau 4: PSNR -0.153, Chamfer -2.01 [-2.54, -1.58]; hard: PSNR -0.283 [-0.294, -0.273], Chamfer -4.02 [-4.75, -3.35], EdgeF +0.0155, level-2 PSNR -0.324. Zero-shot, tau 2: PSNR -0.082, LPIPS -0.0006, Chamfer -0.51 [-0.73, -0.35]; hard: PSNR -0.337, Chamfer -2.48.
**Against the pre-registration.** M1 holds, weakly: fine-tuned tau 2 lowers Chamfer by 5.5% (paired -0.86 of 15.75) with PSNR -0.077 (within 0.1), LPIPS better, EdgeN 0.695 to 0.703 (toward 1); zero-shot tau 2 is borderline (Chamfer -5.0%). At tau 4 the PSNR cost (-0.153 and -0.170) exceeds the 0.1 dB window. M2 holds: the hard mask lowers Chamfer most and costs 0.28-0.34 dB PSNR, larger at level 2 (-0.32 / -0.45). M3 holds: the effect is larger for the fine-tuned model (Chamfer -4.02 vs -2.48); tau 4 already recovers 2.01 of the 5.57-unit fine-tuning regression (more than one third) at -0.153 dB, and the hard mask recovers 72% of it at -0.283 dB. **Decision rule (signal at some tau with Chamfer at least 5% lower, EdgeF up, PSNR cost at most 0.15, LPIPS not worse, CIs excluding zero):** met, narrowly, by the fine-tuned model at tau = 2 only.
**Reading (honest).** (1) Sharpening the mask is a smooth, monotone PSNR-versus-sharpness trade-off, like the weight-blend slider, not a free improvement. (2) The LPIPS-term fine-tune (section 43: PSNR 29.106, Chamfer 8.41) dominates every mask setting (best mask setting for the fine-tuned model: PSNR 29.047 at Chamfer 13.1), so as a lever the mask is much weaker than the loss. (3) The fine-tuned model has too FEW edges (EdgeN 0.695), not extra ones: its regression in line fidelity is blur and thinning, not double edges, so ghosting is not the main cause of that regression. (4) The hardest triplets (level 2) lose the most PSNR under sharpening, consistent with the literature warning that hard masks fail where the motion is wrong; this approach cannot repair the Alice-type failures. Caveats: one backbone size and one seed; inference-time thresholding changes the input of the following refinement block (trained on soft masks); fixed Canny thresholds. Consequence: the second pre-registered step (fine-tuning with a mask-entropy penalty) is low priority; at most one optional run combined with the LPIPS term.

## 2026-10-21 — Section 50: hard-case training on AMT-S (pre-registered before any run)

**Why.** Large-motion triplets are where every model fails (Alice-type cases; test PSNR by level for the fine-tuned AMT-S: L0 32.0, L1 29.0, L2 25.9). The mask probe (section 48) showed sharpening cannot repair them and hurts level 2 most. The next lever is the training distribution.
**Difficulty proxy** (`scripts/difficulty_proxy.py`): mean absolute gray difference between the two input frames at 480x270. On the test set it rises with the annotated level (mean 6.2 / 8.4 / 13.2 for levels 0 / 1 / 2; Spearman with level +0.543, a moderate proxy). ATD-12K training quantiles 33/50/67/90%: 4.8 / 6.8 / 9.3 / 15.6; hard = proxy >= 9.3 (the top third; 3,318 of 9,995 training triplets). Sakuga triplets (leak-free train split, 13,336) have much larger proxy values (quantiles 10.2 / 14.7 / 20.5 / 33.1; 9,517 are at least 9.3), because each triplet spans three consecutive distinct drawings.
**Arms** (all AMT-S + LPIPS term x1, 15,000 steps, batch 8, lr 2e-5, seed 0, `last.pth`; `scripts/finetune_amt_hard.py`, a copy of `finetune_amt.py` with new options; the shared dataset class `models/frame_interp/atd12k.py` got backward-compatible `dir` and `hard` arguments): H1 `AMT-S_hard_over`: hard triplets sampled 3x as often; H2 `AMT-S_hard_w`: hard triplets weighted 3x in the loss (batch-normalised); H3 `AMT-S_hard_sak`: ATD-12K plus the 9,517 Sakuga triplets with proxy >= 9.3 (480p web video, mirror data, section 45; 546 leak-flagged triplets excluded). Control: `AMT-S_lpips_m1` seed 0 (and its seeds 1 and 2 for the noise level). Evaluation: full ATD-12K test; `scripts/diagnostics/hard_slice.py`: PSNR by level and on the HARD SLICE (the 200 test triplets with the lowest PSNR of the independent model B_atd_frozen), paired CIs against the control, plus LPIPS and Chamfer.
**Predictions.** HC1: H1 and H2 raise level-2 PSNR by +0.3 to +0.8 dB over the control and the hard slice by at least as much, with level-0 and overall PSNR within 0.1 dB of the control. HC2: H3 raises level 2 more than H1 and H2, but with more risk for level 0 (domain shift: lower resolution, compressed web video). HC3: LPIPS and Chamfer stay within 0.003 and 1.0 of the control for all arms. **Claim rule:** an arm "helps hard cases" only if level-2 PSNR rises by at least +0.3 dB with a CI excluding zero, the hard-slice CI excludes zero, and level-0 and overall PSNR fall by at most 0.1 dB; the gain must also exceed the seed spread seen in the LPIPS x1 seeds; a helping arm is then repeated with seeds 1 and 2 before any claim. Caveats: the proxy is only moderately tied to the annotated level; the threshold 9.3 is a design choice; single seed in the screen; the control's own seed noise is known only after its seeds finish; Sakuga proxy values are not on the same scale as ATD-12K (three consecutive drawings); no human check.

### Section 49 result and CORRECTION (LPIPS follow-up on AMT-S; `overnight/lpips_eval_INVALID_s2_m2.log`, full ATD-12K test)
**Error on my side.** While the follow-up queue was running I edited the shared module `models/frame_interp/atd12k.py` (adding `dir` and `hard` arguments for section 50). On Windows the DataLoader workers re-import the module from disk, so the two runs that were in progress (`AMT-S_lpips_m1_s2` and `AMT-S_lpips_m2`, started 22:32) crashed after about 4,000 steps with `AttributeError: 'Atd12k' object has no attribute 'hard'` (logs kept as `*_crashed.log`); the queue wrote their step-4,000 `last.pth` and the evaluation then scored those partial models. **Their rows (m1_s2: PSNR 28.90; m2: PSNR 28.77) are INVALID and are not used.** Both runs are rerun from scratch (`overnight/driver6.sh`) and a corrected evaluation (`lpips_eval2`) follows. Rule from now on: no edit to any module imported by a running job; use a copy.
**Valid results** (both runs finished all 15,000 steps; test set, paired CIs).
| Arm | PSNR | LPIPS | Chamfer | EdgeF | EdgeN | L0 / L1 / L2 PSNR |
|---|---|---|---|---|---|---|
| base | 29.330 | 0.0838 | 15.75 | 0.775 | 0.695 | 32.03 / 29.00 / 25.90 |
| LPIPS x0.5 | 29.176 | 0.0640 | 9.98 | 0.829 | 0.802 | 31.91 / 28.84 / 25.71 |
| LPIPS x1, seed 0 | 29.106 | 0.0607 | 8.41 | 0.842 | 0.842 | 31.85 / 28.80 / 25.60 |
| LPIPS x1, seed 1 | 29.121 | 0.0606 | 8.27 | 0.842 | 0.837 | 31.86 / 28.79 / 25.64 |
Against the PUBLISHED zero-shot AMT-S (paired over triplets, 95% CI): x1 seed 0: PSNR +0.226 [+0.202, +0.250], LPIPS -0.0117 [-0.0125, -0.0109], Chamfer -2.29 [-2.90, -1.77]; **x1 seed 1: PSNR +0.241 [+0.218, +0.264], LPIPS -0.0118 [-0.0126, -0.0111], Chamfer -2.35 [-2.98, -1.79] (replicates seed 0)**; x0.5: PSNR +0.296 [+0.273, +0.320], LPIPS -0.0084 [-0.0091, -0.0078], Chamfer -0.47 [-0.87, -0.07] (only just better on line distance; EdgeF 0.829 vs 0.8325 for the published model).
**Against the predictions (partial).** P1 (replication, three seeds needed): two of three seeds done and they agree closely (PSNR 29.106 and 29.121; seed spread 0.015 dB so far); seed 2 pending. P2 (monotone dose response): x0.5 -> x1 -> x3 PSNR 29.176 / 29.11 / 28.93, LPIPS 0.0640 / 0.0607 / 0.0580 and Chamfer 9.98 / 8.41 / 7.18 are monotone; x2 pending. P3: x0.5 keeps PSNR within 0.15 dB of base (-0.154, narrowly missed by 0.004) and improves LPIPS by 0.0197 (met); so x0.5 almost but not quite meets the section-43 PSNR criterion. The claim "better than the published model on every metric" is made only after seed 2 (rule from section 49).

## 2026-10-21 — Section 51: LPIPS-term recipe on the larger AMT backbones, rented A100 (pre-registered before any run)

**Design.** `deploy/run_day2.sh` (tmux session `day2` on the rented machine; it waits for the day-1 queue to print "ALL DONE day1"): AMT-L and AMT-G fine-tuned on ATD-12K with Charbonnier + ternary + LPIPS-VGG term, multiplier 1 (weight = mult x mean base loss / mean LPIPS term at step 0), 15,000 steps, batch 8, lr 2e-5, `last.pth`, seeds 0 and 1, two lanes in parallel on the one GPU. Then one evaluation of the published L and G models, the base-loss seeds 0-2 of day 1 and the new LPIPS seeds on the full ATD-12K test set (`logs/eval_day2` on the machine). Planned to keep the GPU busy until about 09:00 local on 22 Oct. Reference numbers for the published models (section 29): AMT-L 28.949 dB / LPIPS 0.0720 / Chamfer 10.64; AMT-G 29.066 / 0.0716 / 11.00.
**Predictions.** T1: for both sizes the LPIPS fine-tune beats its published model on PSNR (by at least +0.05 dB), LPIPS and Chamfer together, with paired CIs excluding zero, in both seeds. T2: the PSNR gain over the published model shrinks with backbone size (S about +0.23, then L, then G) because a stronger backbone leaves less to adapt. T3: the seed spread of test PSNR is at most 0.05 dB. T4: the base-loss fine-tune of L and G, like S, worsens LPIPS and Chamfer relative to the published model (section 30 showed this for S and L). No kill rule: descriptive; the sentence "the LPIPS recipe transfers across backbone sizes" is claimed only if T1 holds for both sizes in both seeds. Caveats: no per-size hyper-parameter tuning (15,000 steps and lr 2e-5 were chosen for AMT-S); a different software stack and GPU from the local runs (the remote AMT-S base seed 0 against the local `AMT-S_atd` is the consistency check); ATD-12K only; fixed Canny thresholds; no human check; the machine keeps billing when idle (user rule: it is not stopped or destroyed without the user's say).

## 2026-10-22 — Section 52: ToonCrafter zero-shot baseline on 100 ATD-12K test triplets (pre-registered before the full run; one smoke-test triplet seen)

**Setup.** ToonCrafter (Apache-2.0 code and weights licence file; weights `Doubiiu/ToonCrafter` model.ckpt, 10.5 GB) runs on the rented A100 in its own Python 3.10 / torch 2.0.0 environment (`deploy/toon_env.sh`; the GUI OpenCV build needed libGL and was replaced by the headless build, `deploy/toon_fix.sh`). `scripts/diagnostics/toon_baseline.py` feeds frame 1 and frame 3 of a 960x540 test triplet through ToonCrafter's own resize (short side 320) and centre crop (512x320), empty prompt, no sketch, 50 DDIM steps, guidance 7.5, eta 1.0, frame stride 10 (the authors' script value), seed 123; the video writer is bypassed (no compression) and frames 7 and 8 (nearest the temporal middle of its 16 frames, frames 0 and 15 being the inputs) are saved with the ground-truth middle frame passed through the same transform. 100 triplets, seeded random: 50 level-2, 25 level-1, 25 level-0 (`overnight/toon_selection.json`). `scripts/diagnostics/toon_compare.py` scores ToonCrafter and AMT-S arms (published, base fine-tune, + LPIPS term) on exactly the same 512x320 region (AMT predicts at full resolution, then the same resize and crop): PSNR, LPIPS(Alex), Chamfer, EdgeF per level with paired CIs against ToonCrafter frame 8. Smoke test (one level-2 triplet, not evidence): ToonCrafter is sharp but not pixel-aligned (PSNR 19.1 against 21.8 for published AMT-S and 22.4 for AMT-S + LPIPS on that triplet). Speed while sharing the card with three training jobs: about 140 s per triplet (the README reports about 24 s on an idle A100).
**Predictions.** TC1: ToonCrafter's PSNR is below that of all three AMT-S arms at levels 0 and 1 by at least 1 dB (a generative model does not reproduce the recorded frame pixel for pixel); at level 2 the gap is smaller (under 1 dB) and may reverse. TC2: at level 2 ToonCrafter's edge F-score is higher than that of the base fine-tuned AMT-S (sharper lines) and comparable to the LPIPS arm. TC3: ToonCrafter's LPIPS(Alex) is not better than the AMT-S + LPIPS arm at any level (the authors note LPIPS suits generative outputs poorly). Descriptive study: no kill rule; no claim about "who is better" beyond the stated metrics at 512x320. Caveats: 100 triplets (stratified, so no overall mean); one seed and one setting of ToonCrafter (nothing tuned: empty prompt, fs 10, no sketch); the centre crop drops about 10% of the frame width; ToonCrafter's frames 7 and 8 need not correspond in time to the recorded middle frame (both are reported, no selection); human judgement of sharpness is not measured.

## 2026-10-22 — Section 53: queued overnight batch on the local GPU (pre-registered before any run): slider on the LPIPS arm, frozen-module ablation, automatic replication of hard-case arms

`overnight/driver7.sh` waits for queues 5 and 6 (hard-case arms, LPIPS reruns and their evaluations), then runs the three items below.
**(1) Weight-blend slider on the LPIPS arm** (`wise_amt.py`, training-free, full test set): alpha in {0, 0.25, 0.5, 0.75, 1} between the published AMT-S and `AMT-S_lpips_m1`. S1: for every alpha the LPIPS(Alex) stays below the published model's 0.0725 and PSNR lies between the two endpoints (within 0.05 dB). S2: at least one intermediate alpha gives a higher PSNR than the alpha = 1 endpoint by at least 0.05 dB while keeping LPIPS and Chamfer better than the published model (a setting that is better than the plain LPIPS arm on PSNR without losing the perceptual gains).
**(2) Frozen-module ablation** (the bridge between the A/B/C study and AMT; `scripts/finetune_amt_freeze.py`, LPIPS x1 recipe, seed 0, 15,000 steps, `last.pth`). AMT-S top-level modules: MOTION group = `feat_encoder` (correlation features), `update4`, `update3`, `update2` (correlation-lookup flow refinement), `decoder4` (initial flow): 1,629,168 parameters (54%); REST group = `encoder` (context pyramid), `decoder3`, `decoder2`, `decoder1` (upsampling decoders that also output refined flows, the blending mask and the residual), `comb_block`: 1,361,375 parameters (46%). Arms: `AMT-S_freeze_motion` (train REST only), `AMT-S_freeze_rest` (train MOTION only); control: `AMT-S_lpips_m1` (all trainable; seeds 0-2). Note the split is only approximate: decoders 1-3 also refine flow. F1: freezing the motion group keeps at least 90% of the control's PSNR gain over the published model (about +0.23 dB, so at least +0.20) and at least 80% of its LPIPS and Chamfer gains (LPIPS at most -0.0094, Chamfer at most -1.83 against the published model). F2: training only the motion group keeps at most 60% of the control's LPIPS and Chamfer gains. The story "the motion prior is already good; adaptation lives in appearance" is stated only if both F1 and F2 hold; otherwise the outcome is reported as it is. Caveats: single seed for the two arms; module groups are a design choice; same data, steps and loss as the control.
**(3) Replication by rule.** `scripts/diagnostics/hard_decide.py` applies the section-50 claim rule to the hard-case evaluation (`overnight/hard_eval`, control `AMT-S_lpips_m1`) and every arm that qualifies is repeated with seeds 1 and 2 (`finetune_amt_hard.py`, same flags), followed by a joint evaluation against the three seeds of the control (`overnight/hard_seeds_eval`). If no arm qualifies nothing is run and that is the result. All outputs (`hard_decide.txt`, `hard_qualify.txt`, `queue7.log`) are produced automatically.

## 2026-10-22 — Section 54: robustness of the LPIPS recipe to learning rate and training length (pre-registered before any run)

`overnight/driver8.sh` (starts after queue 7). Three runs of `AMT-S + LPIPS x1`, seed 0, same data and loss as the control `AMT-S_lpips_m1` (lr 2e-5, 15,000 steps, `last.pth`): `_lr1e-5` (lr 1e-5), `_lr4e-5` (lr 4e-5), `_30k` (lr 2e-5, 30,000 steps). Evaluation on the full ATD-12K test set with paired CIs (`overnight/robust_eval`), plus the published AMT-S numbers from section 29 / the mask probe (28.880 dB, LPIPS 0.0725, Chamfer 10.18, EdgeF 0.8325).
**Predictions.** R1: all three variants still beat the published model on PSNR, LPIPS and Chamfer together. R2: 30,000 steps change the test PSNR by at most 0.1 dB relative to 15,000 steps (the recipe has converged) and LPIPS by at most 0.003. R3: lr 1e-5 lands between the published model and the control on PSNR, LPIPS and Chamfer (less adaptation); lr 4e-5 goes beyond the control (lower LPIPS and Chamfer, lower PSNR). **Claim rule:** the sentence "the LPIPS recipe is robust to learning rate and training length" is stated only if R1 holds for all three variants. Caveats: one seed each; only three settings; AMT-S only; ATD-12K only; the seed spread of the control (seeds 0-2) is the yardstick for what counts as a difference.

### Section 50 result: hard-case training (`overnight/hard_eval`, full ATD-12K test, 2,000 triplets, `last.pth`, seed 0) — NEGATIVE
| Arm | PSNR | LPIPS | Chamfer | EdgeF | L0 / L1 / L2 PSNR | hard slice PSNR |
|---|---|---|---|---|---|---|
| control `AMT-S_lpips_m1` | 29.106 | 0.0607 | 8.41 | 0.842 | 31.85 / 28.80 / 25.60 | 20.62 |
| H1 oversample x3 | 29.132 | 0.0611 | 8.58 | 0.840 | 31.85 / 28.81 / 25.67 | 20.65 |
| H2 loss weight x3 | 29.114 | 0.0610 | 8.13 | 0.842 | 31.86 / 28.77 / 25.64 | 20.62 |
| H3 + Sakuga (9,517 triplets) | 29.033 | 0.0649 | 9.49 | 0.830 | 31.78 / 28.68 / 25.57 | 20.65 |
Paired differences against the control (95% CI): H1: level 2 +0.072 [+0.040, +0.106], level 0 +0.005 [-0.014, +0.025], hard slice +0.029 [-0.018, +0.077], overall +0.026; H2: level 2 +0.037 [+0.005, +0.072], hard slice +0.004 [-0.051, +0.056]; H3: level 2 -0.037 [-0.088, +0.010], level 0 -0.066 [-0.105, -0.034], hard slice +0.025 [-0.059, +0.109], overall -0.072 [-0.096, -0.049], LPIPS +0.0041, Chamfer +1.23.
**Against the pre-registration.** HC1 REFUTED: oversampling and loss weighting raised level-2 PSNR by only +0.07 and +0.04 dB (predicted +0.3 to +0.8) and the hard slice not at all (CIs include zero); level 0 and overall stay within 0.1 dB as predicted. HC2 REFUTED: the Sakuga arm does not raise level 2 (-0.04 dB, CI includes zero) and costs level-0 PSNR (-0.066 dB), LPIPS (+0.0041) and Chamfer (+1.23): the domain shift (480p compressed web video, three-drawing triplets) hurts the in-domain test more than the extra large-motion examples help. HC3: met by H1 and H2 (LPIPS +0.0004 / +0.0002, Chamfer +0.34 / +0.08), NOT met by H3 (LPIPS +0.0041 > 0.003, Chamfer +1.23 > 1.0). **Claim rule (section 50): no arm qualifies; the automatic replication (queue 7) therefore runs nothing.**
**Reading.** Showing the model more, or more heavily weighted, large-motion triplets from ATD-12K barely moves the large-motion error (about +0.05 dB at level 2); more large-motion data from a different source hurts. The Alice-type failures are therefore not a training-frequency problem for AMT-S; they look limited by the model (deterministic regression with an ambiguous target) rather than by exposure. Consequence for the project: the large-motion failure is reported as a documented limitation with a generative reference (ToonCrafter, section 52), not as something our training changes fix. Caveats: single seed each (the seed spread of the control, about 0.015 dB for PSNR, is smaller than the tiny positive effects, so even +0.07 at level 2 is a statistically detectable but practically negligible effect); the proxy ties only moderately to the annotated level (Spearman 0.54); factor 3 and threshold 9.3 were single design choices; 15,000 steps; the Sakuga data are from an unofficial mirror (section 45).

### Section 49 FINAL result (corrected evaluation `overnight/lpips_eval2`; the invalid partial runs were rerun from scratch; full ATD-12K test, 2,000 triplets; paired CIs; published AMT-S numbers from section 29)
| Arm | PSNR | LPIPS | Chamfer | EdgeF | EdgeN | L0 / L1 / L2 PSNR |
|---|---|---|---|---|---|---|
| published AMT-S | 28.880 | 0.0725 | 10.18 | 0.8325 | 0.823 | 31.69 / 28.54 / 25.32 |
| fine-tune, base loss | 29.330 | 0.0838 | 15.91 | 0.775 | 0.695 | 32.03 / 29.00 / 25.90 |
| LPIPS x0.5 | 29.176 | 0.0640 | 9.97 | 0.829 | 0.802 | 31.91 / 28.84 / 25.71 |
| LPIPS x1, seed 0 | 29.106 | 0.0607 | 8.41 | 0.842 | 0.842 | 31.85 / 28.80 / 25.60 |
| LPIPS x1, seed 1 | 29.121 | 0.0606 | 8.28 | 0.842 | 0.837 | 31.86 / 28.79 / 25.64 |
| LPIPS x1, seed 2 | 29.114 | 0.0603 | 8.25 | 0.843 | 0.840 | 31.85 / 28.79 / 25.63 |
| LPIPS x2 | 29.017 | 0.0585 | 7.23 | 0.852 | 0.881 | 31.77 / 28.68 / 25.53 |
| LPIPS x3 | 28.932 | 0.0580 | 7.18 | 0.856 | 0.896 | 31.71 / 28.58 / 25.43 |
Against the PUBLISHED model (paired, 95% CI): x1 seed 0: PSNR +0.226 [+0.202, +0.250], LPIPS -0.0117 [-0.0125, -0.0109], Chamfer -2.29 [-2.90, -1.76]; seed 1: +0.241 [+0.218, +0.264], -0.0118, -2.34 [-2.98, -1.79]; **seed 2: +0.234 [+0.210, +0.258], -0.0121 [-0.0129, -0.0114], -2.39 [-2.99, -1.88]**; x0.5: +0.296, -0.0084, -0.47 [-0.87, -0.07]; x2: +0.137, -0.0140, -3.46; x3: +0.052 [+0.030, +0.076], -0.0145, -3.76. Seed spread of x1 test PSNR: 29.106 / 29.121 / 29.114 (standard deviation 0.008 dB).
**Against the predictions.** P1 HOLDS: in all three seeds of x1 PSNR is above the published model by at least +0.15 dB, and LPIPS and Chamfer are below it (CIs exclude zero); the seed standard deviation (0.008 dB) is far below 0.05. P2 HOLDS (monotone dose response): PSNR 29.176 / 29.106 / 29.017 / 28.932, LPIPS 0.0640 / 0.0607 / 0.0585 / 0.0580 and Chamfer 9.97 / 8.41 / 7.23 / 7.18 for x0.5 / x1 / x2 / x3. P3 narrowly missed (x0.5 PSNR cost against base 0.154 dB, limit 0.15). **Claim rule met: "fine-tuned with an LPIPS term, AMT-S is better than the published AMT-S on PSNR, LPIPS and Chamfer together" holds in three of three seeds on the ATD-12K test set** (edge F-score also above the published 0.8325 for x1, x2, x3 as a point estimate; its paired CI was not computed). Even x3 beats the published model on all three. Caveats: AMT-S only, ATD-12K only, fixed Canny thresholds, LPIPS-family overlap between the training term (VGG) and evaluation (Alex), no human judgement; the sentence is about these metrics, not about perceived quality.

### Section 53 result: slider on the LPIPS arm and frozen-module ablation (`overnight/slider_lpips.log`, `overnight/freeze_eval`; full ATD-12K test, 2,000 triplets; single seed for the freeze arms; paired CIs against the published AMT-S)
**(1) Slider between the published AMT-S and `AMT-S_lpips_m1`:** alpha 0 / 0.25 / 0.5 / 0.75 / 1: PSNR 28.880 / 28.971 / 29.035 / 29.082 / 29.106; LPIPS 0.0725 / 0.0676 / 0.0639 / 0.0614 / 0.0607; Chamfer 10.18 / 9.37 / 8.65 / 8.42 / 8.41. **S1 HOLDS** (every alpha keeps LPIPS below the published 0.0725, PSNR lies between the endpoints). **S2 REFUTED**: PSNR is monotone, no intermediate alpha exceeds the alpha = 1 endpoint (best intermediate 29.082 vs 29.106), so there is no free improvement over the plain LPIPS arm; the blend is a smooth family between the two models (alpha = 0.5 already beats the published model on all three metrics: +0.155 dB, LPIPS -0.0086, Chamfer -1.5).
**(2) Frozen modules (LPIPS x1 recipe, seed 0, 15,000 steps).**
| Arm (trainable group) | trainable parameters | PSNR | LPIPS | Chamfer | EdgeF | vs published: PSNR / LPIPS / Chamfer | share of the control's gain |
|---|---|---|---|---|---|---|---|
| control (all) | 2.99 M | 29.106 | 0.0607 | 8.41 | 0.842 | +0.226 / -0.0117 / -2.29 | 100% |
| `freeze_motion` (REST trained) | 1.36 M | 29.046 | 0.0622 | 8.57 | 0.841 | +0.166 [+0.147, +0.185] / -0.0103 / -1.98 | PSNR 74%, LPIPS 88%, Chamfer 86% |
| `freeze_rest` (MOTION trained) | 1.63 M | 28.886 | 0.0623 | 8.38 | 0.846 | +0.006 [-0.013, +0.024] / -0.0102 / -2.50 | PSNR 3%, LPIPS 87%, Chamfer 109% |
**Against the predictions.** F1 REFUTED as written: freezing the motion group keeps 88% of the LPIPS gain and 86% of the Chamfer gain (above the 80% bar) but only 74% of the PSNR gain (bar: 90%). F2 REFUTED: training only the motion group keeps 87% of the LPIPS gain and 109% of the Chamfer gain (bar: at most 60%), while it gives no PSNR gain at all (+0.006 dB, CI includes zero). **The pre-registered story ("the motion prior is already good; adaptation lives in appearance") therefore stays unproven in the stated form**; what the data show instead: pixel accuracy (PSNR) gains require training the REST group (decoders, context encoder, refinement; 74% of the gain with REST alone, 3% with MOTION alone), while the perceptual and line gains of the LPIPS term (LPIPS, Chamfer) are reached from either group, about 87% each, probably because the term sharpens the output through whichever modules are free. This agrees with the earlier SEA-RAFT result (adapting the flow estimator gave no PSNR gain) for PSNR only. Caveats: the split is approximate (decoders 1-3 also output refined flows and the blending mask), single seed for the freeze arms (the control's seed spread is 0.008 dB for PSNR), one backbone size.

## 2026-10-22 — Section 55: robustness result and follow-up batch (follow-up pre-registered before it runs)

### Section 54 result: LPIPS x1 recipe, learning rate and length (`overnight/robust_eval`, full ATD-12K test, single seed each; paired CIs against the published AMT-S)
| Arm | best validation PSNR | test PSNR | LPIPS | Chamfer | EdgeF | vs published: PSNR / LPIPS / Chamfer |
|---|---|---|---|---|---|---|
| control (lr 2e-5, 15k) | 30.76 | 29.106 | 0.0607 | 8.41 | 0.842 | +0.226 / -0.0117 / -2.29 |
| lr 1e-5, 15k | 30.740 | 29.046 | 0.0619 | 8.38 | 0.842 | +0.166 [+0.145, +0.188] / -0.0106 / -2.21 |
| lr 4e-5, 15k | 30.851 | 29.184 | 0.0596 | 8.34 | 0.842 | +0.304 [+0.274, +0.332] / -0.0128 / -2.23 |
| lr 2e-5, 30k | 30.872 | 29.188 | 0.0592 | 8.13 | 0.843 | +0.308 [+0.280, +0.338] / -0.0132 / -2.32 |
R1 HOLDS: all three variants beat the published model on PSNR, LPIPS and Chamfer with CIs excluding zero, so the sentence "the LPIPS recipe is robust to learning rate (1e-5 to 4e-5) and training length (15k to 30k steps)" can be stated. R2 HOLDS: 30k steps change test PSNR by +0.082 dB (limit 0.1) and LPIPS by -0.0015 (limit 0.003). R3 REFUTED in part: lr 1e-5 lies between published and control on PSNR and LPIPS but NOT on Chamfer (8.38, slightly better than the control); lr 4e-5 is beyond the control in LPIPS and Chamfer as predicted but its PSNR is HIGHER (29.184 vs 29.106), not lower. **The control configuration (lr 2e-5, 15k steps) was therefore not optimal: a higher learning rate or longer training is better on all three metrics.** The validation PSNR orders the settings the same way (30k > lr 4e-5 > control > lr 1e-5), so choosing the best setting by validation is consistent with the test ordering; note that these test numbers have now been seen, so any further selection must follow the validation rule below.
### Section 55 pre-registration (follow-up batch, `overnight/driver9.sh`, local GPU, three lanes)
**Arms.** `AMT-S_lpips_m1_lr4e-5_30k` (lr 4e-5, 30,000 steps, seed 0) and `AMT-S_lpips_m1_lr8e-5` (lr 8e-5, 15,000 steps); seeds 1 and 2 of the frozen-module arms `AMT-S_freeze_motion` and `AMT-S_freeze_rest` (section 53, LPIPS x1, lr 2e-5, 15,000 steps). Evaluation of all arms (and the earlier seeds) on the full test set (`overnight/followup_eval`).
**Predictions.** A1: lr 4e-5 with 30k steps is at least as good as each single change on all three metrics (test PSNR at least 29.19, LPIPS at most 0.0592, Chamfer at most 8.13) because the two effects (more movement, more steps) add. A2: lr 8e-5 shows diminishing returns: its best validation PSNR is not above that of lr 4e-5 (30.851) and its test LPIPS is not below 0.0596. **Headline-configuration rule (written now, so the test set cannot choose it):** the headline fine-tuning setting for AMT-S is the one with the highest best-validation PSNR among {control, lr 1e-5, lr 4e-5, 30k, lr 4e-5 + 30k, lr 8e-5}; its test numbers are reported together with all others in one table. B1 (frozen-module replication): "training only the motion modules gives no PSNR gain" holds if the PSNR gain of `freeze_rest` over the published model is below +0.05 dB or has a CI including zero in all three seeds; "the perceptual gains are reachable from either module group" holds if both freeze arms keep at least 75% of the control's LPIPS gain in all three seeds. Caveats: single seed for the lr and length arms (the control's seed standard deviation is 0.008 dB, so differences of +0.08 dB are well outside it); AMT-S only; module groups approximate; test numbers of the first four settings were seen before this follow-up.

### Section 52 result: ToonCrafter zero-shot vs AMT-S arms on 100 test triplets (`toon_local`, `toon_compare_per_triplet.json`; 512x320 centre-cropped region; level 0: n = 25, level 1: n = 25, level 2: n = 50; the 100 ToonCrafter generations took 185 minutes while sharing the GPU)
| Method | L0 PSNR / LPIPS / Chamfer / EdgeF | L1 | L2 |
|---|---|---|---|
| frame average | 26.36 / 0.083 / 8.03 / 0.743 | 24.36 / 0.114 / 9.11 / 0.732 | 23.01 / 0.202 / 22.35 / 0.481 |
| AMT-S published | 32.31 / 0.035 / 2.07 / 0.937 | 27.97 / 0.066 / 2.81 / 0.909 | 25.54 / 0.170 / 14.97 / 0.657 |
| AMT-S base fine-tune | 32.42 / 0.046 / 2.81 / 0.913 | 28.22 / 0.085 / 5.03 / 0.847 | 26.14 / 0.185 / 20.18 / 0.588 |
| AMT-S + LPIPS term | 32.30 / 0.036 / 2.04 / 0.937 | 28.22 / 0.062 / 2.78 / 0.907 | 25.98 / 0.146 / 13.76 / 0.670 |
| ToonCrafter frame 7 | 24.43 / 0.060 / 3.03 / 0.844 | 22.14 / 0.113 / 4.85 / 0.774 | 22.19 / 0.178 / 13.08 / 0.584 |
| ToonCrafter frame 8 | 24.28 / 0.062 / 3.10 / 0.838 | 22.14 / 0.111 / 4.71 / 0.766 | 22.56 / 0.177 / 11.75 / 0.591 |
Paired differences, AMT arm minus ToonCrafter frame 8 (95% CI): PSNR: published +8.04 [+6.75, +9.35] (L0), +5.82 [+4.74, +6.94] (L1), +2.98 [+2.03, +3.93] (L2); base fine-tune +8.15 / +6.08 / +3.57; + LPIPS +8.02 / +6.08 / +3.42 [+2.45, +4.39]. LPIPS: + LPIPS arm -0.026 / -0.049 / -0.031 [-0.055, -0.004] (lower is better for the AMT arm at every level); published and base fine-tune -0.006 / +0.008 at level 2 with CIs including zero. EdgeF: + LPIPS arm +0.099 / +0.141 / +0.078 [+0.030, +0.128]; base fine-tune at level 2 -0.004 [-0.051, +0.041]. Raw Chamfer at level 2 is lower for ToonCrafter (11.75 / 13.08) than for every AMT arm (13.76 to 20.18); no paired CI computed for Chamfer.
**Against the predictions.** TC1 PARTLY REFUTED: PSNR is lower for ToonCrafter than for all AMT arms by far more than 1 dB at levels 0 and 1 (about 8 and 6 dB, as predicted in direction), but at level 2 the gap is about 3 to 3.6 dB, not under 1 dB, and does not reverse. TC2 REFUTED: at level 2 ToonCrafter's edge F-score is not higher than the base fine-tune's (tie) and is lower than the LPIPS arm's. TC3 HOLDS: ToonCrafter's LPIPS is not better than the AMT-S + LPIPS arm at any level.
**Reading, with the main caveat.** On this protocol the AMT-S arms score better than ToonCrafter on PSNR, LPIPS and edge F-score at every level. The protocol favours pixel-aligned regression models: ToonCrafter generates a 16-frame video and its frames 7 and 8 need not coincide in time with the recorded middle frame; the very large deficit on easy triplets (24 vs 32 dB) is more consistent with timing or motion-amount mismatch than with poor image quality, and the authors argue that reconstruction metrics suit generative output poorly. Only the line distance at level 2 favours ToonCrafter (not tested for significance). No claim is made that AMT is the better interpolator for animation in general; the statement is limited to these metrics on 100 stratified triplets, one seed and untuned ToonCrafter settings (empty prompt, no sketch, frame stride 10). Visual inspection and a human judgement would be needed for perceptual claims.

## 2026-10-22 — Section 56: follow-up results (section 55) and the headline-setting replication (pre-registered before it runs)

### Section 55 result (`overnight/followup_eval`, full ATD-12K test, single seed unless stated; paired CIs against the published AMT-S)
| Arm | best validation PSNR | test PSNR | LPIPS | Chamfer | EdgeF | vs published: PSNR / LPIPS / Chamfer |
|---|---|---|---|---|---|---|
| control (lr 2e-5, 15k) | 30.808 | 29.106 | 0.0607 | 8.41 | 0.842 | +0.226 / -0.0117 / -2.29 |
| lr 4e-5, 15k | 30.851 | 29.184 | 0.0596 | 8.34 | 0.842 | +0.304 / -0.0128 / -2.23 |
| lr 2e-5, 30k | 30.872 | 29.188 | 0.0592 | 8.13 | 0.843 | +0.308 / -0.0132 / -2.32 |
| lr 8e-5, 15k | 30.906 | 29.218 | 0.0594 | 8.57 | 0.841 | +0.338 [+0.308, +0.369] / -0.0131 / -2.06 |
| **lr 4e-5, 30k** | **30.938** | **29.255** | **0.0585** | **7.70** | 0.844 | **+0.375 [+0.341, +0.412] / -0.0139 [-0.0149, -0.0130] / -2.56 [-3.20, -1.97]** |
A1 HOLDS: lr 4e-5 with 30k steps is at least as good as each single change on all three metrics (PSNR 29.255 >= 29.19, LPIPS 0.0585 <= 0.0592, Chamfer 7.70 <= 8.13). A2 REFUTED: lr 8e-5 does NOT show diminishing returns (best validation 30.906 above the 30.851 of lr 4e-5; test PSNR 29.218 above 29.184; its Chamfer is worse, 8.57 vs 8.34, and LPIPS equal within 0.0002), so the optimum learning rate is not yet bracketed. **Headline-setting rule (written before this batch): the highest best-validation PSNR among {control, lr 1e-5, lr 4e-5, 30k, lr 4e-5 + 30k, lr 8e-5} is lr 4e-5 with 30,000 steps (30.938); it is the headline setting.**
**B1 (frozen-module replication, LPIPS x1, three seeds each) HOLDS.** Training only the MOTION modules (`freeze_rest`): PSNR gain over the published model +0.006 / -0.001 / +0.009 dB (CIs include zero in all three seeds; limit +0.05), LPIPS gain -0.0102 / -0.0104 / -0.0107 (87-91% of the control's -0.0117), Chamfer -2.50 / -2.66 / -2.65. Training only the REST modules (`freeze_motion`): PSNR gain +0.166 / +0.146 / +0.151 (65-74% of the control's +0.226), LPIPS -0.0103 / -0.0104 / -0.0105 (88-90%), Chamfer -1.98 / -2.09 / -2.00. Both groups keep at least 75% of the LPIPS gain in all three seeds. Replicated statement: pixel-accuracy (PSNR) gains come from the non-motion modules (motion modules alone: no PSNR gain), while the perceptual and line gains of the LPIPS term are reached from either group. Caveats: module groups approximate (decoders 1-3 also refine flow); AMT-S only; the lr/length arms are single seed (the control's seed standard deviation is 0.008 dB for PSNR).
### Section 56 pre-registration: replicate the headline setting
`overnight/driver10.sh`: seeds 1 and 2 of lr 4e-5, 30,000 steps, LPIPS x1 (`AMT-S_head_s1`, `AMT-S_head_s2`; seed 0 is `AMT-S_lpips_m1_lr4e-5_30k`), then evaluation of base, control, and the three headline seeds (`overnight/head_eval`). **Predictions.** H1: in all three seeds the headline setting beats the published AMT-S by at least +0.30 dB PSNR, with LPIPS at most -0.012 and Chamfer at most -2.0 below it, all paired CIs excluding zero. H2: the seed standard deviation of test PSNR is at most 0.03 dB. **Claim rule:** the headline sentence ("AMT-S fine-tuned with the LPIPS term at lr 4e-5 for 30,000 steps beats the published AMT-S by at least 0.3 dB PSNR, 0.012 LPIPS and 2 Chamfer units on ATD-12K") is made only if H1 holds in all three seeds. Caveats: the setting was selected on validation PSNR but the test numbers of the neighbouring settings were already seen; AMT-S only; ATD-12K only; fixed Canny thresholds; no human judgement.

### Section 47 result: day-1 seed study on the rented A100 (`logs/eval_day1.log` on the machine; base loss, 15,000 steps, batch 8, lr 2e-5; full ATD-12K test; Python 3.12, torch 2.11.0+cu128)
| Model | test PSNR (seeds 0 / 1 / 2) | mean (std) | LPIPS | Chamfer | EdgeF | gain over the published model |
|---|---|---|---|---|---|---|
| AMT-S published | 28.880 | - | 0.0725 | 10.20 | 0.832 | - |
| AMT-S fine-tuned | 29.305 / 29.294 / 29.317 | 29.305 (0.012) | 0.0842-0.0849 | 15.7-16.4 | 0.772-0.774 | +0.425 |
| AMT-L published | 28.949 | - | 0.0720 | 10.65 | 0.836 | - |
| AMT-L fine-tuned | 29.439 / 29.444 / 29.454 | 29.446 (0.008) | 0.0830-0.0842 | 16.2-16.3 | 0.774-0.776 | +0.497 |
| AMT-G published | 29.066 | - | 0.0716 | 11.00 | 0.835 | - |
| AMT-G fine-tuned | 29.536 / 29.541 / 29.533 | 29.537 (0.004) | 0.0860-0.0869 | 17.7-18.0 | 0.766-0.768 | +0.471 |
Consistency check of the rented stack: remote AMT-S seed 0 (29.305) against the local `AMT-S_atd` (29.330): 0.025 dB apart, within about two seed standard deviations of the combined spread.
**Against the predictions (section 47).** R1 HOLDS: every fine-tune beats its published model by +0.2 to +0.6 dB (+0.43, +0.50, +0.47). R2 REFUTED: the PSNR gain does NOT shrink with backbone size (S +0.425, L +0.497, G +0.471). R3 HOLDS: seed standard deviations 0.004-0.012 dB (limit 0.05). R4 HOLDS: the fine-tuned AMT-G is the best base-loss model (29.537 dB; previous best 29.36). R5 HOLDS: for all three sizes the base-loss fine-tune worsens LPIPS (+0.012 to +0.015) and Chamfer (+5.5 to +6.7) and lowers EdgeF relative to the published model, as already seen for AMT-S in section 30. Level-2 PSNR: S 25.86 / L 26.00 / G 26.16 (published 25.32 / 25.34 / 25.48). The LPIPS-term runs for AMT-L and AMT-G (section 51) are still running.

### Section 56 result: headline setting replicated (`overnight/head_eval`, full ATD-12K test; lr 4e-5, 30,000 steps, LPIPS x1; paired CIs against the published AMT-S)
| Seed | test PSNR | LPIPS | Chamfer | EdgeF | L0 / L1 / L2 PSNR | vs published: PSNR / LPIPS / Chamfer |
|---|---|---|---|---|---|---|
| 0 | 29.255 | 0.0585 | 7.70 | 0.844 | 31.90 / 28.92 / 25.91 | +0.375 [+0.340, +0.412] / -0.0139 [-0.0149, -0.0130] / -2.55 [-3.21, -1.98] |
| 1 | 29.274 | 0.0584 | 8.18 | 0.842 | 31.90 / 28.93 / 25.97 | +0.394 [+0.360, +0.429] / -0.0140 [-0.0150, -0.0131] / -2.27 [-2.85, -1.76] |
| 2 | 29.235 | 0.0582 | 8.31 | 0.843 | 31.87 / 28.90 / 25.90 | +0.356 [+0.322, +0.390] / -0.0143 [-0.0153, -0.0133] / -2.24 [-2.83, -1.70] |
(Published AMT-S: 28.880 / 0.0725 / 10.18 / 0.8325; plain base-loss fine-tune: 29.330 / 0.0838 / 15.90 / 0.775.) **H1 HOLDS** (all three seeds: PSNR at least +0.30, LPIPS at most -0.012, Chamfer at most -2.0 below the published model, CIs excluding zero) and **H2 HOLDS** (seed standard deviation of test PSNR 0.019 dB, limit 0.03). **Claim rule met: AMT-S fine-tuned with the LPIPS term at lr 4e-5 for 30,000 steps beats the published AMT-S by about +0.36 to +0.39 dB PSNR, -0.014 LPIPS and -2.2 to -2.6 Chamfer units on the ATD-12K test set, in three of three seeds.** Compared with the plain fine-tune (29.330) PSNR is 0.06-0.10 dB lower but LPIPS and line distance are far better. Caveats: AMT-S; ATD-12K; fixed Canny thresholds; LPIPS-family overlap between training (VGG) and evaluation (Alex); the setting was selected on validation PSNR but test numbers of neighbouring settings had been seen; no human judgement.
### Section 51 result: LPIPS term on AMT-L and AMT-G (rented A100, `eval_day2` copied to `remote_results/`; lr 2e-5, 15,000 steps, LPIPS x1, seeds 0 and 1; paired against the published model of the same size, same run)
| Model | test PSNR (seed 0 / 1) | LPIPS | Chamfer | EdgeF | vs published: PSNR / LPIPS / Chamfer / EdgeF |
|---|---|---|---|---|---|
| AMT-L published | 28.949 | 0.0720 | 10.65 | 0.836 | - |
| AMT-L + LPIPS | 29.258 / 29.267 | 0.0593 / 0.0598 | 8.63 / 8.95 | 0.842 / 0.841 | +0.309 [+0.282, +0.338] / -0.0127 / -2.17 [-2.74, -1.62] / +0.006 ; seed 1: +0.318 / -0.0122 / -1.77 [-2.39, -1.17] / +0.006 |
| AMT-G published | 29.066 | 0.0716 | 11.00 | 0.835 | - |
| AMT-G + LPIPS | 29.412 / 29.405 | 0.0583 / 0.0583 | 9.17 / 9.17 | 0.840 / 0.840 | +0.346 [+0.316, +0.377] / -0.0133 / -2.20 [-2.83, -1.60] / +0.005 ; seed 1: +0.339 / -0.0133 / -2.15 / +0.005 |
Base-loss fine-tunes of the same machine for contrast: AMT-L +0.489 PSNR / LPIPS +0.0122 / Chamfer +7.02 / EdgeF -0.062 (worse than published on all but PSNR); AMT-G +0.469 / +0.0144 / +7.35 / -0.068.
**Against the predictions.** T1 HOLDS: for both sizes and both seeds the LPIPS fine-tune beats the published model on PSNR (at least +0.05), LPIPS and Chamfer together, with CIs excluding zero (edge F-score also higher). T2 REFUTED: the PSNR gain over the published model does not shrink with backbone size; with the same recipe it is about +0.23 (S), +0.31 (L), +0.34 (G). T3 HOLDS: seed differences 0.009 (L) and 0.007 (G) dB. T4 HOLDS: base-loss fine-tunes of L and G worsen LPIPS and Chamfer relative to the published models, as for S. **Claim rule met: "the LPIPS recipe transfers across backbone sizes (AMT-S, AMT-L, AMT-G) on the ATD-12K test set" holds in all tested seeds.** No per-size tuning (lr 2e-5, 15k steps for L and G; the S headline setting is lr 4e-5, 30k). Best absolute model so far on the combined view: AMT-G + LPIPS (29.41 dB, LPIPS 0.0583, Chamfer 9.17, untuned) and AMT-S + LPIPS at the headline setting (29.26 dB, LPIPS 0.0585, Chamfer 7.70). Caveats: two seeds for L and G; ATD-12K only; fixed Canny thresholds; no human judgement; different machine and software stack from the local S runs (consistency check in section 47).

## 2026-10-22 — Section 57: day-3 jobs on the rented A100 (pre-registered before running)

After the day-2 queue the machine was idle (about 1.62 USD/hour; user rule: it is not stopped without the user's say). Finished checkpoints, configs and logs were first copied to `CSC490/remote_results` (876 MB). `deploy/run_day3.sh` (tmux session `day3`): AMT-L and AMT-G with the validation-chosen AMT-S setting (LPIPS x1, lr 4e-5, 30,000 steps, seed 0, `AMT-L_head_s0`, `AMT-G_head_s0`) and a third seed of the day-2 LPIPS runs (lr 2e-5, 15,000 steps, seed 2: `AMT-L_lpips_s2`, `AMT-G_lpips_s2`); four jobs in parallel, then one evaluation (`logs/eval_day3`) of published, LPIPS seeds 0-2 and head seed 0 for both sizes. Estimated about 4 hours.
**Predictions.** D1: for both L and G the head setting beats the lr 2e-5 / 15k LPIPS arm (seed 0 and 1 mean) on all three metrics: test PSNR higher by at least 0.05 dB, LPIPS lower by at least 0.001, Chamfer lower (for AMT-S the same change gave +0.15 dB, -0.0022 and -0.7). D2: the third seeds fall within 0.03 dB of seeds 0 and 1 and satisfy the day-2 claim (better than the published model on PSNR, LPIPS and Chamfer, CIs excluding zero) for both sizes, so that the transfer claim rests on three seeds. **Claim rules:** "the setting chosen on validation for AMT-S transfers to AMT-L and AMT-G without retuning" is stated only if D1 holds for both sizes; the three-seed transfer statement only if D2 holds for both. Caveats: head setting is single-seed for L and G; no per-size tuning; ATD-12K only; fixed Canny thresholds; no human judgement.

## 2026-10-22 — Section 58: large-motion failures — adaptive input scale for AMT (training-free; pre-registered before the full run; a 1-triplet check only that scale 0.5 runs)

**Why.** Section 50 showed that re-weighting or adding training data does not repair large-motion (level-2, Alice-type) failures. A known inference-time lever for large displacements is AMT's `scale_factor` (inputs are resized, flows and mask are resized back; scale 0.5 halves the pixel displacement seen by the correlation search at the price of detail). Only 1.0 and 0.5 are usable on 960x540 frames (0.75 and 0.25 give a shape error, checked). Literature note: scale factors for large or high-resolution motion are a documented AMT usage option (not claimed as new); the question here is whether an ADAPTIVE choice by motion size, fitted on validation data, helps animation.
**Design (`scripts/diagnostics/scale_probe.py`).** Models: the published AMT-S and the headline fine-tune (`AMT-S_lpips_m1_lr4e-5_30k`). Settings: scale 1.0, scale 0.5, and a POLICY: scale 0.5 if the motion proxy (section 50; mean absolute gray difference of the two inputs) is at least tau. tau is chosen from a grid {4, 6, 8, 10, 12, 15, 20, 30, never} on the 500 validation triplets (held-out training folders) to maximise validation PSNR and then applied unchanged to the 2,000 test triplets. Metrics: PSNR, LPIPS(Alex), Chamfer, EdgeF, per level and on the hard slice (the 200 test triplets with the lowest PSNR of the independent model B_atd_frozen); paired bootstrap CIs against scale 1.0.
**Predictions.** SP1: scale 0.5 raises level-2 PSNR (by +0.2 to +0.6 dB) and the hard-slice PSNR for both models, and lowers level-0 PSNR (by 0.2 to 0.5 dB) because detail is lost. SP2: the validation-chosen policy gives a test gain over scale 1.0 on level 2 of at least +0.15 dB and on all triplets of at least +0.03 dB, with level-0 change no worse than -0.05 dB. **Claim rule:** the policy "helps large motion" only if the overall PSNR gain CI excludes zero, the level-2 gain is at least +0.15 dB with a CI excluding zero, level-0 PSNR changes by at most -0.05 dB, and LPIPS and Chamfer stay within 0.002 and 0.5 of scale 1.0. Caveats: AMT-S only; the proxy is only moderately tied to the annotated level (Spearman 0.54); tau is a single validation fit; fixed Canny thresholds; no human judgement.

### Section 58 result: adaptive input scale for large motion (`diag_scaleprobe/log.txt`; AMT-S; validation 500 triplets for the policy, test 2,000 triplets; paired CIs against scale 1.0) — A REAL EFFECT ON LARGE MOTION
| Model, setting | PSNR | LPIPS | Chamfer | EdgeF | L0 / L1 / L2 PSNR | hard-slice PSNR |
|---|---|---|---|---|---|---|
| published, scale 1.0 | 28.880 | 0.0725 | 10.18 | 0.832 | 31.69 / 28.54 / 25.32 | 20.33 |
| published, scale 0.5 | 29.381 | 0.0720 | 10.67 | 0.812 | 31.72 / 29.01 / 26.51 | 21.30 |
| published, policy (tau = 4, 86% of test triplets at scale 0.5) | 29.371 | 0.0706 | 10.34 | 0.818 | 31.72 / 28.98 / 26.50 | 21.30 |
| headline fine-tune (lr 4e-5, 30k), scale 1.0 | 29.255 | 0.0585 | 7.70 | 0.844 | 31.90 / 28.92 / 25.91 | 20.84 |
| headline fine-tune, scale 0.5 | 29.577 | 0.0610 | 9.85 | 0.816 | 31.83 / 29.22 / 26.81 | 21.60 |
| headline fine-tune, policy (tau = 4) | 29.581 | 0.0598 | 9.31 | 0.823 | 31.85 / 29.21 / 26.81 | 21.60 |
Paired differences against scale 1.0: published, policy: overall +0.491 [+0.433, +0.551], level 0 +0.033 [-0.016, +0.077], **level 2 +1.183 [+1.050, +1.327]**, **hard slice +0.967 [+0.818, +1.130]**, LPIPS -0.0019, Chamfer +0.50. Headline fine-tune, policy: overall +0.326 [+0.279, +0.376], level 0 -0.054 [-0.094, -0.017], **level 2 +0.901 [+0.779, +1.029]**, **hard slice +0.752 [+0.591, +0.922]**, LPIPS +0.0012, Chamfer +1.34. (The validation-chosen tau was 4, the smallest value of the grid, because the rule maximised PSNR only; so the policy applies scale 0.5 to 86% of triplets.)
**Against the predictions.** SP1: direction right, magnitude and level-0 wrong: scale 0.5 raises level-2 PSNR by +1.19 (published) and +0.90 dB (fine-tune), three times the predicted +0.2 to +0.6, and the hard slice by +0.97 and +0.75; but it does NOT cost level-0 PSNR as predicted (+0.035 and -0.072 dB, not -0.2 to -0.5). SP2: gains far above the thresholds (overall at least +0.03, level 2 at least +0.15). **Claim rule, applied strictly:** met for the published model (level-0 change +0.033 >= -0.05; LPIPS -0.0019 within 0.002; Chamfer +0.50 at the 0.5 limit), NOT met for the headline fine-tune (level-0 change -0.054 below -0.05 by 0.004 dB; Chamfer +1.34 above 0.5), because the line distance worsens (0.5 scale blurs lines: EdgeF 0.844 -> 0.823). **Reading.** This is the first lever that clearly helps the large-motion (Alice-type) triplets: +0.9 to +1.2 dB at level 2 and +0.75 to +0.97 dB on the hard slice, training-free, which is far more than any training change (section 50: +0.04 to +0.07 dB). The mechanism is consistent with the correlation search range of AMT being too small for the full 960x540 resolution (the published models were trained on 448x256 video): halving the input halves the displacement in pixels. It is a PSNR-versus-line-sharpness trade-off, and the PSNR-only tau rule picked the most aggressive policy. Not new as a technique (documented AMT option); the contribution is the measurement on animation, the validation-fitted policy and the trade-off analysis. Caveats: AMT-S only; one proxy; validation-chosen tau at the grid boundary (the grid should extend below 4 and the rule should include a line-distance constraint, see section 59); fixed Canny thresholds; no human judgement.

## 2026-10-22 — Section 59: input scale for large motion, line-distance-constrained policy and the larger backbones (pre-registered before the run)

**Why.** Section 58 found a large effect (level 2: +0.90 to +1.19 dB, hard slice +0.75 to +0.97 dB) but the PSNR-only validation rule chose the most aggressive policy (tau 4, 86% of triplets at scale 0.5), which worsened line distance (+0.50 for the published model, +1.34 for the fine-tune) and level-0 PSNR by 0.054 dB for the fine-tune. `scripts/diagnostics/scale_probe2.py`: tau grid extended downward {0, 2, 4, 6, 8, 10, 12, 15, 20, 30, never}; two validation-only rules: (a) maximise validation PSNR (as before), (b) maximise validation PSNR subject to the validation Chamfer of the policy exceeding that of scale 1.0 by at most 0.3 (rule written now, before seeing results); both applied unchanged to the test set. Models: AMT-S published and headline fine-tune (rerun with the new grid), AMT-L and AMT-G published and their LPIPS fine-tunes (`AMT-L_lpips_s0`, `AMT-G_lpips_s0`, lr 2e-5, 15k, copied to `remote_results/runs`). Metrics and slices as in section 58 (PSNR, LPIPS, Chamfer, EdgeF; levels; hard slice; paired CIs against scale 1.0).
**Predictions.** K1: for the headline AMT-S fine-tune the constrained policy (b) keeps a level-2 gain of at least +0.5 dB and a hard-slice gain of at least +0.4 dB, with Chamfer within +0.3 of scale 1.0 on the test set and level-0 PSNR change no worse than -0.05 dB. K2: the effect exists for AMT-L and AMT-G too (level-2 gain of at least +0.5 dB under rule (b) for both published models and both fine-tunes), because it comes from the search range versus image resolution, not from the model size. K3: rule (b) selects a larger tau (fewer triplets at scale 0.5) than rule (a). **Claim rule:** the sentence "an adaptive input scale chosen on validation data improves large-motion triplets across AMT-S, AMT-L and AMT-G without hurting easy triplets or line distance" is stated only if K1 holds for the headline AMT-S and K2 for all six models. Caveats: single seed (checkpoint) per model; no re-training at the reduced scale; the proxy ties only moderately to the annotated level; fixed Canny thresholds; no human judgement.

## 2026-10-22 — Section 60: a metric we did not train on (DISTS) and a second dataset (pre-registered before the run)

**Why.** Weaknesses of our headline (sections 49, 56): the training term is LPIPS (VGG) and the evaluation LPIPS (AlexNet), so the perceptual gain could be partly metric-specific; and every number is from the ATD-12K test set. `scripts/diagnostics/eval_models.py` (DISTS from the `DISTS_pytorch` package, installed into the project environment; smoke test on 12 triplets only, not evidence) evaluates, for AMT-S, AMT-L and AMT-G, the published model, the plain fine-tune and the LPIPS-term fine-tunes (S: `lpips_m1`, headline seeds 0-2; L and G: LPIPS seeds 0 and 1 from the rented machine) on (a) the 2,000 ATD-12K test triplets and (b) the 1,009 Sakuga TEST triplets (held-out source videos of the unofficial mirror, section 46; none of these models was trained on Sakuga data; 480p compressed web video, three consecutive distinct drawings, much larger motion). Metrics: PSNR, LPIPS(Alex), DISTS, Chamfer, EdgeF, EdgeN; paired bootstrap CIs against the published model of the same size. Runs after the scale probes (`overnight/driver12.sh`, outputs `diag_eval2`).
**Predictions.** E1: on the ATD-12K test set the LPIPS-term fine-tunes are better than the published model on DISTS (lower, CIs excluding zero) for all three sizes, so the perceptual gain is not specific to LPIPS; the plain fine-tunes are not better than the published models on DISTS (worse or equal), as for LPIPS. E2 (generalisation to another source): on the Sakuga test triplets the LPIPS-term fine-tunes beat the published model on PSNR, LPIPS, DISTS and Chamfer for all three sizes (smaller or equal gains than on ATD-12K); the plain fine-tunes may gain PSNR but not the perceptual metrics. **Claim rules:** "the gain is not an LPIPS-specific artifact" is stated only if E1 holds for all three sizes; "the gain transfers to held-out Sakuga videos" only if E2 holds for PSNR, LPIPS and DISTS for all three sizes. Caveats: Sakuga test triplets come from a third-party mirror (provenance, section 45) and have different resolution and motion; no model was tuned for them; fixed Canny thresholds; the checkpoints are single trainings (seeds as listed); no human judgement.

## 2026-10-22 — Section 62: adversarial (PatchGAN) term against blur (pre-registered before the run)

**Motivation (user observation, with a screenshot).** In large-motion regions (e.g. test triplet `Japan_v2_1_003839_s2`, level 2, a fast-moving hand; PSNR 15.98 published, 16.62 plain fine-tune, 16.53 headline) every model smears the moving part; a regression model trained on pixel and perceptual losses outputs the AVERAGE of the plausible positions, which is blur. The LPIPS term sharpens on average (section 49) but cannot create detail the model is unsure about. An adversarial cost (listed in the course project ideas: "use an adversarial cost") rewards sharp, realistic-looking output even if the position is slightly off; the usual price is lower PSNR and possible hallucinated detail.
**Design.** `scripts/finetune_amt_gan.py` (a copy of `finetune_amt.py` with `--adv W` and `--d_lr`): the generator loss gets the term W x (-D(prediction)) (hinge-loss generator side); D is a spectral-norm PatchGAN (5 conv layers) on RGB crops, Adam lr 1e-4 (betas 0.5, 0.999), trained each step with the hinge loss (real = ground-truth middle frame, fake = detached prediction). Everything else as the headline setting: AMT-S, Charbonnier + ternary + LPIPS x1 (weight by the usual step-0 calibration), lr 4e-5, 30,000 steps, batch 8, seed 0, `last.pth`. Arms: `AMT-S_gan_a001` (W = 0.01) and `AMT-S_gan_a003` (W = 0.03) on the rented machine (`deploy/run_day4.sh`, starts after the day-3 queue). Smoke test (200 steps, local): runs, discriminator loss 1.99 at step 200 (near the hinge starting value 2), no errors; not evidence. Evaluation afterwards (locally, checkpoints pulled back): PSNR, LPIPS, DISTS, Chamfer, EdgeF, EdgeN on the ATD-12K test set (`eval_models.py`), paired against the headline fine-tune; later the human rating page with the new pairs.
**Predictions.** G1: both adversarial arms lower LPIPS(Alex), DISTS and Chamfer below the headline fine-tune (LPIPS at most 0.0575, Chamfer at most 7.7) and raise the edge-count ratio EdgeN towards 1 (at least 0.85 vs 0.835), while test PSNR falls by 0.1 to 0.4 dB below the headline's 29.255. G2: the larger weight (0.03) gives the stronger effect on LPIPS/DISTS/Chamfer and the larger PSNR loss. G3: training is stable (no NaN, discriminator loss stays between 0.5 and 2.5 on average, test PSNR within 1 dB of the headline). **Claim rule:** "the adversarial term makes the output sharper" is stated only if DISTS and EdgeF improve over the headline fine-tune with paired CIs excluding zero AND the human rating (if collected) does not contradict it; "better" is not claimed on PSNR. Caveats: single seed; two weights only; a hallucinated detail would still score well on LPIPS/DISTS-type metrics, so the human check and visual inspection are required; AMT-S only; fixed Canny thresholds.

### Section 59 result: adaptive input scale with a line-distance constraint, three backbone sizes (`diag_scaleprobe2/log_{S,L,G}.txt`; full ATD-12K test; validation-only tau; paired CIs against scale 1.0 of the same model)
Policy (b) = scale 0.5 for triplets whose motion proxy is at least tau, tau chosen on the 500 validation triplets to maximise PSNR subject to validation Chamfer at most +0.3 above scale 1.0 (rule written before the run).
| Model | tau (a) / (b) | share at 0.5 (b) | PSNR scale 1.0 -> policy (b) | LPIPS | Chamfer | level 2 PSNR | gains of (b): overall / L0 / L2 / hard slice | Chamfer change |
|---|---|---|---|---|---|---|---|---|
| S published | 4 / 4 | 86% | 28.880 -> 29.371 | 0.0725 -> 0.0706 | 10.17 -> 10.34 | 25.32 -> 26.50 | +0.491 / +0.033 / +1.183 / +0.967 | +0.50 |
| S headline fine-tune | 4 / 8 | 45% | 29.255 -> 29.525 | 0.0585 -> 0.0568 | 7.70 -> 8.20 | 25.91 -> 26.69 | +0.270 [+0.224, +0.316] / -0.022 [-0.048, +0.001] / +0.784 [+0.668, +0.909] / +0.732 [+0.587, +0.892] | +0.36 |
| L published | 2 / 4 | 86% | 28.949 -> 29.542 | 0.0720 -> 0.0709 | 10.64 -> 11.09 | 25.34 -> 26.69 | +0.593 / +0.076 / +1.354 / +1.049 | +0.70 |
| L + LPIPS (lr 2e-5, 15k, seed 0) | 4 / 12 | 22% | 29.258 -> 29.509 | 0.0593 -> 0.0570 | 8.65 -> 8.59 | 25.75 -> 26.54 | +0.251 / +0.002 / +0.791 / +0.944 | +0.01 |
| G published | 4 / 4 | 86% | 29.066 -> 29.559 | 0.0716 -> 0.0668 | 11.00 -> 10.70 | 25.48 -> 26.79 | +0.493 / +0.019 / +1.310 / +0.989 | -0.52 |
| G + LPIPS (lr 2e-5, 15k, seed 0) | 6 / 6 | 66% | 29.412 -> 29.794 | 0.0583 -> 0.0555 | 9.26 -> 9.03 | 26.01 -> 27.08 | +0.381 / -0.001 / +1.073 / +0.934 | -0.10 |
Always-0.5 for comparison: level-2 gains +1.19 / +0.90 (S pub / S head), +1.36 / +1.29 (L), +1.32 / +1.13 (G); hard slice +0.97 / +0.75, +1.05 / +1.07, +0.99 / +0.94; but Chamfer worsens (up to +2.9).
**Against the predictions.** K1 NARROWLY MISSED: for the headline AMT-S, rule (b) keeps a level-2 gain of +0.78 dB (limit +0.5) and a hard-slice gain of +0.73 dB (limit +0.4), level-0 change -0.022 (limit -0.05), but the test Chamfer change is +0.36 (limit +0.3; the validation constraint held at 0.3, the test value is 0.06 higher). K2 HOLDS: the level-2 gain is at least +0.78 dB for all six models (+0.78 to +1.35), hard-slice gain +0.73 to +1.05 dB, all CIs excluding zero. K3 holds only weakly: rule (b) never chooses a smaller tau than rule (a) and a larger one for three of six models (S head 8 vs 4, L published 4 vs 2, L + LPIPS 12 vs 4), equal for the other three. **Claim rule (all-in-one sentence) is NOT fully met because of K1's Chamfer clause; the supportable statements are:** (i) running AMT on half-size inputs for triplets with large motion raises level-2 PSNR by +0.8 to +1.35 dB and the hardest-200 slice by +0.7 to +1.05 dB for all three published sizes and their LPIPS fine-tunes (training-free; CIs exclude zero); (ii) with the validation rule that limits the line-distance cost, easy-triplet PSNR changes by at most 0.08 dB and the line distance by -0.5 to +0.7 (+0.36 for the headline S); LPIPS improves for the fine-tuned models (-0.0018, -0.0024, -0.0028). Best absolute operating points so far: AMT-G + LPIPS with the policy: 29.794 dB, LPIPS 0.0555, Chamfer 9.03 (published AMT-G: 29.066 / 0.0716 / 11.00); AMT-S headline + policy (b): 29.525 / 0.0568 / 8.20. Note that the training-free policy on the PUBLISHED AMT-S (29.37 dB) already matches the PSNR of the plain fine-tune (29.33). Caveats: one checkpoint per model (L, G: lr 2e-5, 15k seed 0); not a new technique (a documented AMT option; the contribution is the measurement on animation, the validation-fitted policy and the line-distance trade-off); proxy ties only moderately to the annotated level; fixed Canny thresholds; no human judgement.

## 2026-10-22 — Section 61: first human check (pilot, ONE rater; analysis plan stated in the page-builder docstring and `scripts/human_check/analyze_ratings.py`, no numeric predictions written beforehand)

**Setup.** `scripts/human_check/make_rating_page.py` built a local blind rating page (60 seeded-random ATD-12K test triplets, crops of 192x108 px around the annotated motion region shown 3x enlarged next to the real middle frame; 40 pairs "ours (the headline fine-tune, AMT-S lr 4e-5, 30k steps, without the half-size policy) vs published AMT-S", 20 pairs "ours vs the plain fine-tune", 4 catch pairs real frame vs blurred copy; 30 pairs per rater, left/right randomised per rater, model identities hidden). The user completed it once (alias `anon`, 30 answers, file `ratings_anon.json`, stored in `CSC490/human_check/ratings`). She is a member of the project team (knows the project, not the model labels); the page hides which image is which.
**Result (`analyze_ratings.py`).** Catch trials: 4 of 4 correct (real frame chosen over the blurred copy). Ours vs published (n = 20 answers): ours preferred 12, published preferred 6, no difference 2, i.e. 65% preference with ties as half (95% Wilson interval 43% to 82%). Ours vs plain fine-tune (n = 6 answers): ours preferred 5, plain 1 (83%, interval 44% to 97%). Left image chosen in 57% of answers; median 4.4 s per answer (many answers 2-3 s; low attention is possible on the near-identical pairs).
**Reading, with limits.** The direction agrees with the metrics (ours preferred more often than published, and more often than the plain fine-tune), but with one rater and 20 comparable pairs the intervals include 50%: this is a pilot, NOT evidence that people prefer our output. Inspecting four triplets where the rater preferred the published model (`Disney_v4_20_039248_s1`, `Disney_v4_22_025235_s2`, `Disney_v4_20_031488_s1`, `Japan_v2_1_091863_s3`): two show visible smears or wisps at moving edges in OUR output that the published output does not have (the LPIPS-trained model sometimes produces smear-like texture at motion boundaries), and two are nearly identical crops (a tie in practice). So the metrics (PSNR, LPIPS, DISTS-type scores average over the whole crop) can improve while a human sees a localised artifact at fast-moving edges. Next: more raters (8-10, e.g. the practice-poster session), a second page version using the current best configuration (LPIPS fine-tune plus the half-size policy for large motion, and the adversarial arms when they finish), and per-pair analysis against the metric differences. Caveats: one rater, who is a team member; 30 answers; no pre-registered numeric predictions for this pilot; crops centred on the annotated motion region (where artifacts are most likely).
**Rater's own report on the pilot (added the same day).** The rater (the user) states that she saw little or no difference in most pairs and noticed a difference mainly when one prediction was clearly wrong and blurry; only 2 of her 30 answers were "no difference", so most near-identical pairs were forced A/B guesses. Consequence: the 65% preference above is mostly guesswork on near-ties and is NOT interpretable as a preference; the useful information is qualitative (typical triplets look alike; visible differences concentrate on hard, large-motion cases). Design changes for the next version: sample the pairs where the metrics predict a visible difference (largest DISTS and LPIPS gap between the two models, large-motion triplets) in addition to a small random subset; say explicitly that "no difference" is a normal answer; about 20 pairs per rater; report the two groups separately.

**Execution note for section 62 (22 Oct, 10:29 local).** The two adversarial arms (AMT-S, LPIPS recipe, seed 0, weights 0.01 and 0.03, otherwise identical to the headline) were moved from the rented machine's day-4 queue to the local GPU (`overnight/driver13.sh`, about 4 steps/s each, about 2 h) because the local GPU was free; the waiting day-4 session on the rented machine was removed (`deploy/cancel_day4.sh`). The predictions and the claim rule above are unchanged. Early check: the discriminator loss starts near 2.0 (as expected for hinge loss at chance level).

## 2026-10-22 — Section 63: three more loss arms on AMT-S (pre-registered before the runs; run after the section 62 arms)

**Question.** Does anything beat the headline fine-tune (AMT-S, LPIPS-VGG x1, lr 4e-5, 30,000 steps, seed 0; test PSNR 29.255, LPIPS 0.0584, Chamfer 8.06) on the perceptual and line metrics, and does it matter which perceptual term is used? One change per arm relative to the headline, same seed, same schedule, weights calibrated at step 0 as before. Script: `scripts/finetune_amt_gan2.py` (a copy of the section 62 script with two added loss options, so running jobs are untouched).

**Arms.**
- **D1 `AMT-S_dists`**: `--loss dists`, DISTS (VGG-based structure/texture metric) replaces LPIPS-VGG as the perceptual term. Caveat decided in advance: DISTS is also one of our evaluation metrics, so a DISTS improvement here is NOT independent evidence; for this arm the independent checks are LPIPS(Alex), Chamfer, EdgeF and the human/visual check.
- **E1 `AMT-S_lpips_edge`**: `--loss lpips_edge`, the perceptual term is 0.5 x LPIPS-VGG + 0.5 x Sobel edge L1 (total term calibrated to the same size as the headline's LPIPS term).
- **A3 `AMT-S_gan_a010`**: the section 62 adversarial arm with weight 0.1 (ten times the weaker arm), LPIPS term kept.

**Predictions.** (P1) D1: DISTS on the test set at most 0.0460 (headline about 0.0488) but LPIPS(Alex) no better than the headline (within +-0.002), i.e. the gain mostly stays inside the trained-on metric. (P2) E1: Chamfer at most 7.7 and EdgeF at least 0.845 (headline Chamfer 8.37 for lpips_m1 / 8.06 for the best setting), PSNR within 0.15 dB of the headline; LPIPS and DISTS within +-0.002 / +-0.002. (P3) A3: sharper than the section 62 arms (EdgeN higher) with PSNR 0.3 to 1.0 dB below the headline; the risk is instability (discriminator loss collapsing below 0.3 or above 3, visible texture artefacts), which would be reported as a negative result.

**Decision rules.** An arm is called "better than the headline" only if the paired bootstrap CI of the difference excludes zero on DISTS (E1, A3) or on LPIPS(Alex) (D1) AND Chamfer/EdgeF do not get worse AND PSNR loses at most 0.15 dB. Otherwise the headline stays. Everything is single-seed, so a result that passes is a candidate to replicate with seeds 1 and 2, not a claim. All arms are evaluated with `eval_models.py` on the ATD-12K test set and the Sakuga test triplets, plus the 200-triplet hard slice and a visual check of the hard triplets (`Japan_v2_1_003839_s2`, `Disney_v4_20_044383_s2`).

### Section 60 result: DISTS and the Sakuga second dataset (`diag_eval2/log_{atd,sakuga}_{S,L,G}.txt`; ATD-12K test 2,000 triplets, Sakuga test 1,009 triplets; paired bootstrap CIs against the published model of the same size)
**E1 (DISTS, ATD-12K): holds for all three sizes.** The LPIPS-term fine-tunes lower DISTS with CIs far from zero (AMT-G: -0.0181 [-0.0190, -0.0174]; S headline seeds 0.0464 to 0.0470 vs published 0.0656; L 0.0472 vs 0.0654), and the plain fine-tunes raise it (S +0.014, G +0.017, worse than published) with Chamfer up (+7 to +11) and edge-count ratio down (EdgeN 0.68 to 0.70 vs 0.82). So the perceptual gain is not specific to the trained-on LPIPS term, and plain fine-tuning blurs (fewer edges, higher line distance).
**E2 (Sakuga, other source): partly holds.** Perceptual and line metrics: all LPIPS-term models beat published on LPIPS (-0.026 to -0.035), DISTS (-0.031 to -0.037) and Chamfer (S: 25.9 to 20.4-21.6; L 25.8 to 20.3-21.7; G 28.8 to 21.0-23.3), CIs excluding zero, EdgeF up, for all three sizes. PSNR: NOT beaten reliably. AMT-S: lpips_m1 -0.038 [-0.072, -0.001], head seeds +0.017 [-0.019, +0.058], +0.049 [+0.011, +0.089], -0.002 [-0.042, +0.040], i.e. PSNR is roughly unchanged on Sakuga; the plain fine-tune gains +0.14 dB. By the claim rule written in advance, "transfers to held-out Sakuga videos" holds for LPIPS, DISTS and line distance but NOT for PSNR, so the claim is stated that way: perceptual and line-structure gains transfer, PSNR gain does not (neutral). Caveats as pre-registered (third-party mirror, Sakuga frames are web video at 480p, models selected on ATD-12K validation only).

### Section 62 result: adversarial arms (`diag_eval3/log_{atd,sakuga}_S.txt`, `diag_eval3/paired_vs_head.py`; AMT-S, seed 0; ATD-12K test 2,000 triplets, Sakuga test 1,009)
| model | PSNR | LPIPS | DISTS | Chamfer | EdgeF | EdgeN |
|---|---|---|---|---|---|---|
| published | 28.880 | 0.0725 | 0.0656 | 10.18 | 0.8325 | 0.823 |
| headline (LPIPS, adv 0) | 29.255 | 0.0585 | 0.0469 | 7.70 | 0.8438 | 0.835 |
| adv 0.01 | 29.076 | 0.0555 | 0.0442 | 6.99 | 0.8563 | 0.888 |
| adv 0.03 | 28.910 | 0.0547 | 0.0424 | 6.24 | 0.8601 | 0.939 |

Paired against the HEADLINE (95% bootstrap CI), ATD-12K: adv 0.01 PSNR -0.179 [-0.196, -0.161], LPIPS -0.0031, DISTS -0.0027 [-0.0028, -0.0025], Chamfer -1.22 [-1.55, -0.94], EdgeF +0.0125 [+0.0112, +0.0140]; adv 0.03 PSNR -0.345 [-0.365, -0.325], LPIPS -0.0038, DISTS -0.0045 [-0.0048, -0.0042], Chamfer -2.14 [-2.63, -1.72], EdgeF +0.0163 [+0.0146, +0.0180]. Sakuga: same signs (adv 0.03: DISTS -0.0064, Chamfer -5.6, EdgeF +0.0215, PSNR -0.17; EdgeN 1.09 vs ground truth 1.0, see below).
**Scoring the predictions.** G1 holds (LPIPS at most 0.0575: 0.0555 and 0.0547; Chamfer at most 7.7: 6.99 and 6.24; EdgeN at least 0.85: 0.888 and 0.939; PSNR 0.1 to 0.4 dB below the headline: -0.18 and -0.35). G2 holds (the larger weight gives the stronger perceptual and line effect and the larger PSNR loss, monotonic in weight). G3 holds (no NaN, discriminator loss 1.94 to 2.0 throughout, i.e. close to its chance value rather than collapsing, test PSNR within 0.4 dB of the headline).
**Claim.** By the rule written in advance, the metric part is met: DISTS and EdgeF improve over the headline fine-tune with paired CIs excluding zero on both datasets, for both weights. "Sharper line art" is therefore supported by the metrics. NOT yet claimed: that it looks better. The rule also requires the human rating not to contradict it, and the only rating so far is one team rater on the older models. Caveats: DISTS/EdgeF/Chamfer reward sharp edges even if hallucinated; at weight 0.03 the edge count on Sakuga exceeds the ground truth (EdgeN 1.09), a sign of possible added edges; the discriminator loss stayed near 2, so the discriminator was weak and the effect comes from a small gradient; single seed; two weights. Next: visual inspection of the blurry hand triplet and other hard triplets, and weight 0.1 (section 63) to find where artefacts begin.
**Visual check of the section 62 arms (`diag_eval3/montage.jpg`, three hard triplets: `Japan_v2_1_003839_s2`, `Disney_v4_20_044383_s2`, `Disney_v4_12_000318_s2`).** The adversarial term does NOT fix the large-motion failure that motivated it: on the hand triplet all models, including adv 0.01 and 0.03, still place the moving hand wrongly and smear it (the adversarial outputs have slightly crisper contours but the wrong content). On the falling-figure triplet the LPIPS and adversarial outputs are clearly crisper than the plain fine-tune, adv 0.03 slightly cleaner on the hair and dress edges than the headline. On the third triplet the published model leaves a ghost leg that the LPIPS-based models remove; adv 0.03 shows small faint wisps near the moving leg. So the metric gains (sharper lines on average) are visible as slightly cleaner edges in cases where the motion is estimated roughly right, but a generative-style term cannot recover content the motion estimate gets wrong. Position for the talk: adversarial term = small, consistent sharpness gain at a small PSNR cost; large motion needs the half-size policy or better motion, not a sharper loss. Single seed, three triplets chosen as the hardest, not a sample.

## 2026-10-22 — Section 64: two more improvement attempts aimed at the remaining weakness (pre-registered before the runs)

**Context.** Remaining weaknesses after sections 49-63: (i) large-motion triplets (level 2, hard slice) are still smeared or wrongly placed, and the half-size input policy (section 59) fixes only part of it at inference time; (ii) seed-to-seed noise of about 0.02 dB. Two cheap, principled attempts, each ONE change from the headline (AMT-S, LPIPS x1, lr 4e-5, 30,000 steps, seed 0):

**S1. Scale augmentation (training) `AMT-S_scaleaug`** (`scripts/finetune_amt_scale.py --scale_aug 0.5`, a copy of the section 63 script; running jobs untouched). Idea: the policy of section 59 works because halving the input halves the motion, which puts it inside the range the model handles. Instead of only using this at test time, show the model such samples in training: with probability 0.5 a batch is a 512x512 crop halved to 256x256 (area average), otherwise a random 256x256 window of the 512 crop. Same number of steps and batch size. *Predictions.* (a) Level-2 / hard-slice PSNR without any test-time policy rises by at least 0.3 dB over the headline (headline policy-free level 2 is the reference), (b) overall PSNR within +-0.1 dB of the headline (29.255), LPIPS and Chamfer within +-0.003 / +-0.3, (c) adding the test-time half-size policy on top of this model gives a smaller extra gain than it does on the headline (the model already handles part of the large motion). Decision rule: counted as an improvement only if the paired CI on the hard slice (200 triplets) and on level 2 excludes zero in favour of the new model AND overall PSNR does not drop by more than 0.1 dB; otherwise reported as negative.

**S2. Weight averaging of seeds (no training) `AMT-S_soup`**: average of the weights of the three headline seeds (`AMT-S_lpips_m1_lr4e-5_30k`, `AMT-S_head_s1`, `AMT-S_head_s2`; all start from the same published weights, so averaging is valid, "model soup"). *Prediction.* The soup is at least as good as the best single seed on PSNR, LPIPS, DISTS and Chamfer, with a PSNR gain of 0.01 to 0.05 dB over the seed mean (29.255, 29.274, 29.235 -> mean 29.255). Decision rule: counted as an improvement only if it beats the seed mean on PSNR, LPIPS and DISTS (paired CI excluding zero against seed 0, plus not worse than the best seed); otherwise dropped. Cost: nothing (a free model).
All evaluation as in section 60 (ATD-12K test, Sakuga test, hard slice), single seed for S1; a passing S1 would be replicated with seeds 1 and 2 before any claim.

## 2026-10-22 — Section 65: replicating the adversarial arm (pre-registered before the runs; runs on the rented machine after day 3)

**Why.** The section 62 result (adversarial weight 0.03: DISTS -0.0045, Chamfer -2.1, EdgeF +0.016 vs the headline, PSNR -0.35 dB) is a single seed. Rule from section 47: no claim from one seed. Arms (all with the headline recipe plus `--adv 0.03`, `scripts/finetune_amt_gan2.py`): `AMT-S_gan_a003_s1`, `AMT-S_gan_a003_s2` (seeds 1, 2, compared with the matching headline seeds `AMT-S_head_s1`, `AMT-S_head_s2`) and `AMT-L_gan_a003_s0` (size transfer, compared with `AMT-L_head_s0`). **Predictions.** R1: for both new S seeds, DISTS and EdgeF improve over the matching headline seed with paired CIs excluding zero and the PSNR change lies between -0.5 and -0.2 dB. R2: AMT-L shows the same signs (DISTS lower, EdgeF higher, PSNR lower by 0.2 to 0.5 dB). **Decision rule.** "The adversarial term gives sharper lines" is reported as replicated only if R1 holds for both seeds; the size claim only if R2 holds. Otherwise the section 62 result is reported as a single-seed observation that did not replicate. Script: `deploy/run_day5.sh`, starts when `queue3.log` shows `ALL DONE day3`.

### Sections 63 and 64 (S2) results: loss arms and weight soup (`diag_eval4/log_atd_S.txt`; ATD-12K test, 2,000 triplets, AMT-S, seed 0; paired against the headline `head_s0`; Sakuga evaluation still running)
| model | PSNR | LPIPS | DISTS | Chamfer (mean / median) | EdgeF | EdgeN |
|---|---|---|---|---|---|---|
| headline | 29.255 | 0.0585 | 0.0469 | 7.70 / 2.81 | 0.8438 | 0.835 |
| soup (3 seeds averaged) | 29.288 | 0.0577 | 0.0463 | 7.87 / 2.82 | 0.8446 | 0.837 |
| DISTS loss | 29.018 | 0.0575 | 0.0414 | 7.04 / 2.49 | 0.8553 | 0.900 |
| LPIPS+edge | 29.281 | 0.0588 | 0.0477 | 8.13 / 2.93 | 0.8397 | 0.824 |
| adversarial 0.1 | 28.819 | 0.0549 | 0.0424 | 6.46 / 2.52 | 0.8598 | 0.973 |
Paired vs headline (95% CI): soup PSNR +0.033 [+0.020, +0.048], LPIPS -0.0008, DISTS -0.0006 (small, CIs exclude zero), Chamfer +0.15 [-0.14, +0.57] (no change), EdgeF +0.0008 [-0.0001, +0.0016]. DISTS loss: PSNR -0.237, LPIPS -0.0010, DISTS -0.0055, Chamfer -1.53 [-1.98, -1.13], EdgeF +0.0115. LPIPS+edge: PSNR +0.025, LPIPS +0.0003, DISTS +0.0008, Chamfer +0.59, EdgeF -0.0041 (slightly WORSE on every line metric). Adversarial 0.1: PSNR -0.436, DISTS -0.0045, Chamfer -2.11, EdgeF +0.016, same as weight 0.03 (DISTS 0.0424 for both).
**Scoring.** S2 (soup): holds as predicted, a small real gain (+0.033 dB, within the predicted 0.01 to 0.05; better than every single seed on PSNR, LPIPS, DISTS) at no cost; it is a free "slightly better" model, no change to line metrics. E1 (LPIPS+edge): FAILS (Chamfer 8.13 > 7.7, EdgeF 0.8397 < 0.845): adding the Sobel edge term to LPIPS gives nothing, negative result. D1 (DISTS loss): P1 holds literally (DISTS 0.0414 <= 0.046, LPIPS(Alex) within +-0.002 of the headline), but it is not only a gain inside the trained-on metric: Chamfer and EdgeF also improve (-1.5, +0.0115) with PSNR -0.24 dB; the DISTS term behaves like a milder adversarial term and DISTS is trained-on, so only the LPIPS/Chamfer/EdgeF changes are independent evidence. A3 (adv 0.1): P3 holds (EdgeN 0.973, PSNR 0.44 dB below the headline, discriminator loss near 2, no collapse) but the effect saturated: DISTS, Chamfer and EdgeF equal those of weight 0.03, so more weight only costs PSNR (0.03 is the better trade-off).
**Measurement note.** The Chamfer MEAN is outlier-sensitive and not exactly reproducible between evaluation runs (gan_a003 6.24 in diag_eval3 vs 6.44 here: 12 vs 11 triplets with no detected edges, i.e. NaN, flip between runs through the borderline Canny decisions; PSNR, LPIPS, DISTS, EdgeF are identical). From here the median Chamfer is reported next to the mean (median 2.47 in both runs), and paired differences use only triplets where both models are defined.

## 2026-10-22 — Section 66: two kinds of large-motion blur (diagnostic, no training; `scripts/diagnostics/blur_sweep.py`, `diag_blur/`)
**Question (user).** The falling-figure triplet `Disney_v4_20_044383_s2` stays blurry in every model; can the blur be tackled? First find where it comes from: run the headline and the adversarial 0.03 model at input scales 1, 0.5, 0.25 (smaller input = smaller motion) on this triplet and on the hand triplet `Japan_v2_1_003839_s2`.
**Result (test PSNR, one triplet each, descriptive).** Hand triplet: headline 16.53 (scale 1), 17.83 (0.5), 17.69 (0.25); adversarial 15.72, 17.97, 16.95: shrinking the motion fixes a large part of the failure (+1.3 to +2.3 dB), the motion is simply out of the model's comfortable range. Falling-figure triplet: headline 20.59 / 20.57 / 20.66; adversarial 20.21 / 20.38 / 20.35: scale changes nothing, and the montage shows why: between the two input frames the DRAWING changes (arm and dress shapes differ, the hair moves as a shape), so no warp of either frame reproduces the middle drawing; a regression model outputs a blend of the two plausible drawings.
**Interpretation.** Two distinct failure types: (1) range failure (fast rigid-ish motion), fixable by the input-scale policy and, as tested in section 64 (S1), possibly by scale augmentation; (2) content-change failure (non-rigid redrawing), where the middle frame is not determined by the neighbours; a deterministic regression loss averages the possibilities (blur); more weight on the adversarial term sharpens contours but cannot choose the right drawing (section 62 visual check). Only a model that samples one plausible drawing (generative, e.g. diffusion as in ToonCrafter) or extra information (e.g. a guiding sketch, see the idea in the course project text) can remove this blur; a metric such as PSNR will penalise a sharp but different drawing. Not claimed: that type (2) is unsolvable in general. Caveat: two triplets, selected because they fail.

## 2026-10-22 — Section 67: combining the regression model (AMT) with the generative model (ToonCrafter) (pre-registered before the run; analysis of existing outputs, no training)

**Question (user).** AMT is accurate but averages plausible drawings (blur, section 66 type 2); ToonCrafter samples one sharp drawing but is less accurate (section 52). Can a combination keep the accuracy and recover the sharpness? Data: the 100 ToonCrafter outputs of section 52 (512x320 centre crop, frame 8), AMT-S headline (`AMT-S_lpips_m1_lr4e-5_30k`) and adversarial 0.03 (`AMT-S_gan_a003`) predictions passed through the same resize and crop. Script: `scripts/diagnostics/toon_combine.py`. **Methods compared (all non-oracle ones use no ground truth):** (i) AMT alone; (ii) ToonCrafter alone; (iii) ORACLE router: per triplet whichever of the two has the lower DISTS against the ground truth (an upper bound, uses the ground truth, NOT a method); (iv) proxy-gated router: ToonCrafter when the motion proxy (section 58) is at least tau, else AMT, tau chosen by 2-fold cross-validation on the 100 triplets to maximise DISTS; (v) frequency blend: low-pass (Gaussian, sigma 4 px) of AMT + high-pass of ToonCrafter, one setting chosen in advance; (vi) pixel average of the two.
**Predictions.** C1: the oracle router improves DISTS and PSNR over AMT alone at level 2 (PSNR by at least 0.5 dB), i.e. there are triplets where ToonCrafter is clearly better, so a combination is worth something. C2: the proxy-gated router captures less than half of the oracle's DISTS gain (the motion proxy does not identify the "content change" cases). C3: the frequency blend raises EdgeF by at least 0.01 over AMT alone with PSNR within 0.5 dB of AMT, and has a better (lower) DISTS than AMT alone. C4: the pixel average has lower PSNR than AMT alone but higher than ToonCrafter, and looks blurred (no sharpness gain).
**Decision rule.** A combination is reported as "works" only if a NON-oracle method beats AMT alone on DISTS with a paired CI excluding zero AND PSNR drops by at most 0.3 dB AND LPIPS(Alex) does not get worse by more than 0.005. Otherwise: negative, and the oracle gap is reported as the potential. All numbers per difficulty level (stratified sample, no overall mean) as in section 52. Caveats: 100 triplets, 512x320, one ToonCrafter sample per triplet (seed 123), tau fitted on the same 100 (cross-validated, still weak), ToonCrafter's licence/weights as in section 52, DISTS and LPIPS partly favour sharp outputs.

### Section 67 result: combining AMT and ToonCrafter (`diag_combine_log.txt`, `diag_combine/`; 100 triplets: 25 level 0, 25 level 1, 50 level 2; 512x320; paired against AMT headline)
Level 2 (hardest), mean PSNR / LPIPS / DISTS / EdgeF: AMT headline 26.27 / 0.142 / 0.113 / 0.661; AMT adversarial 0.03 26.09 / 0.131 / 0.102 / 0.710; ToonCrafter 22.56 / 0.177 / 0.101 / 0.591; oracle router (AMT headline vs ToonCrafter by DISTS, uses ground truth) 25.28 / 0.139 / 0.091 / 0.665; proxy-gated router 23.89 / 0.170 / 0.108 / 0.605; frequency blend sigma 4: 25.02 / 0.172 / 0.135 / 0.596; pixel average 25.42 / 0.163 / 0.126 / 0.584. Levels 0 and 1: ToonCrafter is 6 to 8 dB below AMT in PSNR with no DISTS gain, every combination is worse than AMT alone on all four metrics.
Paired differences against AMT headline at level 2: oracle DISTS -0.022 [-0.031, -0.014] but PSNR -0.99 [-1.68, -0.33]; gated DISTS -0.005 [-0.013, +0.002], PSNR -2.38; frequency blend DISTS +0.022 [+0.010, +0.033] (worse), EdgeF -0.065; pixel average DISTS +0.012 (worse), PSNR -0.84.
**Scoring.** C1 partly fails: an oracle choosing the better DISTS per triplet would lower level-2 DISTS by 0.022 (20%), so there is potential, but it does not raise PSNR (it lowers it by 1 dB), the prediction of +0.5 dB is wrong. C2 holds: the proxy-gated router realises about a quarter of the oracle's DISTS gain (-0.005, CI includes zero). C3 FAILS: the frequency blend does not raise EdgeF (it lowers it by 0.065) and makes DISTS worse. C4 holds (average: PSNR between the two, no sharpness gain, EdgeF lower). **By the decision rule no non-oracle combination works** (none beats AMT on DISTS with a CI excluding zero and a PSNR drop within 0.3 dB). Negative result.
**Why (visual, `diag_combine/Japan_v2_1_007060_s2.jpg`).** In the triplets where ToonCrafter wins, the content differs, not only the sharpness: here a character enters from the right; the ground-truth middle frame shows her mostly in view, AMT outputs a near-empty garbled region, ToonCrafter invents a complete, sharp character at a different position and pose. Blending the two (low frequency of one, high frequency of the other, or a mean) mixes two misaligned drawings and creates ghosts; a router would need to know which case it is in. Observation worth reporting: at level 2 the adversarial AMT reaches ToonCrafter's DISTS (0.102 vs 0.101) with 3.5 dB higher PSNR (26.09 vs 22.56) and higher EdgeF (0.710 vs 0.591), i.e. on this sample the adversarial fine-tune already gets the perceptual score of the generative model while staying accurate. Caveats: 100 triplets, 512x320, one ToonCrafter sample per triplet, ToonCrafter frame 8 is only approximately the temporal middle, DISTS is trained-on in neither model but the adversarial arm shares the perceptual family.

## 2026-10-22 — Section 68: can we tell WHEN the generative model should take over? Stage 0 of the AMT + ToonCrafter combination (pre-registered before the analysis)

**Plan (user request: pursue a smarter combination).** Two ideas, in order: (1) a reliability signal that decides, from the inputs and the AMT prediction only (no ground truth), whether AMT or ToonCrafter should supply a triplet (later: a region); (2) if (1) works, fuse regions (ToonCrafter content where AMT is unreliable, AMT elsewhere). The long pole is generating ToonCrafter outputs (about 110 s per triplet on the shared A100; 400 triplets about 12 h), so Stage 0 first checks on the 100 existing test triplets (section 52) whether ANY cheap signal predicts the cases where ToonCrafter beats AMT; if none does, Stage 1 (generating more outputs, fitting a router) is not worth the GPU time.
**Signals (no ground truth).** proxy = motion proxy (section 58); wdis = mean |warp(frame1, flow_t0) - warp(frame3, flow_t1)| from AMT's final flows (how much the two warped sources disagree, the quantity a blend suffers from); occl = fraction of pixels where that difference exceeds 0.1; at = LPIPS(AMT prediction, ToonCrafter frame 8); t78 = LPIPS(ToonCrafter frame 7, frame 8) (how stable the generative output is). **Label:** y = 1 if ToonCrafter has lower DISTS than the AMT model on that triplet (headline model, and the adversarial 0.03 model separately). **Statistic:** AUC of each signal for y, over all 100 triplets and within level 2 (n = 50), 95% bootstrap CI (2,000 resamples). **Prediction:** wdis and occl have AUC of 0.70 or more for the headline AMT within level 2 (a big mismatch between the warped sources should flag the content-change cases); proxy has an AUC below 0.65 (section 67: the gated router captured little). **Go / no-go rule:** Stage 1 goes ahead only if at least one non-ground-truth signal has AUC >= 0.70 with a 95% CI lower bound above 0.55 within level 2 for the headline model; otherwise the router idea is reported as negative and only the "adversarial AMT matches ToonCrafter's perceptual score" observation is kept. Caveat decided in advance: this is exploratory analysis on 100 triplets that are part of the test set; it cannot support a final claim (Stage 1 would use training triplets for fitting and fresh test triplets for evaluation).

### Section 68 Stage 0 result (`scripts/diagnostics/toon_router_signals.py`, `diag_combine/signals.json`; exploratory, 100 existing test triplets)
Label: ToonCrafter has lower DISTS than the AMT headline model (57 of 100 triplets; 27 of 50 at level 2). AUC (95% bootstrap CI), level 2: wdis 0.810 [0.667, 0.920], occl 0.775 [0.633, 0.894], at (AMT vs ToonCrafter LPIPS) 0.659 [0.504, 0.807], proxy 0.580 [0.413, 0.743], t78 0.477. All 100 triplets: wdis 0.638 [0.515, 0.747], occl 0.641, proxy 0.484 (no signal). For the adversarial model (36 of 100; 20 of 50 at level 2): wdis 0.755 [0.604, 0.882], occl 0.712 [0.553, 0.859].
**Scoring.** The prediction holds: wdis and occl reach AUC of at least 0.70 within level 2 and the motion proxy stays below 0.65 (0.58 and 0.49). **Go rule met** (wdis, level 2, headline: AUC 0.81, CI lower bound 0.67 > 0.55), so Stage 1 goes ahead. Interpretation: when AMT's two warped source frames disagree strongly (the model found no consistent motion for the region), ToonCrafter more often wins; the signal is almost uninformative over all levels (it mostly separates cases within the hard level). Caveats: exploratory, tested on the same 100 triplets (the CI is not a held-out estimate); labels come from DISTS differences that are often small; one ToonCrafter sample per triplet.
**Stage 1 (pre-registered here).** Generate ToonCrafter outputs for 180 ATD-12K TRAIN triplets (90 with motion proxy at least 9.3, 90 random; seed 0; for fitting a router, never used for any test claim) and for 100 NEW test triplets (25 level 0, 25 level 1, 50 level 2, disjoint from the first 100; for evaluation), on the rented machine next to the day-5 jobs (3 parallel processes). Router: logistic regression on (wdis, occl, at) fitted on the 180 training triplets (label: ToonCrafter lower DISTS than the AMT model on that triplet), threshold fixed at probability 0.5 before looking at the test set. **Prediction.** On the 100 new test triplets the router's DISTS (picking per triplet AMT or ToonCrafter) is lower than AMT alone at level 2 with a paired CI excluding zero and recovers at least half of the oracle's DISTS gain; PSNR at level 2 drops by at most 1.0 dB; at levels 0 and 1 the router picks ToonCrafter for at most 20% of triplets (otherwise PSNR there collapses as in section 67). If not: negative result. Stage 2 (region-level fusion) is decided after Stage 1.

## 2026-10-22 — Section 69: the combination already exists (MoG-VFI); run it as a baseline (pre-registered before any run)

**What the user's pasted text (from an LLM answer) claims, and what I verified (web search + the project page, 22 Oct).** MoG (Zhang et al., "Motion-Aware Generative Frame Interpolation", arXiv 2501.03699, Nanjing University / Tencent PCG) does combine an intermediate-flow estimator with a diffusion interpolator: flow-warped latents of the input frames are injected at the latent level and, through the pre-trained temporal layers, at the feature level, with encoder-only injection and selective fine-tuning; it builds on DynamiCrafter (real scenes) and ToonCrafter (animation). The repository (MCG-NJU/MoG-VFI, Apache-2.0, plus the DynamiCrafter and ToonCrafter licences) releases inference code and checkpoints `ani.ckpt` (animation) and `real.ckpt` on HuggingFace (`MCG-NJU/MoG`) and the EMA-VFI flow checkpoint `ours_t.ckpt` (Google Drive); no training code is mentioned on the page. Details of the injection I only know second-hand (a third-party review of the paper); numbers reported by the authors are not independently verified. **Consequence for novelty: a flow-plus-generative combination for animation is NOT ours and must be cited; the earlier idea of building one from scratch (section 68, stage 2) is dropped in favour of testing the released one.** Our possible contribution is an independent comparison on ATD-12K under our metrics (PSNR, LPIPS, DISTS, EdgeF) and the question this repository left open: when is the generative model worth using over a fine-tuned regression model (the reliability signal of section 68).
**Plan.** Set up MoG in its own environment on the rented machine (Python 3.10 instead of 3.8, `deploy/mog_setup.sh`), run `ani.ckpt` with the authors' animation settings (`run_ani.sh`: 512x320, 16 frames, 50 DDIM steps, guidance 7.5, eta 1.0, frame stride 24, guidance rescale 0.7, text input, seed 123) on the same 100 ATD-12K test triplets as ToonCrafter (section 52) with frames 1 and 3 as input and the middle output frame scored on the same 512x320 centre region. **Predictions.** M1: MoG's PSNR exceeds ToonCrafter's by at least 2 dB at every level (flow guidance pins the motion). M2: at level 2 MoG's DISTS is at most ToonCrafter's (0.101) and its EdgeF at least ToonCrafter's (0.591). M3: at levels 0 and 1 AMT (adversarial or headline) is still better than MoG on PSNR by at least 2 dB. **Decision rule.** If MoG at level 2 has DISTS at most that of the adversarial AMT (0.102) AND PSNR within 1.5 dB of the AMT headline (26.27), MoG becomes the generative partner for the router of section 68 (AMT versus MoG); otherwise ToonCrafter stays the partner and MoG is reported as a baseline. Caveats decided in advance: one sample per triplet, 100 triplets (stratified, per-level reporting), the authors' checkpoint may have seen ATD-12K-like data in training (unknown), the exact frame returned as "the middle" depends on the script (to be checked in `inference.py`, middle frame index 7 or 8 reported separately, no selection), MoG's internal flow estimator (EMA-VFI) is trained on real video.

### Section 64 (S1) result: scale augmentation (`diag_eval5/log_atd_S.txt`, `diag_eval5/level_slice.py`; AMT-S, seed 0, ATD-12K test 2,000 triplets; paired against the headline `head_s0`)
Overall: PSNR 29.225 vs 29.255 (-0.031 [-0.047, -0.015]), LPIPS 0.0583 vs 0.0585, DISTS 0.0466 vs 0.0469, Chamfer 8.14 vs 7.70 (mean, see the measurement note of sections 62/63), EdgeF 0.8450 vs 0.8438. Level 2: PSNR -0.064 [-0.097, -0.029], DISTS +0.0001 (none), LPIPS +0.0008. Hard slice (200 triplets): PSNR -0.063 [-0.113, -0.016], DISTS -0.0003 [-0.0010, +0.0005]. Levels 0 and 1: differences within about 0.02 dB.
**Scoring.** Prediction (a) (level-2 / hard-slice PSNR at least +0.3 dB without a test-time policy) **FAILS**: it is slightly lower (-0.06 dB, CIs exclude zero but the size is negligible); (b) (overall PSNR within +-0.1 dB, LPIPS +-0.003, Chamfer +-0.3) holds for PSNR and LPIPS (Chamfer mean +0.44 is outlier-driven, median not computed); (c) not tested (no point adding the policy on top of a model that did not change). **Decision rule: negative result**, scale augmentation as designed (probability 0.5, half-size crops) does not teach AMT-S large motion; the validation curve (30.894 vs 30.938 for the headline) already said so. The half-size input policy of section 59 remains the large-motion fix. Possible reasons (not tested): half of the training batches carry half-size content, which AMT already handles with test-time scaling; the pretrained correlation range limits what fine-tuning at 256 px crops can change; one seed.

## 2026-10-22 — Section 70: spatially adaptive input scale (training-free; pre-registered before the run)

**Idea.** The input-scale policy of section 59 chooses ONE scale per triplet (half-size when the motion proxy is at least tau). Real frames mix content: a fast-moving hand over a static background. Run both scales and blend them per pixel with a motion mask: out = (1 - m) x AMT(scale 1) + m x AMT(scale 0.5), where m is a smoothed function of AMT's own motion magnitude at scale 1 (mean over the flow hypotheses of the length of the flow from the middle frame to frame 1, Gaussian blur sigma 8 px, m = clip((blurred magnitude - t0) / w, 0, 1)). **Parameters** t0 in {4, 8, 12, 16, 24} px and w in {8, 16} px are chosen on the 500 VALIDATION triplets only (maximise PSNR subject to validation Chamfer at most +0.3 above scale 1, the constrained rule of section 59) and then applied unchanged to the test set. Models: the headline (`AMT-S_lpips_m1_lr4e-5_30k`) and the adversarial 0.03 arm (`AMT-S_gan_a003`). Script `scripts/diagnostics/scale_blend.py`. Compared on the 2,000 test triplets with: scale 1, scale 0.5, the per-triplet policy of section 59 (constrained rule), and the spatial blend; per level and on the hard slice; paired bootstrap CIs.
**Predictions.** (a) At level 2 and on the hard slice the spatial blend has higher PSNR than the per-triplet policy (constrained rule), by at least +0.15 dB with a paired CI excluding zero. (b) At levels 0 and 1 it is within 0.03 dB of scale 1 (the mask is almost zero there), i.e. it does not cost anything on easy triplets. (c) Its test Chamfer is not above the policy's by more than 0.3. (d) Seam artefacts at the mask edges are not visible in a montage of the triplets with the largest blend-over-policy PSNR difference (visual check, no numeric threshold).
**Decision rule.** The spatial blend is adopted (replaces the per-triplet policy in the final pipeline) only if (a) and (b) hold and (c) is met; otherwise the per-triplet policy stays and the blend is reported as negative. One seed per model, parameters from a small grid, the mask threshold is in flow pixels at the 960x540 input, validation frames have varying widths (padding as in section 59).

### Section 70 result: spatially adaptive input scale (`diag_blend/log.txt`, `scale_blend_{head,gan003}.npz`; ATD-12K test 2,000 triplets; parameters chosen on 500 validation triplets; AMT-S, seed 0)
| model, setting | PSNR | LPIPS | Chamfer | EdgeF | L0 / L1 / L2 PSNR | hard |
|---|---|---|---|---|---|---|
| headline, scale 1 | 29.255 | 0.0585 | 7.70 | 0.844 | 31.90 / 28.92 / 25.91 | 20.84 |
| headline, per-triplet policy (tau 8) | 29.525 | 0.0568 | 8.34 | 0.836 | 31.88 / 29.10 / 26.69 | 21.58 |
| headline, spatial blend (t0 12, w 8; mean mask 15%) | 29.516 | 0.0549 | 7.88 | 0.843 | 31.93 / 29.14 / 26.54 | 21.37 |
| adversarial 0.03, scale 1 | 28.910 | 0.0547 | 6.44 | 0.860 | 31.50 / 28.55 / 25.67 | 20.66 |
| adversarial 0.03, per-triplet policy (tau 6) | 29.256 | 0.0513 | 6.50 | 0.859 | 31.54 / 28.85 / 26.49 | 21.36 |
| adversarial 0.03, spatial blend (t0 4, w 16; mean mask 21%) | 29.295 | 0.0499 | 6.01 | 0.864 | 31.63 / 28.89 / 26.47 | 21.29 |
Paired PSNR differences (95% CI): headline blend - policy: all -0.009 [-0.037, +0.017], L2 -0.147 [-0.218, -0.078], hard -0.206 [-0.272, -0.143], Chamfer -0.39, LPIPS -0.0018; adversarial blend - policy: all +0.039 [+0.016, +0.060], L0 +0.088, L2 -0.026 [-0.070, +0.019], hard -0.077 [-0.126, -0.035], Chamfer -0.25, LPIPS -0.0014. Blend - scale 1: headline +0.261 (L2 +0.637, hard +0.526), adversarial +0.384 (L2 +0.792, hard +0.629).
**Scoring.** (a) FAILS: the blend does not beat the per-triplet policy at level 2 or on the hard slice (headline -0.147 / -0.206 dB, adversarial -0.026 (CI includes zero) / -0.077 dB). (b) the easy-level cost is zero (L0 +0.03 / +0.13 dB over scale 1), but L1 gains 0.22 to 0.34 dB, so "within 0.03 dB of scale 1" was the wrong target. (c) holds (Chamfer 0.39 and 0.25 lower than the policy). (d) not yet checked (no montage made). **By the decision rule the blend does not replace the per-triplet policy**, which remains the large-motion fix of record for the hardest triplets. Descriptive, not pre-registered: the blend is at least as good as the policy overall (headline equal, adversarial +0.039 dB [+0.016, +0.060]) with lower LPIPS and line distance in both models, i.e. it trades 0.1 to 0.2 dB on the hardest triplets for sharper results on average. **Best combined configuration so far (AMT-S, one seed): adversarial 0.03 + spatial blend: PSNR 29.295 (published 28.880), LPIPS 0.0499 (0.0725), Chamfer 6.01 (10.18), EdgeF 0.864 (0.8325)**; adding the half-size run costs a second forward pass at half size (about 1.3x the compute).

**Section 70, prediction (d): seam check (`diag_blend/montage/`, adversarial 0.03 model, parameters (4, 16); the 3 triplets with the largest and the 2 with the smallest blend-minus-scale-1 PSNR; I viewed two of the five).** No seams are visible: the mask is smooth (Gaussian-blurred), and the blended image shows no edge along it. Best case `Japan_v2_2_118308_s3`: scale 1 loses the two searchlight beams completely, scale 0.5 and the blend recover them (+10.85 dB). Worst case `Disney_v4_20_012683_s1` (-2.24 dB): a camera pan where the background (fine star-like texture) moves fast and the character barely moves; the mask selects the background (large flow) and the half-size run blurs its texture; the character, where the mask is zero, stays sharp. So the failure mode is "large global motion with fine texture", not a seam.
**Section 63/64 on the Sakuga test triplets (`diag_eval4/log_sakuga_S.txt`, 1,009 triplets; published 23.928 / LPIPS 0.1874 / DISTS 0.1241 / Chamfer 25.9 / EdgeF 0.609):** headline 23.945 / 0.1600 / 0.0911 / 21.6 / 0.623; soup 23.963 / 0.1587 / 0.0900 / 20.6 / 0.625; DISTS loss 23.863 / 0.1561 / 0.0806 / 15.6 / 0.641; LPIPS+edge 23.986 / 0.1596 / 0.0916 / 21.4 / 0.622 (no gain, as on ATD-12K); adversarial 0.1 23.673 / 0.1557 / 0.0842 / 15.6 / 0.647 (EdgeN 1.29: more edges than the ground truth); adversarial 0.03 23.771 / 0.1555 / 0.0847 / 16.1 / 0.645 (EdgeN 1.09). Same ordering as on ATD-12K: DISTS loss and the adversarial arms sharpen most; the adversarial 0.1 arm adds edges beyond the ground-truth count, a sign of over-sharpening; PSNR falls by 0.2 to 0.3 dB for those arms.

### Section 57 result: day-3 jobs (`remote_results` after pulling; remote log `eval_day3.log`; ATD-12K test 2,000 triplets; ran 13:19 to 20:05 machine time)
| model | PSNR | LPIPS | Chamfer | EdgeF | L0 / L1 / L2 PSNR |
|---|---|---|---|---|---|
| AMT-L published | 28.949 | 0.0720 | 10.65 | 0.836 | 31.77 / 28.64 / 25.34 |
| AMT-L LPIPS (lr 2e-5, 15k) seeds 0 / 1 / 2 | 29.258 / 29.267 / 29.263 | 0.0593 / 0.0598 / 0.0591 | 8.63 / 8.95 / 8.71 | 0.842 / 0.841 / 0.843 | 31.96 / 29.0 / 25.75 |
| AMT-L head (lr 4e-5, 30k), seed 0 | 29.404 | 0.0576 | 8.50 | 0.843 | 31.99 / 29.15 / 26.05 |
| AMT-G published | 29.066 | 0.0716 | 11.00 | 0.835 | 31.83 / 28.80 / 25.48 |
| AMT-G LPIPS seeds 0 / 1 / 2 | 29.412 / 29.405 / 29.419 | 0.0583 / 0.0583 / 0.0584 | 9.17 / 9.17 / 8.89 | 0.840 each | 32.04 / 29.14 / 26.02 |
| AMT-G head, seed 0 | 29.523 | 0.0563 | 9.02 | 0.844 | 32.07 / 29.24 / 26.26 |
**Scoring.** D1 holds for both sizes: head vs the mean of LPIPS seeds 0 and 1: AMT-L +0.14 dB, LPIPS -0.0020, Chamfer 8.50 vs 8.79; AMT-G +0.115 dB, LPIPS -0.0020, Chamfer 9.02 vs 9.17 (thresholds were +0.05 dB, -0.001, lower Chamfer). So "the setting chosen on validation for AMT-S transfers to AMT-L and AMT-G without retuning" may be stated (single seed for the head setting at L and G). D2 holds on the numbers: the third seeds lie within 0.01 dB of seeds 0 and 1 (L: 29.263 vs 29.258 / 29.267; G: 29.419 vs 29.412 / 29.405), and each is above the published model by +0.31 dB (L) and +0.35 dB (G) with LPIPS lower by 0.013 and Chamfer lower by about 2; the paired CIs for seeds 0 and 1 are in section 60 (DISTS evaluation, e.g. AMT-G +0.346 dB [+0.316, +0.377]); the paired CI for seed 2 was not computed separately. Seed-to-seed spread is tiny (PSNR std about 0.005 dB for L and 0.007 dB for G, three seeds), much smaller than the gap to the published models, so the three-seed transfer statement stands. The best single models so far are the head-setting AMT-G (29.523 dB, LPIPS 0.0563) and AMT-L (29.404 dB, LPIPS 0.0576).

## 2026-10-22 — Section 71: rating page version 2 built (for non-team raters; not yet run)
Built `scripts/human_check/make_rating_page_v2.py` (output outside the repo: `CSC490/human_check_v2/index.html`, 84 pairs, each rater sees 30; analysis with `scripts/human_check/analyze_ratings.py`, now generic in the pair types). Models: published AMT-S, headline LPIPS fine-tune, FINAL pipeline (AMT-S + adversarial 0.03 + spatially adaptive half-size blend, t0 = 4, w = 16, section 70). Groups, reported separately: H = test triplets where the metrics predict a visible difference (24 with the largest DISTS gap published minus final; 16 with the largest gap headline minus final), R = seeded random triplets (24 and 16), plus 4 catch trials (real frame vs blurred copy). Crops 192x108 centred on the annotated motion region, shown 3x; "no difference" is stated to be a normal answer. Selection of group H uses test-set metrics, so group H is NOT representative and its results must not be quoted as an average preference; group R is the representative one. **Pre-registered analysis (before any rating):** (i) final vs published, group R: preference rate with ties counted as half, 95% Wilson interval, per rater table; (ii) same for group H; (iii) final vs headline (does the adversarial term plus blend look better than the LPIPS fine-tune?), groups separately; (iv) catch-trial accuracy per rater; raters with fewer than 3 of 4 catch trials correct are excluded in advance. **Prediction:** group H: final preferred in at least 70% of non-tie answers; group R: preference between 50% and 65% with more than 40% "no difference" answers; final vs headline: a small preference for final (55% to 65%) with many ties. **Claim rule:** "people prefer our output" is stated only for group R and only with at least 8 non-team raters and a Wilson interval above 50%; otherwise reported as "no reliable preference on typical triplets; visible differences concentrate on hard cases". Caveats: dark scenes are hard to judge on some screens (ask raters to use a bright screen), crops hide global errors, first-listed model randomised.

### Section 71 first result: rating page v2, one rater (the user, a team member; `human_check_v2/ratings/ratings_teamrater_v2.json`; 30 answers; NOT the pre-registered non-team sample, so none of the claim rules is met)
Final pipeline (adversarial 0.03 + spatial blend) = "final". Group H (metric-predicted visible difference, not representative): final vs published 9 wins, 0 losses (Wilson 70% to 100%). Group R (random, representative): final vs published 5 wins, 4 losses, 1 tie (55%, Wilson 27% to 80%): no preference on typical triplets. Final vs headline LPIPS fine-tune: group H 1 win / 2 losses, group R 1 win / 3 losses: the rater preferred the headline in 5 of 7. Catch 4/4. Reliability flags: median 2.9 s per answer, the left image chosen in 22 of 30 answers (73%; left/right was randomised per rater, so this is noise or a habit, not a bias in the design), a single rater, tiny n per cell.
**Reading (descriptive).** (1) Where the metrics predict a visible difference, the rater saw it and preferred our output over the published model every time (9 of 9), which supports the earlier statement that visible differences concentrate on hard cases; on random triplets there is no reliable preference (the pre-registered prediction of 50% to 65% with many ties was right about the preference, wrong about the ties: only 1 tie). (2) The adversarial-plus-blend pipeline was NOT preferred over the plain LPIPS fine-tune (5 of 7 for the headline). I looked at the five pairs: in `Disney_v4_21_002210_s2` and `Disney_v4_21_002179_s1` the final output carries stray wisps and dark smears around the moving limb that the headline output does not have; in two pairs the outputs are nearly identical. This agrees with the earlier observations (section 62 visual check: wisps near moving legs; Sakuga EdgeN 1.09 to 1.29: more edges than the ground truth): the edge-based metrics (Chamfer, EdgeF) and DISTS count added edges as sharpness and cannot separate correct edges from stray ones. **Consequence for claims: "the adversarial term makes the output sharper" stays a statement about the metrics only; "looks better" is NOT claimed, and the LPIPS fine-tune (with the half-size policy or blend) remains the recommended pipeline until more raters say otherwise.** Next: collect non-team raters on the same page (it already contains final-vs-headline pairs), consider a headline-plus-blend arm in a version 3 so the large-motion fix is judged without the adversarial term, and report the metric-versus-human disagreement itself as a finding.

### Section 71, second ratings file (`human_check_v2/ratings/ratings_rater{1,2}_v2.json`; the first file renamed rater1, the second rater2)
The second file was exported with the same alias ("anon"), and the page draws the pairs and the left/right flips from the alias, so both files contain the SAME 30 pairs in the same positions (verified: same pair ids, same flips). Who produced the second file was not stated (a second person, or the same person repeating the test); the analysis treats it as a second rater of the same stimuli, so the 60 answers are 30 pairs rated twice, NOT 60 independent pairs; Wilson intervals computed as if independent are too narrow. Agreement between the two files on the pick: 25 of 30 answers (83%). Catch trials 8/8. Medians 2.9 s and 2.5 s per answer; left image chosen 73% and 57%.
Pooled (answers, ties counted as half): final vs published, group H (metric-predicted visible difference): 18 wins, 0 losses (both raters 9/9); group R (random): 10 wins, 6 losses, 4 ties (60%, Wilson 39% to 78%; 4 ties show "no difference" is used); final vs headline LPIPS fine-tune: group H 2 / 4 (33%), group R 3 / 4 / 1 tie (44%): neither rater clearly prefers the adversarial-plus-blend output over the headline (rater 2 preferred "final" in more pairs than rater 1; the two groups combined 5 wins, 8 losses, 1 tie). **Reading (descriptive).** Both raters see the difference to the published model on the metric-predicted hard group every time and neither shows a reliable preference on random triplets; the comparison with the headline stays inconclusive and leans against the adversarial term (5 of 13 decided answers for it). The pre-registered claim rules (at least 8 non-team raters) are still unmet; the numbers remain a pilot.

## 2026-10-23 — Execution note: the rented A100 was stopped by Vast.ai when the account credit ran out
Vast.ai state read at about 08:10 local on 23 Oct: instance 57127330 `exited` (intended `stopped`), account balance -$1.12 (threshold -$0.01 enabled), credit 0. The instance ran about 36.6 h at $1.621/h (about $59 of compute plus about $0.17 of storage so far); the earlier running total of about $24 in this log was out of date. Vast stops, not destroys, an instance when the balance is exhausted, so the 200 GB disk (day-5 adversarial seeds `AMT-S_gan_a003_s1/s2`, `AMT-L_gan_a003_s0`, the ToonCrafter stage-1 outputs, the MoG environment and `ani.ckpt`) should still exist but cannot be read until the balance is positive and the instance is restarted (restart is not guaranteed: the host GPU may be taken). **What is NOT on this machine:** `remote_results/` was pulled at 17:02 on 22 Oct, when the day-5 jobs were at step about 5,200 of 30,000, so only early checkpoints are local; no ToonCrafter stage-1 output was pulled (the 20:14 message that said "the pull finished" referred to that early pull). Which jobs finished before the stop is unknown until the disk is read (estimated: AMT-S seeds around 22:00, ToonCrafter halves by about 23:00, AMT-L about 03:00 on 23 Oct; MoG was never launched). No result from day 5 or stage 1 may be claimed until the files are recovered or the runs are repeated locally. Sections 65, 68 and 69 stay pre-registered and open.

### Section 65 result: adversarial arm replicated (`diag_eval6/log_atd_{S,L}.txt`, `diag_eval6/paired_pairs.py`; ATD-12K test 2,000 triplets; each adversarial seed paired against the headline fine-tune of the SAME seed; data recovered from the stopped rented machine, see the execution note of 23 Oct)
AMT-S, adversarial 0.03 vs matching headline seed (95% bootstrap CI): seed 0: PSNR -0.345 [-0.364, -0.325], LPIPS -0.0038, DISTS -0.0045 [-0.0048, -0.0042], Chamfer -2.13 [-2.61, -1.70], EdgeF +0.0163 [+0.0147, +0.0181]; seed 1: PSNR -0.350, LPIPS -0.0038, DISTS -0.0048 [-0.0050, -0.0045], Chamfer -2.40 [-3.02, -1.88], EdgeF +0.0183 [+0.0166, +0.0201]; seed 2: PSNR -0.324, LPIPS -0.0032, DISTS -0.0040 [-0.0042, -0.0037], Chamfer -2.23 [-2.85, -1.74], EdgeF +0.0163 [+0.0146, +0.0181]. Absolute (adversarial seeds 0/1/2): PSNR 28.910 / 28.924 / 28.911, LPIPS 0.0547 / 0.0546 / 0.0550, DISTS 0.0424 / 0.0422 / 0.0425, Chamfer 6.44 / 6.38 / 6.60, EdgeF 0.860 / 0.861 / 0.860; the headline seeds: PSNR 29.255 / 29.274 / 29.235, DISTS 0.0469 / 0.0470 / 0.0464. AMT-L (one seed): headline 29.404 / DISTS 0.0458 / Chamfer 8.53 / EdgeF 0.8425; adversarial 29.057 / 0.0414 / 6.78 / 0.8629.
**Scoring.** R1 holds: for both new AMT-S seeds DISTS and EdgeF improve over the matching headline seed with CIs excluding zero, and the PSNR change lies between -0.5 and -0.2 dB (-0.35, -0.32). R2 holds on the point estimates for AMT-L (DISTS lower by 0.0044, EdgeF higher by 0.020, PSNR lower by 0.35 dB; single seed). **By the claim rule of section 62 the metric statement "the adversarial term gives sharper, lower-line-distance output" is now replicated over 3 seeds (AMT-S) and holds at AMT-L (1 seed)**; the seed-to-seed spread of the adversarial arm is tiny (PSNR std 0.008, DISTS std 0.0002). NOT changed: "looks better" is still not claimed (section 71: the two rating files preferred the LPIPS-only model in 8 of 13 decided answers against the adversarial pipeline; stray wisps near moving limbs); the measured gain is on edge-based and perceptual metrics that cannot tell stray from correct edges, at a cost of about 0.35 dB PSNR. The ToonCrafter test outputs (100 new triplets) were not recovered yet.

### Section 68 Stage 1 result: the router fails its pre-registered test (`diag_combine/router_stage1_log.txt`, `router_stage1.json`, `scripts/diagnostics/toon_router_stage1.py`)
Data: ToonCrafter outputs recovered from the stopped machine: 180 training triplets (90 hard by motion proxy, 90 random) and 91 of the planned 100 new test triplets (23 level 0, 24 level 1, 44 level 2; the generation had stopped at 91). AMT = headline model. Logistic regression (signals wdis, occl, at; standardised; L2 penalty 1) fitted on the 180 training triplets; threshold 0.5 fixed in advance. Training: ToonCrafter had lower DISTS than AMT on 147 of 180 (82%), weights (wdis, occl, at) +1.35, +1.04, -1.67, bias +2.06, training AUC 0.892. **Test: ToonCrafter better on 44 of 91 (48%); AUC of the router score 0.749 (level 2: 0.799), i.e. the ranking signal generalises, as in Stage 0.** But the router picks ToonCrafter for 96% of level-0 triplets, 96% of level 1 and 89% of level 2 (bias learned on a label distribution of 82% against 48% at test).
Level means PSNR / LPIPS / DISTS / EdgeF. L0: AMT 31.72 / 0.033 / 0.044 / 0.943, router 25.03 / 0.057 / 0.046 / 0.868. L1: AMT 29.09 / 0.076 / 0.075 / 0.815, router 22.95 / 0.125 / 0.077 / 0.690. L2: AMT 26.04 / 0.118 / 0.107 / 0.716, ToonCrafter 21.98 / 0.157 / 0.091 / 0.618, router 22.94 / 0.143 / 0.090 / 0.644, oracle 24.84 / 0.115 / 0.083 / 0.699. Paired router minus AMT: level 2 DISTS -0.018 [-0.028, -0.008], PSNR -3.11 [-4.20, -1.99], EdgeF -0.072; overall PSNR -4.81 [-5.57, -3.98], LPIPS +0.031; oracle minus AMT: level 2 DISTS -0.024 [-0.034, -0.016], PSNR -1.21 [-2.08, -0.31]; overall DISTS -0.016, PSNR -1.56.
**Scoring against the pre-registered prediction.** (i) Router DISTS below AMT at level 2 with a CI excluding zero: holds (-0.018). (ii) Recovers at least half of the oracle's level-2 DISTS gain: holds on the number (0.018 of 0.024, 75%). (iii) PSNR drop at level 2 at most 1.0 dB: FAILS (-3.11 dB). (iv) ToonCrafter picked for at most 20% at levels 0 and 1: FAILS (96%, 96%), PSNR there collapses by 6 dB. **Decision: negative result.** Diagnosis (descriptive, not tested further): a label-distribution shift between the training set (82% ToonCrafter-better; selection enriched with hard triplets, JPEG ground-truth frames, and AMT having been fine-tuned on these triplets) and the test set (48%); the router's ranking is still informative (AUC 0.75), but with the threshold fixed in advance at 0.5 and the intercept learned on the shifted labels it routes nearly everything to ToonCrafter. Any recalibration now would be fitted on the test triplets and would need fresh data. **Bigger picture:** even a perfect (oracle) router would cost 1.2 dB PSNR at level 2 and 1.6 dB overall for a DISTS gain of 0.024 (22%); AMT fine-tuned with the perceptual loss already sits at DISTS 0.107 versus ToonCrafter's 0.091 at level 2, so the room for a generative partner is small relative to its accuracy cost. The combination of AMT with ToonCrafter by routing is therefore reported as not worthwhile at this scale; MoG (flow-guided ToonCrafter, section 69) remains untested because the machine stopped before it was launched.

**Execution note, 23 Oct (afternoon): data recovered, rentals cleaned up at the user's instruction.** The helper instance 57370352 (about $0.08/h, about 3 hours of use) received a Vast copy of the stopped machine's data and was destroyed after the files were pulled to `remote_results/` (day-5 checkpoints and logs, 180 ToonCrafter training triplets, 91 ToonCrafter test triplets); the queued restart of the A100 57127330 was cancelled by stopping it (not destroyed; it stays `exited` with its 200 GB disk, which keeps a small storage charge). Account credit afterwards: $23.24. The MoG environment and `ani.ckpt` stay on that disk; MoG was never run.

## 2026-10-23 — Talk deck v3 built (outside the repository: `CSC490/presentation/progress_talk_v3.pptx`, scripts `make_figures2.py`, `make_gallery.py`, `build_deck3.py`)
16 slides for 3 Nov: problem (2-3), related work with ToonCrafter and MoG cited (4), approach (5), motion guidance (6), fine-tuning trade-off (7), the perceptual-term fix (8), all model sizes (9), independent check with DISTS, a second source and the per-triplet win rate (10), a seeded random gallery plus a clear win and the unsolved case (11), large motion: half-size rule and per-pixel blend (12), sharper mode versus people (13, labelled a pilot), negative results and open problems (14), takeaways (15), team (16, placeholders). Every number on the slides comes from sections 47, 49, 56, 57, 59, 60, 62, 65, 67, 70 and 71 of this log; the win rates (79% PSNR, 92% LPIPS, 99% DISTS of the 2,000 triplets, AMT-S headline seed 0 vs published, full size) were computed from `diag_eval3/eval_atd_S.csv`. Claims deliberately NOT made on the slides: that the adversarial mode looks better; that the generative combinations help; any preference result from people beyond the pilot. Still to do before 3 Nov: team names and contributions, verify the related-work citations, rehearse (about 45 s per slide), more raters.

## 2026-10-23 — Section 72: the demo (frame-rate multiplier with a sharpness slider) and the speaker plan
`scripts/demo_interpolate.py` + `scripts/demo_page.py` (inference only; outputs outside the repo in `CSC490/demo/clip_111170/`, local `index.html`, opens without a server; clip from the Sakuga mirror, coursework only, not to be published). Clip 111170 is drawn on ones (every frame a new drawing; the first test clip, 113532, is drawn on twos, so dropping frames there says nothing and was discarded). 97 real frames at 24 fps; the input is every second frame (12 fps); the model fills the dropped frames (x2) and, recursively, three frames between each input pair (x4, 48 fps); half-size per-pixel blend as in section 70. Sharpness slider = linear interpolation of the weights between the perceptual-term fine-tune (alpha 0) and the adversarial-term fine-tune (alpha 1), both from the same published weights; intermediate settings are NOT separately evaluated (stated on the page). **Check against the real dropped frames (x2, 48 frames): PSNR 30.42 dB (alpha 0), 30.41, 30.40, 30.39, 30.35 dB (alpha 1) against 26.65 dB for the naive frame average**, i.e. +3.8 dB over a motion-less doubler on this clip; the PSNR is flat along the slider (the adversarial end costs 0.07 dB here). One clip, one example, a demonstration, not a result. The page was rendered in a headless browser to check it; the playback controls were not clicked through. Speaker plan, hand-over lines and a Q&A sheet: `CSC490/presentation/SPEAKER_PLAN.md` (outside the repo).

**Execution note, 23 Oct (afternoon): the rented A100 was destroyed at the user's explicit instruction.** Vast shows no instances left; account credit $22.84. Everything needed had been pulled first (day-5 checkpoints and logs, 180 + 91 ToonCrafter outputs); lost with the disk: the MoG environment and `ani.ckpt`, and older remote run folders not in `remote_results/`. Total rental cost of the A100: about $59 (36.6 h at $1.621/h). MoG (section 69) is therefore not run; it is cited as related work only.

## 2026-10-23 — Section 73: three attempts at large motion (pre-registered before any run; training-free, inference only)
**Motivation (user request, 23 Oct).** Large motion is the part of the problem that the half-size rule only partly solves (section 59, 70). Three cheap attempts, each changing ONE thing relative to the same baseline (AMT-S headline fine-tune `AMT-S_lpips_m1_lr4e-5_30k`, the motion-map blend of section 70 with t0 = 12, w = 8; all settings chosen on the 500 validation triplets, then applied unchanged to the 2,000 test triplets, per level and on the hard slice, paired bootstrap CIs):
**E1: a third scale.** Add a quarter-size run (scale_factor 0.25, padding multiple of 64) for the very largest motion: out = (1 - m1) x s1 + m1 x ((1 - m2) x s0.5 + m2 x s0.25), m1 as before, m2 = clip((blurred motion magnitude - t1) / w2, 0, 1), t1 in {24, 32, 48} px, w2 in {8, 16}. Prediction: on the hard slice PSNR rises by 0.1 to 0.4 dB over the two-scale blend, with level 0 and level 1 unchanged (within 0.02 dB) and line distance not worse by more than 0.3; the gain is concentrated in a few triplets.
**E2: SEA-RAFT flow as the starting motion.** AMT starts from a coarse flow guess and refines it by correlation lookup within a limited search radius. SEA-RAFT (TSKH432-M, scale 0, the estimator already used in our U-Net models) estimates large motion well. Compute F(0 to 1) and F(1 to 0) with SEA-RAFT, form the flows from the middle to both frames with the linear approximations F(t to 0) = -0.25 F01 + 0.25 F10 and F(t to 1) = 0.25 F01 - 0.25 F10 (t = 0.5), resample to the 1/8 grid in 1/8-pixel units and inject at the output of AMT's coarsest decoder (before its first correlation lookup): flow = (1 - lam) x AMT flow + lam x SEA-RAFT flow, lam in {0.5, 1.0} chosen on validation; scale 1 only; no retraining (zero-shot). Prediction: on the hard slice PSNR is higher than AMT at scale 1 by 0.3 dB or more and not lower than the half-size rule; overall PSNR within 0.05 dB (the injected flow is worse than AMT's own where motion is small and smooth, so lam will be small or the gain restricted to large-motion triplets). The result may be negative: the correlation update was trained to refine AMT's own initial flow, not an external one.
**E3: colour-region matching (the idea of AnimeInterp's segment-guided matching, in miniature).** Segment each frame into flat colour regions (k-means colour quantisation to 8 colours, connected components of at least 200 pixels), match regions between the two frames by colour, area and position (Hungarian assignment, cost = colour distance + area ratio + centroid distance, unmatched regions get zero motion), turn matched centroid shifts into a piecewise-constant flow F01 (and F10 symmetrically), and inject it exactly as in E2. Prediction: weak: it does not beat E2 and gives at most +0.1 dB on the hard slice, because thin lines and textured regions are not flat regions and the crude matching fails on deforming shapes; its value is as an honest test of the idea, not an expected improvement.
**Decision rules.** An arm is reported as an improvement only if on the hard slice its PSNR gain over the baseline has a paired CI excluding zero AND overall PSNR does not fall by more than 0.05 dB AND the test Chamfer is not worse by more than 0.3; otherwise it is reported as negative. All three are single-seed, one model, inference-only, so a passing arm is a candidate that would need fine-tuning with the injection and seeds before any claim. Caveats: SEA-RAFT TSKH432-M saw Sintel in training; the linear flow approximation fails for non-linear motion; AMT's flow units at the injection point are pixels of the 1/8 grid (read from the code: `flow = flow + 2.0 * resize(flow_in, 2.0)` in each decoder).

### Section 73 results: three large-motion attempts (`diag_e73/log_e1.txt`, `log_e2.txt`, `log_e3.txt`; ATD-12K test 2,000 triplets, AMT-S headline fine-tune, parameters chosen on 500 validation triplets; scripts `scale_blend3.py`, `flow_cache_e73.py`, `region_flow_e73.py`, `flow_inject_e73.py`, `flow_check_e73.py`)
**E1 (third, quarter-size scale in the blend).** Validation chose (t1, w2) = (48, 16). Test PSNR 29.519 against 29.516 for the two-scale blend; paired three-scale minus two-scale: hard slice +0.018 [+0.006, +0.033], level 2 +0.009 [+0.004, +0.014], level 0 -0.002, level 1 +0.004, all +0.003; Chamfer +0.05, LPIPS +0.0001. **Scoring.** The pre-registered size prediction (hard slice +0.1 to +0.4 dB) FAILS: the gain is 0.02 dB. The formal decision rule (hard-slice CI excludes zero, overall PSNR not lower, Chamfer within +0.3) is met, so E1 passes it on paper, but the effect is negligible and costs a third forward pass; it is NOT adopted. Conclusion: the half-size run already captures what resizing can do; a quarter-size run adds nothing measurable.
**E2 (SEA-RAFT flow injected at AMT's coarsest decoder, zero-shot).** Validation PSNR by lam: 0.0 -> 30.938, 0.25 -> 29.295, 0.5 -> 28.066, 1.0 -> 26.601: any injection hurts, monotonically; the rule chose lam = 0, which is the baseline (test injection minus scale 1 is exactly 0). **E3 (colour-region flow, same injection):** validation 30.938, 28.880, 27.251, 24.984 for lam 0, 0.25, 0.5, 1.0; also lam = 0. Both prediction sets hold (E2: "may be negative"; E3: "does not beat E2": it is worse). **Not a bug:** `flow_check_e73.py` compares AMT's own flows with the SEA-RAFT-derived ones on 40 validation triplets: at the final level on large-motion pixels the mean lengths are 18.8 (AMT) against 23.0 (external) pixels, the sign is the same and the cosine similarity is 0.57 (slope 0.46); at the coarse injection level cosine 0.50 and mean lengths 2.15 against 3.98 grid units. Units and sign agree, but the two flows differ in direction at about half of the variance: AMT's flows are learned for the synthesis task (they are not true optical flow), and its later stages expect its own coarse flow, so replacing it with a true flow disturbs them. This also means a different test is needed to use SEA-RAFT with AMT (fine-tuning with the external flow in the loop, "E2b"): not run.
**Overall.** None of the three attempts improves on the half-size rule or the two-scale blend; the large-motion fix of record stays section 59 (rule) and section 70 (blend). The half-size rule also beats the zero-shot injections on the hardest slice (inj minus s0.5: -0.75 dB hard, -0.90 dB level 2). Single seed, one model, inference only, as pre-registered.

## 2026-10-23 — Section 74: three more experiments (pre-registered before any run)
**E2b: fine-tune AMT-S with the SEA-RAFT flow in the loop.** Section 73 showed that mixing SEA-RAFT's flow into AMT's coarsest decoder zero-shot hurts (AMT's later stages expect its own task-oriented flow; the external flow agrees with it only at cosine 0.57). Here AMT is FINE-TUNED with the mixture flow = (1 - lam) x AMT + lam x external at the injection point so that it can learn to use the external motion. Same recipe as the headline otherwise (LPIPS-VGG x1, lr 4e-5, 30,000 steps, batch 8, 256 crops, seed 0, cosine schedule); SEA-RAFT TSKH432-M scale 0 flows cached at 1/4 resolution for the 9,500 training triplets (`flow_cache_train_e74.py`) and cropped / flipped / time-reversed consistently with the images (the existing flow-aware augmentation); per sample lam = 0.5 with probability 0.7 and 0 otherwise (so the model stays usable without the external flow). Script `scripts/finetune_amt_flow.py`. Evaluation with `flow_inject_e73.py` (lam chosen on the 500 validation triplets among 0, 0.25, 0.5, 1.0), test flows from section 73. **Predictions.** (a) At the validation-chosen lam, level-2 PSNR is at least +0.4 dB and the hard slice at least +0.5 dB above the headline at scale 1 (headline 25.91 and 20.84); (b) overall PSNR is at least the headline's (29.255) because the external flow also helps medium motion; (c) it does NOT beat the half-size rule on the hard slice (21.60), i.e. the two fixes address overlapping failures; adding the half-size blend on top of E2b gives a smaller extra gain than it gives the headline. **Decision rules.** "The external flow helps large motion after fine-tuning" is stated only if the hard-slice PSNR gain over the headline at scale 1 exceeds 0.3 dB with a paired CI excluding zero and overall PSNR is not lower; "better than the half-size rule" only if the hard-slice PSNR exceeds the half-size run of the headline with a paired CI excluding zero. Single seed; if it passes it needs seeds 1 and 2 before any claim. Caveats: SEA-RAFT TSKH432-M saw Sintel; the linear flow approximation; the injection point is one of several possible.
**E4: test-time augmentation.** The headline model run on the original pair, on the horizontally flipped pair, on the time-reversed pair and on both (training used flips and time reversal, so all four are in-distribution), and averaged. Scale 1 and with the half-size blend. **Predictions.** PSNR rises by 0.05 to 0.15 dB; LPIPS not worse by more than 0.001; Chamfer or edge F-score gets worse (averaging softens lines), edge F-score by at least 0.002. **Decision rule.** Counted as an improvement only if PSNR has a paired CI above zero AND LPIPS and Chamfer do not get worse by more than 0.001 and 0.3; otherwise reported as negative (quality-versus-sharpness trade-off).
**E5: the motion-map blend at AMT-L and AMT-G.** The head-setting fine-tunes (`AMT-L_head_s0`, `AMT-G_head_s0`) with the two-scale blend of section 70, parameters (t0, w) re-chosen on validation per size by the constrained rule of section 70, applied to the 2,000 test triplets. **Predictions.** Blend minus scale 1: PSNR +0.2 to +0.4 dB overall and +0.5 to +1.0 dB at level 2 for both sizes; Chamfer within +0.3 of scale 1; LPIPS lower. **Decision rule.** Transfer of the blend to the larger sizes is stated only if the hard-slice and level-2 gains have paired CIs excluding zero at both sizes. These give the final pipeline numbers for the report.

### Section 74 results, part 1: E4 (test-time averaging) and E5 (motion-map blend at AMT-L and AMT-G) (`diag_e74/log_e4.txt`, `log_e5_L.txt`, `log_e5_G.txt`; ATD-12K test, 2,000 triplets; blend parameters chosen on 500 validation triplets)
**E4.** Averaging the four flip / time-reversal variants of the headline AMT-S: scale 1: PSNR 29.255 to 29.474 (+0.218 [+0.204, +0.232]; level 0 +0.130, level 2 +0.323, hard +0.280), but LPIPS 0.0585 to 0.0632 (+0.0047), Chamfer 7.70 to 10.08 (+2.66), edge F-score 0.844 to 0.834 (-0.010). With the blend: 29.516 to 29.707 (+0.191), LPIPS 0.0549 to 0.0588, Chamfer 7.89 to 9.98. **Scoring.** PSNR gain is larger than predicted (0.05 to 0.15), and the prediction that lines get softer holds (edge F-score -0.010, Chamfer +2.7); the LPIPS prediction (not worse by more than 0.001) FAILS (+0.0047). By the decision rule E4 is NEGATIVE as an improvement: averaging gives a pixel-accuracy gain of 0.2 dB at the price of the same softness that plain fine-tuning caused (sections 49 and 60); it would be a "PSNR mode", not our recommended pipeline.
**E5.** AMT-L (head setting, seed 0), blend (t0 24, w 8, mean mask 7%): PSNR 29.404 (scale 1) to 29.566, LPIPS 0.0576 to 0.0555, Chamfer 8.53 to 8.74, edge F 0.843 to 0.842; blend minus scale 1: all +0.162 [+0.138, +0.189], level 1 +0.093, level 2 +0.450 [+0.378, +0.528], hard +0.379 [+0.288, +0.486], Chamfer -0.09, LPIPS -0.0021; the per-triplet half-size rule is better than the blend at level 2 (blend minus policy -0.359 [-0.448, -0.276]) and on the hard slice (-0.511). AMT-G (head setting, seed 0), blend (t0 4, w 16, mean mask 26%): PSNR 29.523 to 29.847, LPIPS 0.0563 to 0.0528, Chamfer 8.94 to 8.21, edge F 0.844 to 0.845; blend minus scale 1: all +0.324 [+0.291, +0.363], level 1 +0.251, level 2 +0.749 [+0.646, +0.861], hard +0.631 [+0.497, +0.781], Chamfer -0.39, LPIPS -0.0035; blend minus policy: all +0.060 [+0.038, +0.082], level 2 -0.053 [-0.110, +0.008], hard -0.182. **Scoring.** Predicted overall +0.2 to +0.4 dB and level 2 +0.5 to +1.0 dB: AMT-G holds (+0.32, +0.75), AMT-L is just below (+0.16, +0.45); Chamfer within +0.3 and LPIPS lower hold for both. **The decision rule is met: the blend transfers to AMT-L and AMT-G** (level-2 and hard-slice gains with CIs excluding zero at both sizes). Final-pipeline numbers (headline fine-tune plus blend; published in brackets): AMT-S 29.516 / 0.0549 / 7.89 [28.880 / 0.0725 / 10.18]; AMT-L 29.566 / 0.0555 / 8.74 [28.949 / 0.0720 / 10.65]; AMT-G 29.847 / 0.0528 / 8.21 [29.066 / 0.0716 / 11.00] (PSNR / LPIPS / Chamfer), i.e. +0.64, +0.62, +0.78 dB and LPIPS 24%, 23% and 26% lower than the published models. One seed for the head settings at L and G, blend parameters chosen on validation per size.

### Section 74 result, part 2: E2b, fine-tuning AMT-S with the SEA-RAFT flow in the loop (`diag_e74/log_e2b_train.txt`, `log_e2b_eval.txt`; checkpoint `runs/AMT-S_flow/best.pth` selected by validation PSNR with lam 0.5, step 28,000; ATD-12K test 2,000 triplets; seed 0; paired CIs against the headline `AMT-S_lpips_m1_lr4e-5_30k`)
Training (about 55 min, 30,000 steps, 9-10 steps/s): validation PSNR with the external flow mixed in at lam 0.5 rose from 26.77 (before training) to 31.05, with lam 0 (no external flow) 30.89, against 30.94 for the headline. Validation chose lam 0.5 among {0, 0.25, 0.5, 1.0} (30.885, 31.037, 31.053, 30.48).
Test, E2b at lam 0.5 (one forward pass, full size, no half-size run) against the headline at scale 1: PSNR 29.508 against 29.255 (+0.253 [+0.205, +0.303]); level 2 +0.647 [+0.520, +0.785]; hard slice +0.377 [+0.222, +0.530]; LPIPS 0.0535 against 0.0585 (-0.005 [-0.006, -0.004]); Chamfer 7.64 against 7.70 (-0.37 [-1.00, +0.25]); edge F-score 0.846 against 0.844 (+0.002 [0.000, +0.004]). Against the headline's fixes: half-size run (always) all -0.069 [-0.108, -0.032], level 2 -0.257, hard -0.375 [-0.495, -0.261]; motion-map blend all -0.008 [-0.046, +0.030], level 2 +0.011 [-0.077, +0.107], hard -0.149 [-0.258, -0.038]; per-triplet rule all -0.017, level 2 -0.136, hard -0.355. Without the external flow (lam 0 at test, same checkpoint): PSNR 29.184, LPIPS 0.0602: the model now depends on the flow.
**Scoring.** (a) level-2 gain of at least +0.4 dB: holds (+0.65); hard slice of at least +0.5 dB: FAILS (+0.38). (b) overall PSNR at least the headline's: holds (+0.25). (c) does not beat the half-size rule on the hard slice: holds (-0.38 against the always-half-size run, -0.36 against the rule). **By the decision rule** (hard-slice gain above 0.3 dB with a CI excluding zero and overall PSNR not lower) the statement "the external flow helps large motion after fine-tuning" may be made; "better than the half-size rule" may not. Practical reading: one forward pass with the SEA-RAFT flow reaches the PSNR of the two-pass blend overall (29.508 against 29.516) with better LPIPS (0.0535 against 0.0549) and equal line scores, but it is worse on the hardest triplets (-0.15 against the blend, -0.36 against the rule). Cost: SEA-RAFT (about 25 ms per frame pair at 960x540, TSKH432-M scale 0; the half-size run costs about one AMT-S pass). Caveats: single seed; injection point and mixing weight not tuned beyond four validation values; SEA-RAFT TSKH432-M saw Sintel; validation lam 0.5 was also the training value.

### Section 74 result, part 3: E2b plus the motion-map blend (`diag_e74/log_e2b_blend.txt`, script `flow_inject_blend_e74.py`; the injection pass at lam 0.5 replaces the full-size pass; (t0, w) chosen on validation: (24, 16))
Test PSNR 29.539 against 29.508 for the injection pass alone (+0.031 [+0.018, +0.043]); level 2 +0.094 [+0.057, +0.130]; hard slice +0.070 [+0.013, +0.124]; level 0 and 1 unchanged; LPIPS 0.0539 against 0.0535; Chamfer 8.11 against 7.65 (+0.47: lines get softer, slightly beyond the +0.3 tolerance used on validation). Against the E2b model without injection at scale 1 (not the headline): +0.355 overall, +0.839 level 2, +0.510 hard. Against the headline's own blend (29.516): +0.02 dB overall; the hard slice is lower (21.29 against 21.37). **Scoring.** The pre-registered prediction (the half-size blend adds a smaller extra gain on top of E2b than it adds to the headline) holds: +0.03 dB against +0.26 dB. **Conclusion: the two large-motion fixes overlap; stacking them gives nothing worth the extra cost.** Summary of the large-motion attempts (hard slice PSNR on the 200 hardest test triplets, AMT-S, one seed): headline full size 20.84; per-triplet half-size rule 21.58; motion-map blend 21.37; E2b (SEA-RAFT flow in the loop, one pass) 21.22; E2b + blend 21.29; zero-shot SEA-RAFT or colour-region injection and a third scale: no gain (section 73). The best large-motion fix of record remains the half-size rule, with the blend as the sharper variant; E2b reaches the blend's overall PSNR in one pass with better LPIPS.

## 2026-11-09 — Section 75: are the "stray wisps" measurable, and does interpolating the weights reduce them? (pre-registered before any run)

**Why.** Slide 15 of the talk says the adversarial ("sharper") mode "sometimes adds stray marks near fast limbs that the edge metrics count as sharpness". That sentence is our reading of the images and of the 5-of-14 rating result; no metric of ours measures it. If it is true, the stray marks should show up as predicted edge pixels that are far from every target edge pixel. Chamfer and EdgeF do not isolate this (Chamfer can fall while stray marks rise).
**Metric (new, defined now).** Stray edge rate = share of predicted Canny edge pixels (thresholds 100/200, as for Chamfer) more than 3 px from every target edge pixel. Script `scripts/diagnostics/stray_edges.py`; also reports PSNR, LPIPS, Chamfer, EdgeF, EdgeN, and the hard slice (200 test triplets with the lowest PSNR of B_atd_frozen). No training: AMT-S, seed 0 checkpoints only.
**Arms.** published; head (= AMT-S_lpips_m1_lr4e-5_30k); adversarial 0.01, 0.03, 0.10 (gan_a001, gan_a003, gan_a010); linear weight interpolations between head and gan_a003 at alpha 0.25, 0.5, 0.75 (alpha 0 = head, 1 = gan_a003). Stage 1: 500 validation triplets, all arms. Stage 2 (test, 2,000 triplets): head, gan_a003 and the one interpolation chosen on validation by the rule below. The test set is not used to choose anything.
**Predictions.**
- P1 (the wisps are real and measurable): stray rate of gan_a003 exceeds head's by at least 10% relative on validation, and the gap is larger on the hard slice than overall.
- P2 (monotone tradeoff): along alpha, stray rate, Chamfer and PSNR change monotonically; alpha = 0.5 keeps at least half of gan_a003's Chamfer gain over head while losing at most half of its PSNR loss.
- P3 (no free lunch): no interpolation has a lower stray rate than head AND a Chamfer at least 1.0 below head.
**Decision rules.** If P1 fails (gan_a003's stray rate is not higher than head's): the wisp explanation is not supported by this metric; the slide-15 wording must change to "raters reported" or be dropped, and I say so in the log. If P1 holds: choose on validation the alpha with the lowest Chamfer subject to stray rate <= head's stray rate x 1.05; if none qualifies, no interpolation is proposed. **Whatever is chosen is a candidate, not a result: a visual claim ("fewer wisps", "preferred") needs the human check; the metric alone supports only "fewer stray edge pixels by this metric".**

### Section 75, round 3: four training runs (pre-registered 2026-11-09 before launch; `experiments/drivers/driver16.sh`; local RTX 5090, AMT-S, four runs side by side)
Common: ATD-12K, 9,500 train / 500 validation, LPIPS-VGG x1 by step-0 calibration, lr 4e-5 cosine, 30,000 steps, batch 8 unless stated; `last.pth`; headline = AMT-S_lpips_m1_lr4e-5_30k (seed 0; test 29.255 / LPIPS 0.0585 / Chamfer 7.70, level 2 25.91, hard slice 20.84). Selection on the 500 validation triplets only; test (2,000 triplets, level and hard-slice splits, paired bootstrap) for final claims.
**R1, R2: E2b with seeds 1 and 2** (`AMT-S_flow_s1`, `AMT-S_flow_s2`; same as section 74 seed 0). The seed-0 gains (level 2 +0.647, hard slice +0.377 over the headline at scale 1) are one run. **Prediction:** both new seeds give level 2 >= +0.4 dB and hard slice >= +0.2 dB over the headline of the same seed class (headline seed-0 numbers used as the fixed reference, since only the seed-0 headline has the full level split; the seed-1/2 headlines `AMT-S_lpips_m1_s1/s2` are used for the paired comparison where available). **Decision rule:** "the external flow helps large motion after fine-tuning" is stated as replicated only if all three seeds have hard-slice gain > 0.2 dB with CI excluding zero; otherwise reported as seed-dependent and removed from the claims.
**R3: crop size 384 instead of 256** (`AMT-S_crop384`, one change). Motivation: a 256 px crop truncates large displacements and shows less context, while the test frames are 540p. **Prediction:** level 2 and hard slice improve (+0.1 to +0.3 dB), overall PSNR within +-0.05 dB, Chamfer and LPIPS unchanged within noise. **Decision rule:** adopted only if level 2 gain has a CI excluding zero AND overall PSNR, LPIPS and Chamfer are not worse (0.05 dB, 0.001, 0.3); otherwise negative. Caveat recorded now: 384 crops also mean 2.25x the pixels per step, so a gain would be crop size and data volume per step together.
**R4: warm-start adversarial** (`AMT-S_gan_warm`: start from the headline, 8,000 steps at lr 2e-5, adversarial weight 0.03, everything else as the headline). Question: does a short adversarial phase reach a better sharpness / stray-edge trade-off than interpolating the weights (section 75 stage 1: validation, head -> adv 0.03 at alpha 0.25 / 0.5 / 0.75: Chamfer 5.82 / 5.26 / 4.97, stray 0.0606 / 0.0667 / 0.0715, PSNR 30.875 / 30.774 / 30.668; head 6.83 / 0.0567 / 30.938)? **Prediction:** it does NOT beat the interpolation curve (null expected): at the same Chamfer (within 0.3 of 5.26) its stray rate is within +-0.003 of the interpolation's 0.0667. **Decision rule:** counted as a better trade-off only if, on validation, at Chamfer within 0.3 of an interpolation point its stray rate is lower by >= 0.003 with the paired CI excluding zero and PSNR no lower; then test evaluation with `scripts/diagnostics/stray_edges.py` and a candidate for the human check (no visual claim without raters).
**Not claimed in advance:** any visual improvement; the metrics only.

### Section 75, results: stray-edge diagnostic (`diag_e75/log_val.txt`, `log_test.txt`, `stray_val_S.csv`, `stray_test_S.csv`; AMT-S, seed 0; stray rate = share of predicted Canny edge pixels more than 3 px from every target edge pixel)
Validation (500 triplets), PSNR / Chamfer / stray: published 30.544 / 8.75 / 0.0516; head 30.938 / 6.83 / 0.0567; adv 0.01 30.707 / 5.59 / 0.0658; adv 0.03 30.554 / 4.79 / 0.0802; adv 0.10 30.455 / 5.12 / 0.0912; weight interpolation head -> adv 0.03 at alpha 0.25 / 0.5 / 0.75: 30.875 / 5.82 / 0.0606, 30.774 / 5.26 / 0.0667, 30.668 / 4.97 / 0.0715. Paired against head (95% CI): adv 0.03 stray +0.0235 [+0.0200, +0.0269], Chamfer -2.03; alpha 0.25 stray +0.0039 [+0.0010, +0.0058], Chamfer -1.00, PSNR -0.063.
Test (2,000 triplets; hard slice = 200 lowest-PSNR triplets of B_atd_frozen), PSNR / Chamfer / stray: published 28.880 / 10.17 / 0.0727 (hard 20.330 / 20.82 / 0.2001); head 29.255 / 7.70 / 0.0746 (hard 20.845 / 16.42 / 0.1983); adv 0.03 28.910 / 6.44 / 0.1022 (hard 20.657 / 13.64 / 0.2254). adv 0.03 minus head: stray +0.0249 [+0.0231, +0.0268], Chamfer -2.13 [-2.63, -1.72], PSNR -0.345.
**Scoring.** P1 first half (adv 0.03 stray at least 10% above head): HOLDS on validation (+41%) and test (+37%). P1 second half (the gap is larger on the hard slice): FAILS (absolute gap +0.027 on the hard slice against +0.028 overall; relative +14% against +37%; every model has a stray rate near 0.20 on the hard slice, published included). P2 (monotone trade-off; alpha 0.5 keeps >= half the Chamfer gain for <= half the PSNR loss): HOLDS on validation (77% of the Chamfer gain, 43% of the PSNR loss, 43% of the stray increase). P3 (no interpolation has lower stray than head and Chamfer >= 1.0 lower): HOLDS (every interpolation has higher stray). **Decision rule:** the cut-off was head x 1.05 = 0.0595; alpha 0.25 has 0.0606, so NO interpolation qualifies and none is proposed.
**Conclusion.** The adversarial mode puts measurably more edge pixels away from true edges, over all triplets, not specifically in fast-motion regions; so the metric supports "more stray edge pixels" and does not support "near fast limbs", which remains an observation from the images and the ratings (a pilot). The head -> adversarial weight interpolation is a smooth trade-off between sharper lines and stray edges with no free lunch. Limit: higher stray rate does not by itself prove visible wisps (the adversarial model also draws more of the true edges the headline misses; EdgeN 0.94 against 0.84).

### Section 75, R4 result: warm-start adversarial (`diag_e75b/log_val.txt`; validation, 500 triplets; AMT-S_gan_warm = 8,000 steps from the headline, lr 2e-5, adv 0.03; last.pth)
PSNR / Chamfer / EdgeF / stray: head 30.938 / 6.83 / 0.8778 / 0.0567; adv 0.03 30.554 / 4.79 / 0.8935 / 0.0802; interpolation alpha 0.25 / 0.5 / 0.75: 30.875 / 5.82 / 0.8877 / 0.0606, 30.774 / 5.26 / 0.8922 / 0.0667, 30.668 / 4.97 / 0.8945 / 0.0715; **warm 30.607 / 5.06 / 0.8937 / 0.0766**. Warm minus head (95% CI): PSNR -0.331 [-0.364, -0.302], Chamfer -1.77 [-2.52, -1.20], stray +0.0198 [+0.0171, +0.0224].
**Scoring.** Prediction (null: at the same Chamfer, stray within +-0.003 of the interpolation's) FAILS in the unfavourable direction: at Chamfer within 0.3 of warm (5.06), alpha 0.75 (4.97) has stray 0.0715 and PSNR 30.668, alpha 0.5 (5.26) has 0.0667 and 30.774; warm has stray +0.005 to +0.010 higher and PSNR 0.06 to 0.17 dB lower. **Decision rule:** not a better trade-off; the short adversarial phase is dominated by simply averaging the headline and the adversarial weights. NEGATIVE; no test evaluation and no human-check candidate. Validation only, one seed.

### Section 75, R1 and R2 result: E2b (external SEA-RAFT flow in the loop) replicates in 3 of 3 seeds (`diag_e75_flow_s1/`, `diag_e75_flow_s2/`, seed 0 in `diag_e74/`; checkpoints `runs/AMT-S_flow{,_s1,_s2}/best.pth` by validation PSNR at lam 0.5; lam 0.5 chosen on validation in all three; test 2,000 triplets; paired against the AMT-S headline at scale 1, seed 0, `diag_blend/scale_blend_head.npz`: 29.255 overall, level 2 25.908, hard 20.845)
| E2b with injection minus headline | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| all PSNR | +0.253 [+0.202, +0.306] | +0.268 [+0.221, +0.320] | +0.241 [+0.190, +0.293] |
| level 2 PSNR | +0.647 [+0.519, +0.790] | +0.677 [+0.549, +0.822] | +0.629 [+0.500, +0.771] |
| hard slice PSNR | +0.377 [+0.227, +0.532] | +0.408 [+0.264, +0.560] | +0.373 [+0.223, +0.525] |
| LPIPS (all) | -0.0050 | -0.0049 | -0.0047 |
| Chamfer (all) | -0.37 | -0.33 | -0.12 |
Level 0: +0.004 / +0.025 / -0.007 (no change). Raw PSNR of E2b with injection: 29.508 / 29.524 / 29.496; hard slice 21.221 / 21.252 / 21.218; the half-size run on the same E2b models is higher on the hard slice (21.58 / 21.61 / 21.62) but worse on LPIPS (0.0621 / 0.0622 / 0.0624 against 0.0535 / 0.0536 / 0.0538) and on Chamfer.
**Scoring.** Prediction (both new seeds: level 2 >= +0.4 dB and hard slice >= +0.2 dB): HOLDS (level 2 +0.677 and +0.629; hard +0.408 and +0.373). **Decision rule met:** hard-slice gain > 0.2 dB with the paired CI excluding zero in all three seeds, so "the external flow helps large motion after fine-tuning" is stated as REPLICATED (mean over seeds: all +0.254, level 2 +0.651, hard +0.386, LPIPS -0.0049). Caveats: the reference is the seed-0 headline for all three (only that run has the per-triplet level split), so seed-to-seed variation of the headline is not in the CIs; inference needs SEA-RAFT flows (extra cost); it does not beat the half-size rule on the hard slice (-0.36), and stacking the two adds only +0.03 dB (section 74). Process note: a first comparison used `diag_e74/scale_blend_head.npz`, which is the AMT-L file (29.404), not the AMT-S headline; caught because seed 0 did not reproduce its logged +0.647; the correct AMT-S reference is `diag_blend/scale_blend_head.npz`. `scripts/analysis/compare_npz.py` does the paired comparison.

### Section 75, R3 result: training with 384 px crops (`diag_e75_crop384/`; `runs/AMT-S_crop384/last.pth`, seed 0, one change from the headline: crop 384 instead of 256; test 2,000 triplets; paired against the AMT-S headline `diag_blend/scale_blend_head.npz`; blend parameters chosen on validation: (t0 8, w 16), policy tau 10)
| crop384 minus headline | scale 1 | half-size policy | motion-map blend |
|---|---|---|---|
| all PSNR | +0.144 [+0.120, +0.169] (29.399 vs 29.255) | +0.029 [+0.002, +0.053] | +0.109 [+0.091, +0.129] (29.625 vs 29.516) |
| level 2 | +0.332 [+0.266, +0.409] | +0.035 [-0.020, +0.088] | +0.231 [+0.180, +0.292] |
| hard slice | +0.305 [+0.229, +0.389] | +0.102 [+0.045, +0.159] | +0.218 [+0.161, +0.281] |
| LPIPS / Chamfer (all) | -0.0027 / -0.10 | -0.0012 / -0.22 | -0.0009 / +0.43 |
Raw (scale 1): PSNR 29.399, LPIPS 0.0558, Chamfer 7.64, EdgeF 0.844, levels 31.94 / 29.04 / 26.24, hard 21.15 (headline 29.255, 0.0585, 7.70, 0.844, 31.91 / 28.92 / 25.91, 20.85).
**Scoring.** Predictions: level 2 and hard slice +0.1 to +0.3 dB: level 2 +0.332 (slightly above the range), hard +0.305 (at the top); overall within +-0.05 dB: FAILS in the favourable direction (+0.144); LPIPS and Chamfer unchanged: both better (-0.0027, -0.10). **Decision rule met:** level-2 gain has a CI excluding zero and overall PSNR, LPIPS and Chamfer are not worse. The gain shrinks once the half-size input is used (blend +0.109, policy +0.029: the two fixes overlap again) so the new recipe's value is at scale 1 and as a better base for the blend. **Not yet claimable:** one seed, and the confound recorded before the run (2.25x the pixels per step) is untested. At scale 1 AMT-S with 384 crops (29.399) now equals AMT-L's headline at scale 1 (29.404).

### Section 75, round 4 (pre-registered 2026-11-09 before launch; `experiments/drivers/driver18.sh`; AMT-S, headline recipe otherwise)
**Questions.** (1) Is the crop-384 gain caused by the crop size or by the 2.25x pixels per step? (2) Does it replicate? (3) Does a larger crop help more?
**Arms (one change each from the headline).** C1: batch 18 with 256 crops (`AMT-S_bs18c256`; the same pixels per step as batch 8 with 384 crops, 1.18M, but small crops). C2, C3: crop 384 with seeds 1 and 2 (`AMT-S_crop384_s1`, `_s2`), paired with the headline seeds 1 and 2 (`AMT-S_head_s1`, `_s2`, evaluated here at scale 1, half-size and blend for the first time with the same script, which also removes the single-headline-seed caveat for seed 1 and 2 comparisons). C4: crop 512, batch 8 (`AMT-S_crop512`).
**Predictions.** P-C1: the pixel-volume control recovers less than half of the crop-384 gain at scale 1 (overall PSNR gain over the headline below +0.07 dB and level-2 gain below +0.17 dB), i.e. crop size matters, not just data per step. P-C2/C3: crop 384 beats the same-seed headline at scale 1 by at least +0.08 dB overall and +0.2 dB at level 2 with CIs excluding zero in both seeds. P-C4: crop 512 gives a level-2 gain at least as large as crop 384's (+0.33 dB), overall within +-0.1 dB of crop 384; if it is lower, the effect saturates at about 384.
**Decision rules.** "Larger training crops improve large motion" is stated only if P-C1 holds (the control does not explain the gain) AND both new seeds satisfy P-C2/C3; if the control recovers at least half the gain, the honest claim is "more pixels per step", not crop size. Selection of 384 versus 512 would use the 500 validation triplets, not the test set.

### Section 75, round 4, interim results (2026-11-09 22:00; `diag_e75_bs18c256/`, `diag_e75_crop384_s1/`; test 2,000 triplets, scale 1; paired against the seed-0 AMT-S headline `diag_blend/scale_blend_head.npz` for now; the same-seed headline references `head_s1/head_s2` and the seed-2 and 512 runs are still pending)
| scale 1, minus headline | crop 384 seed 0 | crop 384 seed 1 | control: batch 18, 256 crops |
|---|---|---|---|
| all PSNR | +0.144 [+0.120, +0.169] | +0.137 [+0.115, +0.162] | +0.065 [+0.048, +0.081] |
| level 2 | +0.332 [+0.266, +0.409] | +0.345 [+0.277, +0.422] | +0.135 [+0.090, +0.183] |
| hard slice | +0.305 [+0.229, +0.389] | +0.301 [+0.222, +0.394] | +0.143 [+0.094, +0.195] |
| LPIPS / Chamfer (all) | -0.0027 / -0.10 | -0.0030 / +0.11 | -0.0011 / +0.07 |
Control minus crop 384 seed 0: all -0.079 [-0.098, -0.062], level 2 -0.197 [-0.249, -0.151], hard -0.162 [-0.235, -0.094].
**Scoring so far.** P-C1 (the control recovers less than half of the crop-384 gain: overall below +0.07, level 2 below +0.17): HOLDS, narrowly (+0.065, +0.135; 45% and 41% of the crop-384 gain). So the pixel-volume confound explains roughly 40 to 45% of the gain, and crop size itself adds a further, significant part (crop 384 beats the control by +0.079 overall, +0.197 level 2). Seed 1 of crop 384 is consistent with seed 0 (but P-C2/C3 is judged against the same-seed headline, pending). **Provisional wording, not yet a claim:** larger training crops help large motion, partly through more pixels per step and partly through the crop size itself. Pending: seed 2, same-seed headlines, crop 512.

Execution note (2026-11-09 22:30): the crop-512 run (17.7 GB) and the crop-384 seed-2 run (9.7 GB) together filled the 32 GB card (31.5 GB used with the desktop) and both fell to 0.8 and 1.1 steps/s (3.2 steps/s before). I stopped the crop-512 run at about step 2,500; the driver then evaluated its partial checkpoint and wrote a "crop512 eval done" line, which I stopped, deleted and marked INVALID in `overnight/queue18.log`. The partial run is kept as `runs/AMT-S_crop512_PARTIAL_killed_at_step2500_DO_NOT_USE` and is not used anywhere. Crop 512 is rerun from scratch by `experiments/drivers/driver19.sh` after seed 2 finishes. Lesson: sum the peak memory of side-by-side jobs plus about 3 GB for the desktop before launching.

### Section 75, round 4 result: larger training crops (384) replicate in 3 of 3 seeds (`diag_e75_crop384{,_s1,_s2}/`, same-seed headline references `diag_e75_head_s1/`, `diag_e75_head_s2/`, seed-0 headline `diag_blend/`; test 2,000 triplets; AMT-S, scale 1 unless stated)
Same-seed headlines at scale 1 (PSNR / LPIPS / Chamfer / level 2 / hard): seed 0 29.255 / 0.0585 / 7.70 / 25.91 / 20.85; seed 1 29.274 / 0.0584 / 8.18 / 25.97 / 20.88; seed 2 29.235 / 0.0582 / 8.31 / 25.90 / 20.85 (seed spread of the headline 0.04 dB).
| crop 384 minus the same-seed headline, scale 1 | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| all PSNR | +0.144 [+0.120, +0.169] | +0.119 [+0.097, +0.141] | +0.166 [+0.143, +0.190] | +0.143 |
| level 2 | +0.332 [+0.266, +0.409] | +0.287 [+0.231, +0.345] | +0.343 [+0.282, +0.413] | +0.321 |
| hard slice | +0.305 [+0.229, +0.389] | +0.264 [+0.184, +0.361] | +0.287 [+0.208, +0.376] | +0.285 |
| LPIPS / Chamfer | -0.0027 / -0.10 | -0.0029 / -0.20 | -0.0028 / -0.52 | |
**With the half-size inputs the gain is not consistent.** Per-triplet half-size rule, crop 384 minus same-seed headline (all PSNR): seed 0 +0.029, seed 1 +0.051, seed 2 +0.075 (small but positive). Motion-map blend (parameters re-chosen on validation per model): seed 0 +0.109, seed 1 -0.035 [-0.054, -0.016], seed 2 +0.173; seed 1 chose a much smaller mask (mean mask share 0.067 against 0.150 and 0.150 for crop 384 seeds 0 and 2) so the blend result depends on the validation choice.
**Scoring.** P-C1 HOLDS (the pixel-volume control, batch 18 with 256 crops, recovers 45% / 41% / 47% of the seed-0 gain overall / level 2 / hard; one seed). P-C2/C3 HOLD: both new seeds gain at least +0.08 dB overall and +0.2 dB at level 2 over the same-seed headline with CIs excluding zero (+0.119 / +0.287 and +0.166 / +0.343). **Decision rule met:** "larger training crops improve large motion at normal input size" is stated as REPLICATED (3 of 3 seeds, mean +0.14 dB overall, +0.32 dB level 2, +0.29 dB hard slice, LPIPS 0.0028 lower, Chamfer lower). The honest wording is "partly through more pixels per step (the control recovers about 45%), partly through the crop size itself". NOT claimed: that crop 384 improves the final pipeline with the half-size blend (inconsistent, see above); that it transfers to AMT-L or AMT-G (not run); that 384 is the best crop (512 is running: `driver19.sh`). The control has one seed.

### Section 75, round 4: crop 512 (seed 0; `diag_e75_crop512/`, rerun after the memory incident above; test 2,000 triplets, scale 1; blend (t0 24, w 8), policy tau 15)
Raw (scale 1): PSNR 29.457, LPIPS 0.0549, Chamfer 7.53, EdgeF 0.845, levels 31.95 / 29.08 / 26.38, hard 21.26. Minus the seed-0 headline: all +0.201 [+0.173, +0.231], level 0 +0.041, level 1 +0.162, level 2 +0.471 [+0.388, +0.561], hard +0.419 [+0.316, +0.539], LPIPS -0.0036, Chamfer -0.22. Minus crop 384 seed 0: all +0.057 [+0.042, +0.075], level 2 +0.139 [+0.093, +0.185], hard +0.115 [+0.057, +0.176].
**Scoring.** P-C4 (level 2 at least as large as crop 384's +0.33; overall within +-0.1 of crop 384): HOLDS (+0.471; +0.057). Larger crops keep helping up to 512; no saturation at 384. 512 is close to the full frame height (frames are 960x540), so it is about the largest square crop. Not yet claimable: one seed; 4x the pixels per step of the headline, and the pixel-volume control (batch 32, 256 crops) has not been run for 512 (the 2.25x control at 384 recovered about 45% of the gain, so a larger share is expected here).

### Section 75, round 5 (pre-registered 2026-11-10 before launch; `experiments/drivers/driver20.sh`; one job at a time, since crop 512 uses 17.7 GB of the 32 GB card)
Arms: D1, D2: crop 512 with seeds 1 and 2 (`AMT-S_crop512_s1`, `_s2`); D3: pixel-volume control for 512, batch 32 with 256 crops (`AMT-S_bs32c256`; 8.4M pixels per step, the same as batch 8 with 512 crops... 32 x 256^2 = 2.10M = 8 x 512^2). Evaluation as in round 4 (`scale_blend.py`, same-seed headlines `head_s1`, `head_s2` already evaluated).
**Predictions.** P-D1/D2: each new seed gains at least +0.15 dB overall and +0.35 dB at level 2 over the same-seed headline, CIs excluding zero. P-D3: the control recovers between 35% and 65% of the crop-512 seed-0 gain (overall +0.07 to +0.13, level 2 +0.16 to +0.31); i.e. the pixel-volume share is larger than for 384.
**Decision rules.** "Crop 512 improves large motion at normal input size" is stated as replicated only if P-D1 and P-D2 hold. The crop-size part is claimed only if the control recovers less than half of the gain; if it recovers half or more, the wording becomes "more pixels per step". The best crop for the final recipe is chosen between 384 and 512 on the 500 validation triplets (validation PSNR at scale 1: 31.056 / 31.109 for seed 0), then confirmed once on the test set.

### Section 75, round 5 interim result: crop 512 replicates in 3 of 3 seeds (`diag_e75_crop512{,_s1,_s2}/`; same-seed headlines `diag_blend/`, `diag_e75_head_s1/`, `diag_e75_head_s2/`; test 2,000 triplets; the pixel-volume control for 512 is still being evaluated)
| crop 512 minus the same-seed headline, scale 1 | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| all PSNR | +0.201 [+0.173, +0.231] | +0.165 [+0.138, +0.192] | +0.224 [+0.195, +0.255] | +0.197 |
| level 2 | +0.471 [+0.388, +0.561] | +0.402 [+0.331, +0.480] | +0.474 [+0.395, +0.561] | +0.449 |
| hard slice | +0.419 [+0.316, +0.539] | +0.322 [+0.222, +0.431] | +0.399 [+0.298, +0.510] | +0.380 |
| LPIPS / Chamfer | -0.0036 / -0.22 | -0.0038 / -0.53 | -0.0035 / -0.47 | |
Raw scale-1 PSNR 29.457 / 29.439 / 29.459 (headline 29.255 / 29.274 / 29.235; crop 384 29.399 / 29.393 / 29.401).
**Interaction with the half-size inputs (all PSNR, crop 512 minus same-seed headline).** Per-triplet half-size rule: -0.005 / +0.004 / +0.046 (about zero: the larger crop absorbs the rule). Motion-map blend (parameters re-chosen on validation per model; mask share 0.073 / 0.112 / 0.113): +0.041 [+0.019, +0.064] / +0.055 [+0.036, +0.074] / +0.146 [+0.124, +0.168], consistently positive, unlike crop 384 (+0.109 / -0.035 / +0.173). Pipeline PSNR with the blend: crop 512 29.557 / 29.577 / 29.596 (mean 29.577) against the headline pipeline 29.516 / 29.522 / 29.450 (mean 29.496) and the published model 28.880.
**Scoring.** P-D1 and P-D2 (each new seed at least +0.15 dB overall and +0.35 dB at level 2 over its same-seed headline, CIs excluding zero): HOLD (seed 1 +0.165 / +0.402; seed 2 +0.224 / +0.474). First part of the decision rule met. **Pending:** P-D3 (pixel-volume control `AMT-S_bs32c256`, batch 32 with 256 crops) decides how much of the gain may be credited to the crop size rather than to pixels per step.

### Section 75, round 5 result: the pixel-volume control for crop 512 (`diag_e75_bs32c256/`; `AMT-S_bs32c256` = batch 32 with 256 crops, 2.10M pixels per step, the same as batch 8 with 512 crops; seed 0; test 2,000 triplets, scale 1; blend (t0 16, w 8))
Raw: PSNR 29.361, LPIPS 0.0567, Chamfer 8.13, EdgeF 0.844, levels 31.93 / 29.02 / 26.13, hard 21.03. Minus the seed-0 headline: all +0.106 [+0.084, +0.128], level 2 +0.226 [+0.167, +0.289], hard +0.185 [+0.138, +0.237], LPIPS -0.0018, Chamfer +0.18. Minus crop 512 seed 0: all -0.095 [-0.118, -0.073], level 2 -0.245 [-0.307, -0.184], hard -0.234 [-0.328, -0.147], LPIPS +0.0018, Chamfer +0.43.
**Scoring.** P-D3 (the control recovers 35% to 65% of the crop-512 gain: overall +0.07 to +0.13, level 2 +0.16 to +0.31): HOLDS (+0.106 = 53%; +0.226 = 48%; hard +0.185 = 44%). **Decision rule:** the crop-size part is claimed only if the control recovers less than half; here it is 53% overall and 48% / 44% at level 2 / on the hard slice, i.e. right at half. **Wording used from here on: about half of the crop-512 gain comes from more pixels per step and about half from the crop size itself** (crop 512 beats the pixel-matched control by +0.095 dB overall and +0.245 dB at level 2, CIs excluding zero); the claim is not "crop size alone". One seed for the control (it is not needed per seed: it only apportions the seed-0 gain). The recipe is adopted as the better training setting either way: both ingredients are part of "train on 512 crops, batch 8".

### Section 75, round 6 (pre-registered 2026-11-10 before launch; `experiments/drivers/driver21.sh`): does the larger-crop recipe transfer to AMT-L and AMT-G?
Same recipe as the headline fine-tunes of those sizes (`AMT-L_head_s0`, `AMT-G_head_s0`: LPIPS-VGG x1, lr 4e-5, 30,000 steps, batch 8, seed 0, `last.pth`; trained on the rented A100, not on this machine) with the crop enlarged; trained with `finetune_amt_gan2.py --size L|G` (the same recipe with the adversarial term off; the LPIPS weight is re-calibrated at step 0 as before). **Memory constraint (32 GB card, peak memory of the headline runs: L 5.9 GB, G 9.0 GB at crop 256, scaling about with the pixel count):** AMT-L at crop 512 (about 24 GB) fits; AMT-G at crop 512 (about 36 GB) does NOT, so AMT-G uses crop 384 (about 20 GB). Two differences from "the same recipe at every size" are therefore recorded: the crop differs between L (512) and G (384), and training ran on a different GPU than the headline runs. One seed each. Jobs run one at a time.
Arms: F1 `AMT-L_crop512` (vs `AMT-L_head_s0`: scale 1 29.404, blend 29.566, `diag_e74/scale_blend_head.npz`); F2 `AMT-G_crop384` (vs `AMT-G_head_s0`: scale 1 29.523, blend 29.847, `diag_e74/G/scale_blend_head.npz`). Evaluation with `scale_blend.py --size L|G` (blend parameters re-chosen on the 500 validation triplets, as for the headline), paired per triplet.
**Predictions.** P-F1: AMT-L with 512 crops gains at least +0.10 dB overall and +0.25 dB at level 2 at scale 1 over its headline (AMT-S with 512 crops: +0.20 / +0.45; larger models have more capacity and may gain less), CI excluding zero. P-F2: AMT-G with 384 crops gains at least +0.08 dB overall and +0.20 dB at level 2 at scale 1 (AMT-S with 384 crops: +0.14 / +0.32). LPIPS not worse by more than 0.001, Chamfer not worse by more than 0.3 in both.
**Decision rules.** "The larger-crop recipe transfers to size X" is stated per size only if the thresholds hold with CIs excluding zero and LPIPS / Chamfer are not worse. One seed per size is stated as a limit. A transfer failure is reported as such. The final table of the report then uses, per size, whichever of (headline, larger crop) wins on the 500 validation triplets, confirmed once on the test set.

### Section 75, round 7 (pre-registered 2026-11-10 before launch; `experiments/drivers/driver22.sh`): a stray-edge penalty against the wisps of the adversarial mode (answer to a peer review that asked for a line-aware loss specific to hand-drawn animation)
**Peer feedback (pasted by the team member, 2026-11-10):** strengths named: pre-registration, multiple seeds, a second unseen source, LPIPS and DISTS, the finding that plain fine-tuning blurs lines and a perceptual term fixes it. Weaknesses: the core method is standard; the human evaluation is only a pilot; the unsolved cases are not addressed. Suggestions: expand the human evaluation significantly, clarify the novelty, and develop a line-aware perceptual loss specific to hand-drawn animation. **What the log already says about this:** a distance-transform line-proximity loss is prior art (EISAI, ECCV 2022; section 43/46 entries) and we implemented and tested one (`line_proximity`): alone it was worse than LPIPS on every metric (PSNR 29.048, LPIPS 0.0739, Chamfer 11.89 at x1 against LPIPS-VGG 29.106 / 0.0607 / 8.41), and at x3 it collapsed (PSNR 24.13). It was never combined with the adversarial term, and we now have a measured failure to target: the adversarial mode has about 37% more stray edge pixels than the headline (section 75, stray-edge diagnostic).
**Term.** `stray_penalty` (`models/frame_interp/line_loss.py`): the precision half of `line_proximity` only: Sobel soft edges of the prediction weighted by the truncated distance (cap 8 px) to the nearest target edge, averaged. It never asks for more edges, so unlike the recall half it cannot reward adding lines. Unit test: aligned line 0.0009, far wisp 0.0191, 4 px shift 0.0108, blurred line 0.0049. Weight = stray_mult x (mean base loss) / (mean term) at step 0, as for the other terms (`scripts/finetune_amt_gan2.py --stray_mult`).
**Arms (AMT-S, seed 0, headline recipe: LPIPS-VGG x1, lr 4e-5, 30,000 steps, batch 8, crop 256, `last.pth`).** K1 `AMT-S_lp_stray1`: LPIPS + stray x1, no adversarial term. K2 `AMT-S_adv_stray1`: LPIPS + adversarial 0.03 + stray x1. K3 `AMT-S_adv_stray3`: LPIPS + adversarial 0.03 + stray x3. Baselines already evaluated on the same 500 validation triplets (section 75, stage 1): head, adv 0.03, interpolations alpha 0.25 / 0.5 / 0.75 (validation PSNR / Chamfer / stray: 30.938 / 6.83 / 0.0567; 30.554 / 4.79 / 0.0802; 30.875 / 5.82 / 0.0606; 30.774 / 5.26 / 0.0667; 30.668 / 4.97 / 0.0715). Crop 256 is kept so the comparison with the interpolation curve is like for like.
**Predictions.** P-K1: the stray term alone lowers the stray rate by at least 0.003 below head (<= 0.0537) at a PSNR cost of at most 0.1 dB, and Chamfer changes by less than 0.5. P-K2: with the adversarial term the stray rate is at least 0.008 lower than adv 0.03's (<= 0.0722) while Chamfer stays <= 5.3 (within 0.5 of adv 0.03's 4.79). P-K3: the larger weight lowers the stray rate further and costs more Chamfer and PSNR, with no collapse (validation PSNR within 1 dB of head).
**Decision rules.** "The stray penalty gives a better sharpness / stray-edge trade-off than interpolating the weights" is stated only if, on validation, an arm with Chamfer within 0.3 of an interpolation point has a stray rate lower by >= 0.003 with the paired CI excluding zero and PSNR not lower. If so: test-set evaluation (`stray_edges.py --split test`) and a candidate for the human check; **no claim that it looks better without raters**. If not: negative, reported. Whatever happens, this is framed as an extension (precision half of a published loss, aimed at a measured failure of the adversarial mode), not as a new loss family.

### Section 75, round 6 result F1: AMT-L with 512 crops (`diag_e75_AMT-L_crop512/`; `runs/AMT-L_crop512/last.pth`, seed 0, trained on this machine at 24.0 GB, 2.3 steps/s; test 2,000 triplets; paired against the AMT-L headline `AMT-L_head_s0` trained on the rented A100, `diag_e74/scale_blend_head.npz`; blend (t0 24, w 8), policy tau 20)
Raw: scale 1 PSNR 29.637, LPIPS 0.0530, Chamfer 8.13, EdgeF 0.846, levels 32.08 / 29.29 / 26.59, hard 21.35 (headline 29.404, 0.0576, 8.53, 0.843, 31.99 / 29.15 / 26.05, 20.90); half-size policy 29.667; blend 29.745, LPIPS 0.0521, Chamfer 8.56 (headline blend 29.566, 0.0555, 8.74).
| AMT-L crop 512 minus AMT-L headline | scale 1 | half-size policy | motion-map blend |
|---|---|---|---|
| all PSNR | +0.233 [+0.199, +0.268] | +0.003 [-0.028, +0.034] | +0.179 [+0.153, +0.206] |
| level 2 | +0.540 [+0.450, +0.640] | -0.171 [-0.256, -0.089] | +0.401 [+0.333, +0.471] |
| hard slice | +0.454 [+0.327, +0.599] | -0.217 [-0.318, -0.123] | +0.310 [+0.220, +0.414] |
| LPIPS (all) | -0.0046 | -0.0035 | -0.0033 |
**Scoring.** P-F1 (overall >= +0.10 and level 2 >= +0.25 at scale 1, CIs excluding zero; LPIPS not worse by more than 0.001; Chamfer not worse by more than 0.3): HOLDS (+0.233, +0.540; LPIPS -0.0046; Chamfer 8.13 against 8.53). **Decision rule met: the larger-crop recipe transfers to AMT-L** (one seed; the headline was trained on a different GPU, an A100, which is recorded as a caveat). As for AMT-S, the half-size rule adds nothing on top of the larger crop (+0.003), and the blend still adds a small amount (+0.108 over scale 1). Final-pipeline numbers for AMT-L (crop 512 plus blend; published in brackets): PSNR 29.745 [28.949], LPIPS 0.0521 [0.0720], Chamfer 8.56 [10.65], i.e. +0.80 dB and 28% lower LPIPS than the published model.

### Section 75, queue change and round 8 (pre-registered 2026-11-10 before launch; `experiments/drivers/driver23.sh`)
**AMT-G with 384 crops is dropped from the queue (decision 2026-11-10, user asked whether it is needed).** Reasons: about 8 hours of the 32 GB card for a single seed at a different crop (384) from AMT-S and AMT-L (512), so it would not be the same recipe anyway; the transfer question is already answered at AMT-L; the AMT-G headline pipeline (+0.78 dB over published, section 74) exists. It can be run later if the card is idle. The report will say the larger-crop recipe was tested on AMT-S (3 seeds) and AMT-L (1 seed).
**Round 8: do the two replicated large-motion fixes stack? External-flow fine-tune with 512 crops** (`AMT-S_flow_crop512`, seed 0: `finetune_amt_flow.py --crop 512`, otherwise as E2b: lam 0.5 with probability 0.7, LPIPS-VGG x1, lr 4e-5, 30,000 steps, batch 8; best.pth by validation PSNR at lam 0.5; injection with lam chosen on validation, `flow_inject_e73.py`). Reference: crop 512 alone, seed 0, scale 1 (`diag_e75_crop512/scale_blend_crop512.npz`: 29.457, level 2 26.38, hard 21.26) and E2b alone (29.508, level 2 26.56, hard 21.22). **Prediction:** the two overlap (as the half-size rule and E2b did in section 74): the combined model gains at most +0.15 dB at level 2 and at most +0.15 dB on the hard slice over crop 512 alone. **Decision rule:** "the external flow adds to the larger crop" is stated only if the hard-slice gain over crop 512 alone is >= +0.2 dB with the paired CI excluding zero and overall PSNR is not lower; otherwise reported as overlap (the crop 512 recipe stays the simpler recommendation, since it needs no SEA-RAFT at inference). One seed; no claim beyond it.

### Section 75, round 7 result: the stray-edge penalty (`diag_e76/log_val.txt`; AMT-S, seed 0, validation 500 triplets, `last.pth`; same evaluation as section 75 stage 1)
PSNR / LPIPS / Chamfer / EdgeF / EdgeN / stray: head 30.938 / 0.0460 / 6.83 / 0.8779 / 0.865 / 0.0567; adv 0.03 30.554 / 0.0426 / 4.79 / 0.8935 / 0.966 / 0.0802; interpolation 0.25 / 0.5 / 0.75: 30.875 / 0.0439 / 5.82 / 0.8877 / 0.898 / 0.0606, 30.774 / 0.0429 / 5.26 / 0.8922 / 0.923 / 0.0667, 30.668 / 0.0425 / 4.97 / 0.8945 / 0.943 / 0.0715; **K1** (LPIPS + stray x1) 30.690 / 0.0598 / 9.44 / 0.8520 / 0.793 / 0.0485; **K2** (adv 0.03 + stray x1) 30.669 / 0.0446 / 5.34 / 0.8899 / 0.909 / 0.0626; **K3** (adv 0.03 + stray x3) 30.301 / 0.0649 / 9.50 / 0.8487 / 0.788 / 0.0450. Minus head (95% CI): K1 PSNR -0.248 [-0.306, -0.195], Chamfer +2.61 [+1.80, +3.50], EdgeF -0.0259, stray -0.0083 [-0.0105, -0.0059]; K2 PSNR -0.269 [-0.303, -0.236], Chamfer -1.49 [-2.51, -0.82], EdgeF +0.0121, stray +0.0059 [+0.0025, +0.0085]; K3 PSNR -0.637, Chamfer +2.81, stray -0.0106.
**Scoring.** P-K1 (stray rate >= 0.003 below head at <= 0.1 dB PSNR cost, Chamfer change < 0.5): FAILS (stray -0.0083 as predicted, but PSNR -0.248 and Chamfer +2.61): the model lowers its stray rate by drawing fewer edges (EdgeN 0.865 to 0.793; EdgeF and LPIPS worse), i.e. it deletes lines; the precision-only term can be gamed in the same way as Chamfer. P-K2 (stray >= 0.008 below adv 0.03's and Chamfer <= 5.3): PARTLY: stray 0.0626 against 0.0802 (-0.0176) holds; Chamfer 5.34 misses by 0.04. P-K3 (larger weight lowers stray further and costs more, no collapse): HOLDS (stray 0.0450, PSNR -0.64 from head, Chamfer 9.50; but with fewer edges, EdgeN 0.788, LPIPS 0.0649). **Decision rule:** an arm within 0.3 of an interpolation point's Chamfer needs a stray rate lower by >= 0.003 with PSNR not lower. K2 (Chamfer 5.34) against alpha 0.5 (5.26): stray 0.0626 against 0.0667 (-0.0041), but PSNR 30.669 against 30.774 (-0.105, lower) so the rule is NOT met; against alpha 0.75 (4.97, Chamfer difference 0.37 outside the window) K2 has equal PSNR (30.669 against 30.668) and a lower stray rate (-0.0089) but higher Chamfer (+0.37). **Conclusion: NEGATIVE.** K2 sits at a different point of the same sharpness / stray-edge / PSNR trade-off, not clearly beyond it; the stray penalty alone (K1, K3) is gamed by deleting lines. No test evaluation, no human-check candidate. Lesson: a precision-only line term needs a recall counterpart (the published line-proximity loss has both, and was worse than LPIPS in section 43/49); a single seed; the weights tried were x1 and x3 only.

### Section 75, round 8 result: external-flow fine-tune with 512 crops (`diag_e77/`; `runs/AMT-S_flow_crop512/best.pth` by validation PSNR at lam 0.5; seed 0; lam 0.5 chosen on validation (0: 31.041, 0.25: 31.124, 0.5: 31.191, 1.0: 30.769); test 2,000 triplets; reference crop 512 alone `diag_e75_crop512/scale_blend_crop512.npz` and the seed-0 headline)
Raw (injection pass): PSNR 29.619, LPIPS 0.0525, Chamfer 7.70, EdgeF 0.846, levels 31.98 / 29.21 / 26.76, hard 21.37; without injection (scale 1) 29.386; half-size 29.608. **Minus crop 512 alone (scale 1, 29.457):** all +0.163 [+0.129, +0.201], level 0 +0.035, level 1 +0.130, level 2 +0.379 [+0.286, +0.485], hard +0.106 [+0.005, +0.215], LPIPS -0.0024, Chamfer +0.02. Minus crop 512 + blend (29.557): all +0.062 [+0.030, +0.096], level 2 +0.100 [+0.014, +0.195], hard -0.120 [-0.213, -0.027], LPIPS -0.0010, Chamfer -0.25. Minus the seed-0 headline at scale 1: all +0.364 [+0.317, +0.416].
**Scoring.** Prediction (at most +0.15 dB at level 2 and at most +0.15 dB on the hard slice over crop 512 alone, i.e. the fixes overlap): level 2 FAILS (+0.379), hard slice holds (+0.106). **Decision rule** (stacking stated only if hard-slice gain >= +0.2 dB with the CI excluding zero and overall PSNR not lower): NOT met (+0.106, CI lower bound +0.005). Descriptive: the two fixes partly stack on the hardest class and overall (level 2 +0.38, all +0.16) and barely on the 200-triplet hard slice. Best single-pass PSNR of record for AMT-S (29.619; published 28.880, +0.74 dB; LPIPS 0.0525 against 0.0725, 28% lower) at the cost of running SEA-RAFT at inference; one seed, so no claim until the seeds below.

### Section 75, round 9 (pre-registered 2026-11-10 before launch; `experiments/drivers/driver24.sh`): seeds 1 and 2 of the external-flow fine-tune with 512 crops
`AMT-S_flow_crop512_s1`, `_s2` (otherwise identical to the seed-0 run), evaluated with `flow_inject_e73.py` (lam chosen on validation per model) and paired per triplet against crop 512 alone of the same seed (`diag_e75_crop512_s1`, `_s2`). **Prediction:** level 2 gain over crop 512 alone is +0.25 to +0.5 dB and the overall gain +0.10 to +0.25 dB in both seeds; the hard-slice gain stays below +0.2 dB. **Decision rule:** "the external flow adds to the larger crop on the hardest class" is stated only if the level-2 gain is >= +0.2 dB with the paired CI excluding zero and overall PSNR is not lower in ALL THREE seeds (0, 1, 2); the statement about the 200-triplet hard slice is made only with the same condition. Otherwise reported as seed-dependent. The simpler recommendation (crop 512 alone, no SEA-RAFT at inference) stands unless this holds.

### Section 75, human check version 3 (pre-registered 2026-11-10, before any rating is collected; `scripts/human_check/make_rating_page_v3.py`; page and images OUTSIDE the repository: `CSC490/human_check_v3/` and `CSC490/human_check_v3.zip`, 43.9 MB; frames are copyrighted, coursework only, never published; per-triplet scores `diag_e78/eval_atd_S.csv`)
Response to the peer review (the human evaluation is only a pilot). Same design as version 2 (section 71): blind two-alternative choice with "no difference", crops of 192x108 px around the annotated motion region shown 3x enlarged next to the real middle frame, left/right randomised per rater, 4 catch trials (real frame against a blurred copy), 84 pairs of which each rater sees 30 (about five minutes). **What changed:** the FINAL pipeline is AMT-S fine-tuned with 512 crops plus the half-size blend ((t0 24, w 8) chosen on validation; seed 0; no adversarial term); the visible-difference group H is the pairs with the largest DISTS gap, published (or headline) minus crop 512 at scale 1 (28.880 / 0.0656 DISTS for published, 29.255 / 0.0469 for the headline, 29.457 / 0.0451 for crop 512 on the 2,000 test triplets). Groups: final_vs_published H (24) and R (24, seeded random), final_vs_headline H (16) and R (16), catch (4). Raters: outside the team, each with a different alias; the answers are returned as a JSON file and analysed with `analyze_ratings.py`.
**Predictions.** P-H1: on final_vs_published H, the final pipeline is chosen in at least 70% of the decisions that are not "no difference". P-H2: on final_vs_published R (random triplets), no clear preference (final wins between 40% and 60% of the non-tie decisions) and more "no difference" answers than in group H. P-H3: on final_vs_headline H, the final pipeline wins at least 55% of the non-tie decisions (the two share the same training recipe apart from the crop size, so a smaller effect than against the published model). P-H4: at least 90% of catch trials are answered correctly.
**Analysis rules.** A rater who fails 2 or more of the catch trials they saw is excluded (reported). The unit of analysis is the rater: each rater's share of wins among non-tie decisions per group, with a 95% bootstrap interval over raters and an exact sign test of the per-rater shares against 50%. A statement of the form "people prefer the final pipeline over the published model on pairs where the metrics predict a visible difference" is made only with at least 5 independent raters outside the team and a sign test p < 0.05; with fewer raters the result stays "pilot". No statement about random triplets or about the headline comparison is made beyond the rule above. Whatever the outcome, all groups are reported, including ties and losses. **Not claimed in advance:** that people prefer the output on typical triplets (the random group R tests it and may show nothing), or anything about the adversarial mode (not in this page).

### Section 75, round 9 result: external flow with 512 crops, seeds 0, 1, 2 (`diag_e77/`, `diag_e77_s1/`, `diag_e77_s2/`; each seed paired with crop 512 alone of the same seed, scale 1; test 2,000 triplets; lam 0.5 chosen on validation in all three seeds)
| injection pass minus crop 512 alone, same seed | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| all PSNR | +0.163 [+0.129, +0.201] | +0.166 [+0.131, +0.204] | +0.138 [+0.106, +0.176] | +0.156 |
| level 2 | +0.379 [+0.286, +0.485] | +0.365 [+0.271, +0.467] | +0.355 [+0.260, +0.455] | +0.366 |
| hard slice | +0.106 [+0.005, +0.215] | +0.179 [+0.065, +0.303] | +0.100 [-0.008, +0.209] | +0.128 |
| LPIPS / Chamfer | -0.0024 / +0.02 | -0.0027 / -0.43 | -0.0025 / -0.70 | |
Raw injection-pass PSNR 29.619 / 29.605 / 29.598 (mean 29.607; crop 512 alone 29.457 / 29.439 / 29.459; crop 512 + blend 29.557 / 29.577 / 29.596; published 28.880), LPIPS 0.0525 / 0.0520 / 0.0521 (published 0.0725), Chamfer 7.70 / 7.37 / 7.25 (published 10.17).
**Scoring.** P (level 2 +0.25 to +0.5 dB, overall +0.10 to +0.25 dB, hard slice below +0.2 dB in both new seeds): HOLDS (seed 1 +0.365 / +0.166 / +0.179; seed 2 +0.355 / +0.138 / +0.100). **Decision rule met for the hardest class:** level-2 gain >= +0.2 dB with the paired CI excluding zero and overall PSNR not lower in all three seeds, so "the external flow adds to the larger crop on the hardest class" is stated as REPLICATED (mean +0.37 dB at level 2, +0.16 dB overall, LPIPS 0.0025 lower). The hard-slice statement is NOT made (the gains +0.11 / +0.18 / +0.10 are below +0.2 and the CI of seed 2 includes zero). Cost: SEA-RAFT flows at inference. Mean pipeline PSNR 29.607 against 28.880 for the published model (+0.73 dB) and 29.577 for crop 512 + blend (+0.03). **Recommendation unchanged in spirit:** crop 512 + blend is the simple pipeline without SEA-RAFT; adding the external flow gives a further gain on the hardest class at the price of an extra network at inference.

### Section 75, round 10 (pre-registered 2026-11-11 before the run): the crop-512 recipe on the second source (Sakuga, 1,009 test triplets, never trained or tuned on; coursework only)
`eval_models.py --dataset sakuga` with published, head_s0 (headline) and crop512 (seed 0, scale 1; no blend, no flow). **Prediction (same pattern as the headline in section 60):** crop 512 against published: DISTS and LPIPS lower (DISTS by at least 0.005), Chamfer lower, EdgeF higher, PSNR about the same (within +-0.3 dB; the PSNR gain did not transfer to Sakuga for the headline); crop 512 against the headline: perceptual scores equal or better, PSNR not lower by more than 0.1 dB. **Decision rule:** "the larger-crop recipe also helps on a second source" is stated only if DISTS and Chamfer are lower than the published model's with paired CIs excluding zero and the PSNR is not lower than the headline's by more than 0.1 dB; otherwise the second-source claim stays with the headline recipe and the failure is reported.

### Section 75, round 10 result: the crop-512 recipe on Sakuga (`diag_e79/log_sakuga.txt`, `eval_sakuga_S.csv`; 1,009 test triplets; AMT-S seed 0, scale 1, no blend, no flow)
PSNR / LPIPS / DISTS / Chamfer / EdgeF / EdgeN: published 23.928 / 0.1874 / 0.1241 / 25.92 / 0.6092 / 0.987; headline 23.945 / 0.1600 / 0.0911 / 21.60 / 0.6233 / 0.871; **crop 512 24.013 / 0.1582 / 0.0901 / 21.16 / 0.6274 / 0.978**. Minus published (95% CI): crop 512 PSNR +0.085 [+0.037, +0.134], LPIPS -0.0293 [-0.0320, -0.0266], DISTS -0.0339 [-0.0355, -0.0323], Chamfer -6.15 [-7.90, -4.71], EdgeF +0.0182 [+0.0150, +0.0219]; headline PSNR +0.017 [-0.022, +0.058], LPIPS -0.0275, DISTS -0.0330, Chamfer -5.82, EdgeF +0.0141. Crop 512 minus headline (point estimates): PSNR +0.068, LPIPS -0.0018, DISTS -0.0010, Chamfer -0.44, EdgeF +0.0041.
**Scoring.** Prediction (crop 512 against published: DISTS lower by at least 0.005, LPIPS and Chamfer lower, EdgeF higher, PSNR within +-0.3 dB; crop 512 against the headline: perceptual scores equal or better, PSNR not lower by more than 0.1): HOLDS (DISTS -0.0339, Chamfer -6.15, PSNR +0.085; against the headline all perceptual scores equal or better, PSNR +0.068). **Decision rule met: the larger-crop recipe also helps on the second source** (DISTS and Chamfer lower than published with CIs excluding zero; PSNR not lower than the headline's). Unlike the headline recipe, crop 512 also gains slightly in PSNR on Sakuga (+0.085, CI excluding zero). One seed, scale 1 only (the blend and the external flow were not evaluated on Sakuga).

## 2026-11-11 — Section 76: a test-time extra pyramid level for AMT ("self-cascade"), pre-registered before any run
**Motivation (from our own results).** AMT's coarsest flow estimate lives on the 1/8 grid with a limited correlation radius, so very large motion is out of reach (sections 59, 70, 73-75). Every fix that worked enlarges the reach: running on a half-size copy (pixel-space blend, which softens lines: Chamfer +0.43 for crop 384, section 75), training on larger crops, or injecting an external SEA-RAFT flow at the coarsest decoder (works only after fine-tuning, and needs a second network at inference). **Idea:** take the flow from the SAME model run on a half-size copy and inject it at the full-size pass's coarsest decoder. This adds one pyramid level at test time, in flow space rather than pixel space, so the full-size pass keeps its detail and lines while starting from a motion estimate with twice the reach. Units check (code read, `networks/blocks/ifrnet.py`): flows are stored in pixels of their own grid and doubled at each upsampling, so the half-size pass's 1/4-level flow is on exactly the full-size pass's 1/8 grid, in the same units, if the full image is padded to a multiple of 32 (no rescaling needed). Script `scripts/diagnostics/self_cascade.py` (the coarse part of the forward pass is the replica used in `flow_inject_e73.py`).
**Prior art (searched 2026-11-11):** the principle of adding pyramid levels at test time for large motion is published: XVFI (ICCV 2021; the number of scales is adjustable at inference), the pyramid-recurrent network of arXiv 2211.03456 (number of levels customisable at test time), FILM (2022; weights shared across scales). Sparse global matching (CVPR 2024) adds a global-matching flow residual for large motion. We did not find a retrofit of an extra level onto a pretrained fixed-pyramid model (AMT) by flow injection, nor a comparison with pixel-space scale blending on animation. **Framing: an adaptation of a published principle to a pretrained fixed-pyramid model, not a new principle.**
**Stage A0 (zero-shot, no training).** Model: AMT-S crop 512, seed 0 (`runs/AMT-S_crop512/last.pth`). Mixing weight lam in {0, 0.25, 0.5, 0.75, 1.0} at the coarsest decoder, chosen on the 500 validation triplets (PSNR); then the 2,000 test triplets: lam 0 (scale 1, same padding) versus the chosen lam, by level and hard slice, paired bootstrap; also compared with crop 512 + blend and with the external-flow model from section 75 (point estimates, different padding).
**Predictions.** P-A0a: validation chooses lam > 0. P-A0b: at the chosen lam, level-2 PSNR gains +0.15 to +0.5 dB over scale 1, overall +0.02 to +0.15 dB. P-A0c: unlike the pixel blend, line distance (Chamfer) is not worse by more than 0.3 and LPIPS not worse by more than 0.001. Confidence moderate: zero-shot injection of SEA-RAFT's flow HURT (section 73), but there the injected flow came from a different network (cosine 0.57 with AMT's own); here it comes from the same network.
**Decision rules.** "A test-time extra pyramid level helps large motion without any training" is stated only if the level-2 gain over scale 1 is >= +0.15 dB with the CI excluding zero and Chamfer and LPIPS are within the tolerances above. "It keeps lines sharper than the pixel blend" only with Chamfer below the blend's at a level-2 PSNR at least equal to the blend's. If A0 fails, stage A1 (fine-tuning with the self-cascade flow in the loop, as E2b did for SEA-RAFT) is pre-registered separately before it runs. One seed (seed 0) for A0; seeds follow only if it passes.

### Section 76, A0 as pre-registered FAILED, and the reason (2026-11-11; `diag_e80/log_A0_before_update.txt`, units check `scripts/diagnostics/self_cascade_units_check.py`)
Validation (500 triplets), injection before the first correlation lookup (as for SEA-RAFT in section 73): lam 0 / 0.25 / 0.5 / 0.75 / 1.0: PSNR 31.104 / 28.887 / 27.798 / 26.724 / 25.541, Chamfer 6.47 / 11.30 / 14.18 / 18.14 / 22.30; lam 0 reproduces the model's known validation score (31.109 with 16-padding), so the forward-pass replica is correct. P-A0a fails (lam 0 chosen). A first run had a level bug (it took the half-size flow one decoder too late, 1/2 grid instead of 1/4); an assertion on the grid size stopped it before any number was produced.
**Diagnosis (5 validation triplets).** Units and alignment are right: the half-size flow after decoder3 and the full-size flow after the first refinement (update4) agree in magnitude (ratio 0.95 to 1.09) and direction (cosine 0.92 to 0.98) on ordinary triplets, and on triplet 0 the half-size pass finds about twice the motion (ratio 2.1, cosine 0.63), which is the intended extra reach. **But the raw decoder4 output, where the flow was injected, is almost zero (mean magnitude about 0.05 against 0.4 to 1.1 after update4): AMT's first refinement step adds the whole motion through its correlation lookup. Injecting a finished flow before that step makes the refinement add the motion a second time (double counting).** This very likely also explains why zero-shot SEA-RAFT injection failed in section 73 (same injection point), and why it worked only after fine-tuning (E2b), which can learn to compensate.
**Amendment (decided before the rerun, from the diagnosis, not from test results):** the mixing moves to AFTER update4: flow = (1 - lam) x (own flow after update4) + lam x (half-size flow after decoder3), then decoder3 onward as before. Same lam grid, same validation choice, same test protocol, predictions and decision rules unchanged. The failed pre-registered variant stays reported as failed.

### Section 76 result (amended A0): self-cascade, zero-shot, crop 512 seed 0 (`diag_e80/log_after.txt`, `cascade_crop512_after.npz`; mixing after update4; lam 0.75 chosen on validation: lam 0 / 0.25 / 0.5 / 0.75 / 1.0 PSNR 31.104 / 31.162 / 31.185 / 31.188 / 31.184, Chamfer 6.47 / 7.07 / 6.66 / 6.36 / 6.03)
Test (2,000 triplets), scale 1 (same 32-padding) against the cascade: PSNR 29.457 -> 29.604, LPIPS 0.0549 -> 0.0515, Chamfer 7.53 -> 7.43, EdgeF 0.845 -> 0.851, levels 31.95 / 29.08 / 26.38 -> 31.98 / 29.21 / 26.71, hard 21.26 -> 21.51. Cascade minus scale 1: all +0.147 [+0.118, +0.177], level 0 +0.034, level 1 +0.126, **level 2 +0.329 [+0.261, +0.406]**, hard +0.249 [+0.146, +0.364], **Chamfer -0.49 [-0.74, -0.23]**, LPIPS -0.0034.
Against the pixel-space blend of the same model (crop 512 + blend, 29.557): all +0.046 [+0.024, +0.071], level 2 +0.050 [+0.004, +0.099], hard +0.023 [-0.057, +0.114], **Chamfer -0.72**, LPIPS -0.0020, EdgeF +0.0053. Against the SEA-RAFT injection model (external flow fine-tuned with 512 crops, seed 0, 29.619): all -0.016 [-0.044, +0.012], level 2 -0.049 [-0.136, +0.037], **hard +0.143 [+0.041, +0.250]**, Chamfer -0.50, LPIPS -0.0010 (different padding, 32 against 16, a small confound).
**Scoring.** P-A0a (lam > 0 chosen): HOLDS (0.75). P-A0b (level 2 +0.15 to +0.5, overall +0.02 to +0.15): HOLDS (+0.329; +0.147, at the top of the range). P-A0c (Chamfer not worse by more than 0.3, LPIPS not worse by more than 0.001): HOLDS (both better). **Decision rules met (one seed): a test-time extra pyramid level helps large motion without any training, and it keeps lines sharper than the pixel blend** (Chamfer -0.72 at a level-2 PSNR +0.05 higher). It matches the trained SEA-RAFT injection overall and at level 2 (differences not significant), is better on the hard slice (+0.14) and sharper (Chamfer -0.50), with no second network and no training: one extra half-size pass of the same model (about a quarter of the compute). Seeds 1 and 2 of crop 512 to follow (pre-registered rule: same thresholds in all three seeds before the claim is called replicated).

### Section 76 result: the self-cascade replicates in 3 of 3 seeds (crop 512 seeds 1 and 2: `diag_e80/log_after_s1.txt`, `log_after_s2.txt`; lam 0.75 chosen on validation in all three seeds)
| cascade minus scale 1, same model | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| all PSNR | +0.147 [+0.118, +0.177] | +0.162 [+0.130, +0.198] | +0.149 [+0.123, +0.177] |
| level 2 | +0.329 [+0.261, +0.406] | +0.326 [+0.254, +0.399] | +0.335 [+0.268, +0.407] |
| hard slice | +0.249 [+0.146, +0.364] | +0.286 [+0.180, +0.401] | +0.260 [+0.172, +0.358] |
| Chamfer | -0.49 [-0.74, -0.23] | -0.52 [-0.76, -0.28] | -0.54 [-0.98, -0.15] |
| LPIPS | -0.0034 | -0.0035 | -0.0034 |
Raw cascade PSNR 29.604 / 29.600 / 29.608 (mean 29.604; published 28.880, +0.72 dB), LPIPS 0.0515 / 0.0512 / 0.0513 (published 0.0725, 29% lower), level 2 26.71 / 26.69 / 26.71, hard 21.51 / 21.49 / 21.51. **Decision rule met in all three seeds: REPLICATED.** Statement: a test-time extra pyramid level, made by injecting the same model's half-size flow after its first refinement, improves large motion (level 2 about +0.33 dB, hard slice about +0.27 dB) without any training or second network, and keeps lines sharper (Chamfer about -0.5) where the pixel-space blend softens them. It reaches the accuracy of the fine-tuned SEA-RAFT injection (seed 0 comparison). This is now the recommended pipeline: crop-512 fine-tune + self-cascade (one extra half-size pass).

## 2026-11-11 — Section 77: can the model COMMIT to one drawing where the drawing changes (the falling-Alice case)? Exploratory probes, NOT pre-registered; result negative
**Why.** Where the drawing itself changes between the frames, any model trained on an averaged loss outputs the average of the plausible middles (a cross-fade). Committing to one plausible drawing needs several candidates and a choice. **Literature (searched 2026-11-11):** Su et al., arXiv 2608.07120 (August 2026): keeps top-K correspondence hypotheses, a reliability-guided router selects one per location, synthesis uses the selected hypothesis instead of a soft blend; best LPIPS / DISTS on their benchmarks; not animation; training details and code not stated in the abstract. PerVFI (CVPR 2024): reconstruction losses cause blur under temporal uncertainty; asymmetric, quasi-binary blending. Multiple-hypothesis winner-takes-all learning: Rupprecht et al. 2017, Makansi et al. CVPR 2019. Planned improvements over Su et al. for animation: (i) make the hypotheses diverse with relaxed winner-takes-all, (ii) select per flat-colour cel region instead of per pixel, (iii) learn the router from the winner labels.
**Probe 1 (AMT's own hypotheses, validation 500, crop 512 seed 0, `scripts/diagnostics/hypotheses_eval.py`; hook `LAST_WARPS` in the vendored `multi_flow.py`).** The three per-hypothesis images score 25.4 / 23.1 / 23.5 dB alone against 31.1 for the combined output (with the shared learned residual added to each: 26.4 / 23.3 / 24.6); mean pairwise difference 15-16 grey levels. The hypotheses are complementary parts that only work averaged, not alternative drawings, so (i) would require changing how AMT works. Not pursued; the `--wta` option added to `finetune_amt_gan2.py` was never run.
**Probe 2 (committed single-source candidates, `scripts/diagnostics/commit_source_probe.py`; hook `FORCE_MASK`):** forcing the blending mask fully to frame 0 or frame 1 gives sharp candidates built from one key drawing: 29.74 / 29.63 dB, LPIPS 0.0525 / 0.0530 (combined 31.11 / 0.0434). Choosing the whole image with the ground truth (oracle) gains only +0.018 dB; a single-source candidate wins on 6.6% of the triplets.
**Probe 3 (region-level oracle, `scripts/diagnostics/commit_region_oracle.py`):** best of {combined, frame-0-only, frame-1-only} chosen WITH the ground truth: per cel region (16-colour quantisation of the combined output, connected components of at least 64 px; smaller ones keep the combined output) 31.292 (+0.183); per 16x16 block (control) 31.654 (+0.546); per pixel 32.488 (+1.379). Committed candidates win in 36% of cel regions.
**Conclusion (negative).** Even with the answer key, committing per drawing region gains at most +0.18 dB, so a learned router (which would recover only part of an oracle) is not worth training; the animation-specific regions do not beat plain blocks (partly because the block grid offers more choices). Reading: in a changed-drawing region the true middle drawing is neither key drawing, so committing to one key is sharp but wrong about as often as the blend is soft but close. PSNR penalises a wrong commitment, so a perceptual or human measure could judge it differently; that was not tested. The falling-Alice case stays open.

## 2026-11-11 — Section 78: sketch-guided interpolation through the coarse-flow injection point (pre-registered before any run)
**Why (from our own measurements).** On the falling-Alice triplet the input scale changes nothing (section 66: 20.59 / 20.57 / 20.66 dB at scales 1 / 0.5 / 0.25): it is not a range failure, the drawing itself changes. Section 77 showed that the true middle drawing is not recoverable by committing to either key drawing even with the answer key (region oracle +0.18 dB). The information is not in the two input frames, so a fix must either guess it (generative; lost accuracy in sections 52 and 67) or be given it. In studio practice an animator draws a rough inbetween before clean-up and colour; we test giving the model such a sketch.
**Prior art (searched 2026-11-11):** Deep Sketch-guided Cartoon Video Inbetweening (arXiv 2008.04149, TVCG): dense correspondence between the sketch and the key frames, a synthesised middle frame, then an interpolation pipeline; SktFI (Enhanced Deep Animation Video Interpolation, arXiv 2206.12657, 2022): a plug-in sketch-based refinement module; ToonCrafter (2024): a sketch encoder for a generative model; SAIN / FC-SIN (arXiv 2308.13273): interpolation between sketches. All train dedicated networks. **Ours:** a training-free way to add sketch guidance to a pretrained flow-based model (AMT-S crop 512) by estimating the middle-to-key flows from the sketch with an off-the-shelf flow network (SEA-RAFT, on line drawings) and injecting them at the point found in section 76 (after the first refinement). **Not claimed:** sketch-guided inbetweening as an idea; it fixes the unconditioned task (it needs a sketch).
**Method.** Line drawings: dark-line map of a frame (grey level more than 0.08 below its 15x15 local mean), drawn as black lines on white, Gaussian sigma 1. Sketch arms, all simulated from frames we have: S-clean = line map of the TRUE middle frame (upper bound of what a perfect sketch gives); S-rough = the same with a smooth random displacement (amplitude about 3 px, correlation length about 20 px), 30% of the stroke components deleted (seeded); S-wrong (control) = line map of frame 0, i.e. a "sketch" with no information about the middle drawing. SEA-RAFT (TSKH432-M, scale 0) flows F(sketch -> key-0 lines) and F(sketch -> key-1 lines) are AMT's middle-to-key flows directly (no linear-motion approximation), downsampled to the 1/8 grid in grid pixels and mixed after update4: flow = (1 - lam) own + lam sketch flow; lam in {0, 0.25, 0.5, 0.75, 1.0} chosen on the 500 validation triplets per arm; test on 2,000 (levels, hard slice) and the falling-Alice triplet `Disney_v4_20_044383_s2` (descriptive). Scripts `scripts/diagnostics/sketch_flow_cache.py` (SEA-RAFT process) and `scripts/diagnostics/sketch_inject.py` (AMT process). Model: crop 512 seed 0.
**Predictions.** P-S1: S-clean gains on level 2 at least +0.5 dB over the same model at scale 1, and more on the hard slice. P-S2: S-rough keeps at least half of S-clean's level-2 gain. P-S3 (control): S-wrong gains less than +0.1 dB at level 2 or validation chooses lam = 0. P-S4: on the falling-Alice triplet S-clean raises PSNR by at least 1 dB over the model alone.
**Decision rules.** "A rough sketch, injected training-free, fixes much of the content-change failure" is stated only if P-S2 holds with the level-2 CI excluding zero AND the control (P-S3) shows no comparable gain (so the gain comes from the sketch's information, not from the processing). Reported always with the caveat that the sketches are simulated from the true frame; a human sketch would differ. If S-clean itself fails (P-S1), the injection route cannot use sketches and the result is negative.

## 2026-11-11 — Section 79: external baselines FILM and RIFE 4.26, zero-shot (pre-registered before the full run; suggested by the team member)
Models: FILM (Reda et al., ECCV 2022, "Frame Interpolation for Large Motion", scale-agnostic shared-weight feature pyramid; TorchScript port of the official weights, `dajes/frame-interpolation-pytorch` v1.0.2, Apache-2.0); RIFE 4.26 (Practical-RIFE, MIT; the author's notes say 4.25+ "significantly improved" anime scenes; official weights, not community anime checkpoints, whose training data and licence could not be verified). Both downloaded to `CSC490/external_dl/` (outside the repository, untrusted data). RIFE's three model-code files were read before use (plain nn.Module definitions; the precompiled .pyc files in the archive were not extracted); RIFE weights load with weights_only=True; the RIFE `warp` helper is re-implemented in our script; FILM is a TorchScript file loaded with torch.jit.load. Running them was approved by the team member after the permission system blocked it. Script `scripts/diagnostics/external_film_rife.py`; smoke test on 20 triplets: both produce sensible frames (RIFE 31.97 dB, FILM 31.32 dB on those 20). No tuning of either model.
**Comparisons.** (a) Zero-shot against zero-shot: FILM and RIFE against the published AMT-S (28.880 / LPIPS 0.0725; `diag_e78/eval_atd_S.csv`). (b) Against our final pipeline (crop-512 fine-tune + self-cascade, seed 0: 29.604 / 0.0515; `diag_e80/cascade_crop512_after.npz`), which was trained on ATD-12K: not apples to apples, it answers whether adapting a model to animation beats stronger off-the-shelf tools.
**Predictions.** E1: FILM beats the published AMT-S at level 2 (it is designed for large motion), by at least +0.3 dB. E2: our final pipeline beats both FILM and RIFE overall in PSNR and LPIPS with paired CIs excluding zero. E3: RIFE 4.26 is within 0.5 dB of the published AMT-S overall.
**Decision rule.** "Our pipeline beats FILM and RIFE on ATD-12K" is stated only with paired CIs excluding zero on PSNR AND LPIPS, always with the caveat that ours was trained on this dataset family and theirs were not. If either external model beats our pipeline on any of overall PSNR, level 2 or LPIPS, it is reported as such.

### Section 79 result: FILM and RIFE 4.26 zero-shot on ATD-12K (`diag_e83/log.txt`, `ext_film.npz`, `ext_rife.npz`; test 2,000 triplets)
| | our pipeline (crop 512 + self-cascade, seed 0) | RIFE 4.26 | FILM | published AMT-S |
|---|---|---|---|---|
| PSNR | **29.604** | 29.008 | 28.704 | 28.880 |
| level 0 / 1 / 2 | 31.98 / 29.21 / **26.71** | 31.32 / 28.58 / 26.23 | 31.37 / 28.25 / 25.46 | (level 2 about 25.32) |
| hard slice | **21.51** | 21.27 | 20.37 | 20.33 |
| LPIPS | 0.0515 | **0.0490** | 0.0565 | 0.0725 |
| Chamfer / EdgeF | 7.43 / 0.851 | 6.58 / **0.863** | **5.43** / 0.860 | 10.17 / 0.833 |
Paired (95% CI). Ours minus RIFE: PSNR all +0.596 [+0.557, +0.632], level 0 +0.655, level 1 +0.627, level 2 +0.477 [+0.405, +0.550], hard +0.248 [+0.124, +0.372]; LPIPS +0.0025 [+0.0021, +0.0029] (ours worse); Chamfer +0.99 (ours worse); EdgeF -0.012. Ours minus FILM: PSNR all +0.899 [+0.855, +0.943], level 2 +1.249 [+1.141, +1.369], hard +1.140 [+0.975, +1.320]; LPIPS -0.0050 [-0.0059, -0.0042] (ours better); Chamfer +2.16 (ours worse); EdgeF -0.010. Zero-shot against zero-shot: RIFE minus published AMT-S: all +0.128 [+0.067, +0.195], level 2 +0.911 [+0.767, +1.071], LPIPS -0.0235; FILM minus published AMT-S: all -0.176 [-0.226, -0.126], level 2 +0.139 [+0.035, +0.246], LPIPS -0.0159.
**Scoring.** E1 (FILM beats the published AMT-S at level 2 by at least +0.3 dB): FAILS (+0.139; FILM's scale-agnostic design for large motion in natural video gives only a small gain on animation's large motions and costs 0.18 dB overall). E2 (our pipeline beats both on PSNR AND LPIPS with CIs excluding zero): HOLDS for FILM, FAILS for RIFE (ours +0.60 dB PSNR but LPIPS +0.0025 worse, CI excluding zero). E3 (RIFE within 0.5 dB of published AMT-S overall): HOLDS (+0.13; and +0.91 dB at level 2: the author's anime improvements are real). **Decision rule:** we may say "our pipeline is more accurate than FILM and RIFE 4.26 on ATD-12K (PSNR, every level)" and "perceptually better than FILM"; we may NOT say "better than RIFE": RIFE 4.26 is perceptually sharper (LPIPS, line distance, edge F-score). Caveat always: ours was fine-tuned on ATD-12K, theirs are zero-shot. FILM and RIFE draw sharper lines than ours by Chamfer (5.43, 6.58 against 7.43). **Follow-up suggested by this result:** our recipe (perceptual term, larger crops) applied to RIFE 4.26 as the starting model.
Correction note: in a chat message the published AMT-S level-2 and hard-slice values were first given as 25.91 / 20.85, which are the headline fine-tune's; corrected here from the paired comparison (published level 2 about 25.32, hard 20.33).

### Section 78 result (as pre-registered): NEGATIVE (`diag_e82/log_inject.txt`; validation 500 triplets; crop 512 seed 0)
Validation PSNR by lam 0 / 0.25 / 0.5 / 0.75 / 1.0: S-clean 31.109 / 30.999 / 30.711 / 30.333 / 29.914; S-rough 31.109 / 30.464 / 29.640 / 28.822 / 28.026; S-wrong (control) 31.109 / 30.564 / 29.670 / 28.876 / 28.132. lam 0 (no sketch) is chosen for every arm, so on the pre-registered protocol the sketch-guided injection gives NOTHING; the test stage (which would only have recomputed the model alone) was stopped to save GPU time. **Scoring:** P-S1 fails (validation rejects the clean sketch); P-S2 and P-S4 cannot be scored on this protocol; P-S3 (control gains nothing) holds trivially. **Reading:** the sketch carries real information (clean beats the no-information control at every lam > 0: +0.43 dB at 0.25, +1.04 at 0.5), but the flow SEA-RAFT estimates between sparse line drawings is worse on average than AMT's own coarse flow: in the large blank areas between lines it has nothing to match and fills in motion. An exploratory check at a fixed lam (labelled as such below) looks at whether it helps where it should (level 2, the falling-Alice triplet); any follow-up (for example injecting only near the sketch's lines) would be pre-registered separately.

### Section 78, exploratory check (NOT pre-registered; fixed lam 0.25, no validation choice; `diag_e82/explore/log.txt`; test 2,000 triplets)
PSNR all / level 2 / hard / falling-Alice triplet: model alone 29.457 / 26.38 / 21.26 / 20.59; + clean-sketch flow 29.380 / 26.28 / 21.32 / 20.78; + no-information control 28.888 / 25.71 / 21.00 / 20.09. Clean minus model: all -0.076 [-0.104, -0.050], level 2 -0.095 [-0.177, -0.022], hard +0.055 [-0.017, +0.125], Chamfer +0.66, LPIPS +0.0026; control minus model: all -0.569, level 2 -0.669. **Reading:** the sketch's information is real (clean beats the control by about 0.5 dB at every level), but read through SEA-RAFT's line-to-line flow it is worse than AMT's own motion even at level 2, and on the falling-Alice triplet it gains only +0.19 dB (pre-registered P-S4 expected at least +1 dB). The bottleneck is reading a sketch with an optical-flow network trained on natural images; injecting only near the lines would not fix that. **The training-free sketch route is closed.** The published sketch-guided methods (TVCG 2021, SktFI 2022, ToonCrafter) all TRAIN the model to read the sketch; that is the remaining route for the content-change case when a sketch is available.

## 2026-11-11 — Section 80: our recipe on RIFE 4.26 (pre-registered before launch; `scripts/finetune_rife.py`, `experiments/drivers/driver25.sh`)
**Why.** Section 79: zero-shot RIFE 4.26 is perceptually sharper than our AMT pipeline (LPIPS 0.0490 against 0.0515, line distance 6.58 against 7.43) while ours is 0.60 dB more accurate. Our recipe (fine-tune a published model on animation with a perceptual term and larger crops) worked for AMT in every setting (3 seeds, 3 sizes, 2 datasets). Question: does it transfer to a different, sharper architecture, giving a model better than both?
**Arms (seed 0, 30,000 steps, batch 8, crop 512, lr 4e-5 cosine to 4e-6, AdamW, validation-PSNR checkpoint, Charbonnier + ternary from AMT's loss code).** RF1 `RIFE426_lpips`: plus LPIPS-VGG x1 calibrated at step 0 (the full recipe). RF2 `RIFE426_base`: no perceptual term (control; also tests whether finding 1, "plain fine-tuning blurs lines", holds for RIFE). Evaluation on the 2,000 test triplets with `external_film_rife.py` (RIFE inference scale 1, and 0.5 chosen on validation if better), paired against zero-shot RIFE 4.26 (`diag_e83/ext_rife.npz`) and against our AMT pipeline (crop 512 + self-cascade, seed 0).
**Predictions.** P-R1: RF1 beats zero-shot RIFE by at least +0.4 dB PSNR with LPIPS not worse (<= 0.0490). P-R2: RF2 gains PSNR over zero-shot RIFE but its LPIPS and line distance get worse (finding 1 transfers). P-R3: RF1 beats our AMT pipeline on LPIPS (CI excluding zero) and is within 0.2 dB of it on PSNR.
**Decision rules.** "The recipe transfers to RIFE" only if P-R1 holds with CIs excluding zero. "RIFE + our recipe is the best model we have" only if it is not worse than our AMT pipeline on PSNR (CI including or above zero) AND better on LPIPS (CI excluding zero); if it wins one and loses the other, it is reported as a trade-off and both stay in the table. One seed; seeds 1 and 2 follow before any claim is called replicated.

## 2026-11-11 — Section 81: fixing the content-change case (falling Alice): research, and a re-test of section 73 at the corrected injection point (pre-registered before any run)
**Research (2026-11-11).** Methods built for large non-rigid change in animation: (1) Thin-plate spline inbetweening (Zhu, Shang, Ren, Zuo, AAAI 2025, arXiv 2408.09131, code github.com/Tian-one/tps-inbetween): a pretrained keypoint matcher finds correspondences between the two key drawings, a thin-plate spline (TPS) gives a smooth coarse motion field that can represent large deformations, an optical-flow network refines the residual; designed for line art. (2) AnimeInterp (CVPR 2021, the ATD-12K paper): segment-guided matching of flat-colour regions gives piecewise flow in textureless areas, then recurrent refinement. Also: SketchKeyAnime (arXiv 2606.19958) lists textureless regions, sharp lines, exaggerated pose changes and nonlinear deformations as what separates animation from natural video; SNM-VFI (arXiv 2608.13460) is a training-free generative method combining pretrained flow and video diffusion. **Consequence for us:** section 73 tried exactly these motion sources zero-shot (E2 SEA-RAFT flow, E3 an AnimeInterp-style colour-region flow), and both failed, but section 76 found that they were injected BEFORE update4, where the motion is counted twice. Those negatives may be artefacts of the injection point.
**Stage 1 (re-test, cached flows, no new computation of motion).** Arms: `searaft` (section 73 cache `diag_e73/flows`) and `region` (`diag_e73/region`), converted from F01/F10 to middle-to-key flows with the same linear approximation as before (F_t0 = -0.25 F01 + 0.25 F10, F_t1 = 0.25 F01 - 0.25 F10; `diag_e84/`), injected AFTER update4 into AMT-S crop 512 seed 0 with `sketch_inject.py` (lam chosen on validation per arm; test 2,000; levels, hard slice, the falling-Alice triplet).
**Predictions.** P-81a: at the corrected point, zero-shot SEA-RAFT injection no longer hurts: validation chooses lam > 0 and level 2 gains at least +0.15 dB (section 73 found -1.6 dB at lam 0.25 with the old point). P-81b: the colour-region flow helps less than SEA-RAFT (it is piecewise constant and zero for unmatched regions). P-81c: neither moves the falling-Alice triplet by more than +0.5 dB (it is a content change, not a matching failure).
**Decision rule.** A source is "useful zero-shot" only with a level-2 gain >= +0.15 dB, CI excluding zero. Section 73's negative for E2 / E3 is amended in the log if P-81a holds. Stage 2 (a thin-plate-spline keypoint motion, after Zhu et al., built for large non-rigid change) is pre-registered separately before it runs.

### Section 81, stage 2 (pre-registered before any evaluation): thin-plate-spline keypoint motion (`scripts/diagnostics/tps_flow.py`, after Zhu et al. AAAI 2025)
SIFT keypoints on frames 1 and 3 (OpenCV, 2,000 features), mutual nearest neighbours passing Lowe's ratio 0.75 and moving at most 30% of the diagonal; control points at the match midpoints in the middle frame; two regularised TPS maps (lambda = 0.01 x mean squared control-point spacing), middle -> frame 1 and middle -> frame 3, one robust refit dropping matches with residual > 8 px; dense middle-to-key flows on the 1/4 grid; fewer than 8 matches -> zero flow. Validation frames are read through the dataset class (same 540-px geometry as the evaluation). Injected AFTER update4 into AMT-S crop 512 seed 0 with `sketch_inject.py` (arm `tps`; lam chosen on validation; test 2,000; levels, hard slice, falling Alice). Unlike optical flow, keypoint matching has no search-range limit and the TPS represents smooth large deformations (a swinging arm, a dress changing shape).
**Predictions.** P-81d: validation chooses lam > 0. P-81e: level 2 gains at least +0.15 dB (CI excluding zero). P-81f: on the falling-Alice triplet the gain is at least +0.5 dB (the motivation; one triplet, descriptive). P-81g: the TPS helps less on level 0 (small motion is already handled; the TPS is smoother than the true motion), possibly slightly negative.
**Decision rule.** "A keypoint TPS motion prior, injected training-free, helps large non-rigid motion" only if P-81e holds. If the TPS also helps Alice by at least +0.5 dB, the content-change case is reported as partly addressed (one triplet: a descriptive statement, not a claim). If it helps level 2 but not Alice, the content-change case stays open with this as a further negative.
**Stage 2b amendment (decided before any evaluation, from a visual check of ONE triplet, the falling Alice; `diag_e84/alice_tps_check.png`).** The global TPS fitted on 26 matches places Alice's figure sharply and roughly where the true middle drawing is, but the matches all sit on the figure, so the spline extrapolates wildly over the large flat background and bends it (PSNR of the TPS-warped key frames against the true middle 14.2 / 15.1, their average 16.7, against 17.4 for the plain average of the unwarped frames). Amendment: trust the TPS only near its control points: per-pixel weight c(x) = exp(-d^2 / (2 x 40^2)), d = distance to the nearest control point (full-resolution px), mixing flow = (1 - lam c) own + lam c TPS. New arm `tps_local` (same cache, 5th channel); the global arm `tps` stays as pre-registered. Predictions P-81d..g apply to `tps_local` too; added P-81h: `tps_local` beats `tps` at level 2. Note the check was on the target triplet itself, so `tps_local`'s Alice number is not an independent test of the design (level 2 and the hard slice are).

## 2026-11-11 — Section 82: training AMT to read an inbetween sketch (pre-registered before launch; `scripts/finetune_amt_sketch.py`, `models/frame_interp/sketch.py`, `experiments/drivers/driver26.sh`)
**Why.** Sections 66, 77, 78, 81: the content-change failure (falling Alice) is not a range failure; committing to a key drawing cannot fix it; a sketch carries the missing information (clean beats a no-information control by about 0.5 dB at every level) but an off-the-shelf flow network cannot read line drawings well enough. The published sketch-guided methods (TVCG 2021, SktFI 2022, ToonCrafter 2024) all TRAIN the model to read the sketch. This is the remaining route. **It is a different task from plain interpolation: it needs a sketch of the middle frame** (in studio practice, the rough inbetween). Not claimed: sketch guidance as an idea; novelty is limited to a minimal, zero-initialised sketch input for a pretrained flow-based model and a controlled sketch-quality study on ATD-12K.
**Design.** AMT-S crop 512 seed 0 (`runs/AMT-S_crop512/last.pth`) plus a fourth input channel for the sketch in the context encoder only (zero initial weights; unit test: with TF32 off the patched model with a random sketch differs from the original by at most 1.6e-5; with TF32 on by at most 0.002, a numerical artefact of the different convolution shape). The correlation encoder does not see the sketch. Training sketches simulated from the TRUE middle frame of each crop: probability 0.15 no sketch; otherwise roughness amplitude ~ U(0, 4) px and stroke deletion ~ U(0, 0.4). Loss Charbonnier + ternary + LPIPS-VGG x1 (calibrated at step 0), crop 384, batch 8, lr 2e-5 cosine to 2e-6, 20,000 steps, seed 0; checkpoint by validation PSNR with a rough sketch (amplitude 3, deletion 0.3, seeded).
**Test arms (2,000 triplets; levels, hard slice, falling Alice):** none (no sketch: must stay at the crop-512 model's level), clean (amplitude 0, deletion 0), rough (3, 0.3, seeded per triplet), wrong (control: the line map of frame 0, no information about the middle drawing). Script `scripts/diagnostics/sketch_amt_eval.py`.
**Predictions.** P-82a: with a rough sketch, level 2 gains at least +1.0 dB and the hard slice at least +1.0 dB over the same model without a sketch, CIs excluding zero. P-82b: on the falling-Alice triplet the rough sketch gains at least +2 dB (20.59 now). P-82c: with no sketch, overall PSNR within 0.1 dB of the crop-512 model (29.457). P-82d (control): the wrong sketch gains less than a third of the rough sketch's level-2 gain (the gain comes from the sketch's information). P-82e: the clean sketch gains more than the rough one.
**Decision rules.** "A trained sketch input fixes most of the content-change failure when a rough sketch is available" only if P-82a and P-82d hold, and the falling-Alice result is reported as a descriptive example (one triplet). Always stated with the caveat that the sketches are simulated from the true frame (a human sketch would differ and could be worse). If P-82c fails, the sketch model is not a drop-in replacement and both models stay in the table. One seed; seeds 1 and 2 before the claim is called replicated.

### Section 81, stage 1 result: re-test of the section 73 motion sources at the corrected injection point (`diag_e84/log.txt`; AMT-S crop 512 seed 0; test 2,000)
Validation PSNR by lam 0 / 0.25 / 0.5 / 0.75 / 1.0: SEA-RAFT 31.109 / 31.151 / 31.130 / 31.049 / 30.960 (chosen 0.25); colour-region flow 31.109 / 31.009 / 30.701 / 30.201 / 29.590 (chosen 0). Test, SEA-RAFT at lam 0.25 minus the model alone: all +0.068 [+0.053, +0.085], level 0 +0.018, level 1 +0.068, level 2 +0.139 [+0.093, +0.186], hard +0.077 [+0.021, +0.136], LPIPS -0.0014, Chamfer +0.07; falling Alice 20.59 -> 20.60. Colour-region flow: identical to the model alone (lam 0).
**Scoring.** P-81a: validation now chooses lam > 0 for SEA-RAFT (it HURT by 1.6 dB at lam 0.25 with the old injection point), but the level-2 gain +0.139 is just below the +0.15 threshold: FAILS narrowly. P-81b (region flow helps less than SEA-RAFT): HOLDS (it does not help at all). P-81c (neither moves Alice by more than +0.5 dB): HOLDS (+0.01). **Amendment of section 73:** the zero-shot SEA-RAFT injection result ("hurts") was an artefact of the injection point; at the corrected point it gives a small real gain (+0.07 dB overall, +0.14 at level 2, CIs excluding zero) that is below our usefulness threshold and below what the self-cascade gives (+0.33 at level 2). The colour-region flow's negative stands (crude piecewise-constant matching). Neither addresses the content-change case.

### Section 82, version 1 STOPPED (the sketch was ignored) and amendment (decided before any test evaluation)
Version 1 (sketch as a fourth channel of the first encoder convolution, base learning rate 2e-5, crop 384): validation with a rough sketch 31.109 (step 0) -> 31.045 (2,000) -> 31.070 (4,000). Diagnostic at step 4,000 (100 validation triplets): no sketch 30.740, rough 30.741, clean 30.742 (worst 20: 23.27 / 23.28 / 23.28): **the model ignores the sketch**; the sketch-channel weight norm was 0.012 against 3.99 for the colour channels, i.e. a zero-initialised new input at a learning rate of 2e-5 barely moves (our setup error). The small dip came from continued training at crop 384 (the starting model was trained at 512, worth about +0.06 dB). Run stopped at about step 4,500; kept as `runs/AMT-S_sketch_v1_STOPPED_sketch_unused`, not used anywhere.
**Version 2 (amendment):** the colour path is AMT's encoder unchanged; a separate sketch path adds a zero-initialised 3x3 convolution of the (area-resized) sketch to the output of EVERY pyramid level (1,368 parameters), with its own learning rate 1e-3 (base 2e-5); unit test with TF32 off: a random sketch changes the output by at most 1.5e-5 at the start. Crop 512 (removes the crop confound), everything else as pre-registered (name `AMT-S_sketch2`; `experiments/drivers/driver27.sh`, started when the RIFE recipe run has finished). The training log also prints the sketch-path weight norm at every validation, so non-use is visible early. Predictions and decision rules of section 82 unchanged.

### Section 80 result: our recipe on RIFE 4.26 (`diag_e86/`; seed 0; best.pth by validation PSNR: control 31.011, recipe 30.901, zero-shot 30.557; inference scale 1 chosen on validation for both (scale 0.5: 30.406 and 30.073); test 2,000)
| | RIFE 4.26 zero-shot | RIFE + plain fine-tune (control) | RIFE + our recipe (LPIPS) | our AMT pipeline (crop 512 + self-cascade) |
|---|---|---|---|---|
| PSNR | 29.008 | 29.428 | 29.301 | **29.604** |
| level 0 / 1 / 2 | 31.32 / 28.58 / 26.23 | 31.78 / 28.99 / 26.61 | 31.68 / 28.84 / 26.48 | 31.98 / 29.21 / **26.71** |
| hard slice | 21.27 | **21.52** | 21.37 | 21.51 |
| LPIPS | 0.0490 | 0.0656 | **0.0489** | 0.0515 |
| Chamfer / EdgeF | 6.58 / **0.863** | 10.40 / 0.814 | **6.47** / 0.858 | 7.43 / 0.851 |
Paired (95% CI): recipe minus zero-shot: PSNR all +0.293 [+0.268, +0.318], level 2 +0.244 [+0.196, +0.291], hard +0.109 [+0.041, +0.177], LPIPS -0.0001 [-0.0005, +0.0002]; control minus zero-shot: PSNR +0.420 [+0.396, +0.444], LPIPS +0.0166 [+0.0159, +0.0172]; recipe minus our AMT pipeline: PSNR all -0.303 [-0.332, -0.271], level 2 -0.232, hard -0.139, LPIPS -0.0026 [-0.0030, -0.0022], Chamfer -1.11.
**Scoring.** P-R1 (recipe beats zero-shot RIFE by >= +0.4 dB with LPIPS not worse): FAILS on size (+0.293; LPIPS unchanged). P-R2 (plain fine-tuning raises PSNR but worsens LPIPS and line distance): HOLDS strongly (+0.42 dB, LPIPS +0.0166, Chamfer 6.58 -> 10.40, EdgeF 0.863 -> 0.814). P-R3 (recipe beats our AMT pipeline on LPIPS and is within 0.2 dB on PSNR): HALF (LPIPS better with CI excluding zero; PSNR 0.30 dB lower). **Decision:** "the recipe transfers to RIFE" is NOT stated in full; what is stated: **finding 1 (plain fine-tuning on animation blurs lines while PSNR rises; a perceptual term prevents it) replicates on a second architecture**, and RIFE + our recipe is a trade-off point: the perceptually best model we have (LPIPS 0.0489, Chamfer 6.47) while our AMT pipeline stays the most accurate (+0.30 dB at every level). Both go in the final table. One seed.

### Section 81, stage 2 result: thin-plate-spline keypoint motion (`diag_e84/log_tps_eval.txt`; AMT-S crop 512 seed 0; test 2,000)
Validation PSNR by lam 0 / 0.25 / 0.5 / 0.75 / 1.0: global `tps` 31.109 / 30.967 / 30.596 / 30.089 / 29.571 (chosen 0); local `tps_local` 31.109 / 31.134 / 31.105 / 31.006 / 30.847 (chosen 0.25). Test, `tps_local` minus the model alone: all +0.028 [+0.017, +0.041], level 0 -0.001, level 1 +0.031, level 2 +0.067 [+0.033, +0.100], hard +0.039 [-0.001, +0.082], Chamfer +0.06, LPIPS -0.0003; falling Alice 20.59 -> 20.59 (no change). `tps` = the model alone (lam 0).
**Scoring.** P-81d (validation chooses lam > 0): FAILS for the global TPS, HOLDS for the local one. P-81e (level 2 >= +0.15 dB): FAILS (+0.067). P-81f (Alice >= +0.5 dB): FAILS (+0.00). P-81g (level 0 about zero or slightly negative): HOLDS (-0.001). P-81h (local beats global at level 2): HOLDS. **Decision: NEGATIVE.** The local trust region fixes the global spline's background distortion (a steady loss becomes a small gain), but keypoint motion adds little on top of AMT's own flow and nothing on the content-change case. Reading: the TPS only moves existing drawings; the falling Alice's middle drawing is not a deformation of either key drawing (sections 66, 77). Together with stage 1, every motion-side fix (reach, better flow, keypoint deformation) leaves the content-change case unchanged; only added information (the sketch, section 82) remains.

## 2026-11-11 — Section 83: a generative model guided by the sketch (ToonCrafter + sketch encoder) for the content-change case (pre-registered before any run; download approved by the team member)
**Why (sections 66, 77, 78, 81, 82).** The falling-Alice failure has two causes: (1) the middle drawing is not in the key frames (information: a sketch supplies it; our sketch-reading AMT reads it: clean > rough > none > wrong at step 2,000 and 10,000), and (2) a warping model can only move key-frame pixels and cannot draw content that is in neither key (drawing ability: at step 10,000 the sketch-reading AMT gains only about +0.1 dB on the hardest validation triplets, and a wrong sketch helps as much there). ToonCrafter (Xing et al., SIGGRAPH Asia 2024) is generative (it can draw) and was trained with a sparse sketch encoder (information). Without a sketch it guessed wrong drawings and lost accuracy (sections 52, 67); with the sketch the guess is constrained. This is the one combination not yet tried that addresses both causes.
**Setup.** Official weights from `Doubiiu/ToonCrafter` (Apache-2.0): model.ckpt (10.5 GB) and sketch_encoder.ckpt (1.46 GB); inference code from `mattyamonaca/ToonCrafter_with_SketchGuidance` (Apache-2.0; the official release does not include the sketch-control code; commit de2081f), in `CSC490/external_dl/toon/` (outside the repository, untrusted). Code scan before use: no shell, network or eval calls; weights load through torch.load, which in torch 2.11 loads plain tensors by default. Separate venv (`external_dl/toon/venv`) reusing the project's torch 2.11 (the pinned torch 2.0 does not support the RTX 5090) with pytorch-lightning 2.5.6, open_clip 4.2.2, transformers 4.49.0. GPU memory: about 24-27 GB (official), so it runs only when the card is otherwise free. OpenCLIP may try to download its ViT-H-14 weights at start-up; if they are already inside model.ckpt that download is switched off; otherwise the team member is asked first.
**Protocol.** `scripts/diagnostics/toon_sketch.py`: the 91 test triplets of section 52 (stratified: 23 level 0, 24 level 1, 44 level 2 among them) plus the falling Alice (92 in all), section 52's settings (512x320 resize and centre crop, empty prompt, 50 DDIM steps, guidance 7.5, eta 1, frame stride 10, seed 123, frame 8 compared). Arms: none (plain ToonCrafter), clean, rough (amplitude 3, 30% strokes deleted, same seeds as section 82's evaluation), wrong (frame-1 line map, control); sketch only on frame 8 (sparse guidance), control scale 0.6 (demo default). Reference at the same resize and crop: our AMT pipeline and the sketch-reading AMT with the same sketches.
**Predictions.** P-83a: with a rough sketch, ToonCrafter beats plain ToonCrafter at level 2 by at least +1.5 dB PSNR and lowers DISTS (the sketch removes the wrong guesses). P-83b: the wrong sketch does not help (less than a third of the rough gain). P-83c: at level 2, ToonCrafter + rough sketch matches or beats our AMT pipeline in DISTS and is within 1 dB in PSNR. P-83d: on the falling Alice, ToonCrafter + rough sketch beats our AMT pipeline in PSNR and DISTS (one triplet, descriptive, with images). P-83e: at levels 0-1 ToonCrafter (any arm) stays below AMT in PSNR (colour drift of the generative model; section 52: 6 to 8 dB).
**Decision rules.** "A sketch-guided generative model fixes the content-change case when a rough sketch is available" only if P-83a and P-83b hold and P-83d holds visually and in the numbers; reported with the caveats: simulated sketches from the true frame, 512x320, one sample (seed 123), 92 triplets. If P-83e holds, the practical pipeline is a hybrid (ToonCrafter + sketch only where AMT is uncertain), which would be pre-registered separately.
**Amendment (before any run; prompted by the team member's question "why not use ToonCrafter's own sketch extractor in the first place?").** ToonCrafter's sketch encoder was trained on sketches from a learned extractor (Anime2Sketch, Xiang et al.; MIT; `Mukosame/Anime2Sketch` model.py, read before use: plain U-Net layers; weights `Doubiiu/ToonCrafter` sketch_extractor.pth, 218 MB, load with weights_only, 32 tensors, none missing or unexpected). A visual check on the falling Alice (`diag_e87/alice_sketch_styles.png`) shows a large style gap: our extractor gives bold binary dark lines, Anime2Sketch thin grey pencil-like strokes with interior folds and shading (and some noise in the black letterbox bars, mostly removed by ToonCrafter's centre crop). The style gap is a confound for "ToonCrafter + our sketch", so two arms are added: `a2s_clean` (Anime2Sketch output of the true middle frame, as is) and `a2s_rough` (binarised at 0.5, then the same degradation and seed as `rough`). Our-style arms stay (same sketches as the sketch-reading AMT, for comparability). Arm order: none, a2s_rough, rough, wrong, a2s_clean, clean. Predictions P-83a..d are scored for the a2s arms as well; added P-83f: a2s_rough beats rough (style match matters). Decision rules unchanged, applied to the better-matched style.
**Setup note (before any run).** model.ckpt (10.50 GB) and sketch_encoder.ckpt (1.46 GB) both load with weights_only=True. model.ckpt already contains the OpenCLIP text encoder (294 tensors, `cond_stage_model`) and image encoder (398 tensors, `embedder`), and ToonCrafter loads the checkpoint with strict=True, so the code's automatic OpenCLIP download (ViT-H-14 laion2b, about 3.9 GB) is redundant; our local copy of the third-party code (outside the repository) was patched to `pretrained=None` in `lvdm/modules/encoders/condition.py` (three calls; original kept as condition.py.orig) and runs with HF_HUB_OFFLINE=1, so nothing beyond the approved files is downloaded. Driver `experiments/drivers/driver28.sh`: waits for the GPU, a one-triplet smoke test (falling Alice), then the full run.

### Section 82 result (version 2): the sketch-reading AMT-S (`diag_e85/log.txt`, `sketch_amt.npz`; best.pth = step 20,000, validation with a rough sketch 31.212 against 31.109 at step 0; test 2,000)
| arm | PSNR | LPIPS | level 0 / 1 / 2 | hard | falling Alice |
|---|---|---|---|---|---|
| crop-512 model (reference, unpatched) | 29.457 | 0.0549 | 31.95 / 29.08 / 26.38 | 21.26 | 20.59 |
| none | 29.450 | 0.0539 | 31.91 / 29.08 / 26.40 | 21.26 | 20.61 |
| clean | 29.676 | 0.0530 | 32.22 / 29.28 / 26.55 | 21.43 | 20.48 |
| rough | 29.569 | 0.0534 | 32.05 / 29.20 / 26.49 | 21.39 | 20.45 |
| wrong (control) | 28.515 | 0.0571 | 30.41 / 28.32 / 26.07 | 21.05 | 20.39 |
Minus none (95% CI): clean all +0.226 [+0.209, +0.243], level 0 +0.307, level 1 +0.202, level 2 +0.141 [+0.118, +0.166], hard +0.164 [+0.129, +0.199]; rough all +0.119 [+0.105, +0.133], level 0 +0.141, level 1 +0.117, level 2 +0.090 [+0.071, +0.110], hard +0.124 [+0.094, +0.155]; wrong all -0.935, level 0 -1.503, level 2 -0.332, hard -0.217.
**Scoring.** P-82a (rough: level 2 and hard >= +1.0 dB): FAILS (+0.090, +0.124). P-82b (Alice >= +2 dB): FAILS (-0.16). P-82c (no sketch within 0.1 dB of the crop-512 model): HOLDS (-0.007). P-82d (wrong sketch gains less than a third of rough's level-2 gain): HOLDS (it loses 0.33 dB: the model reads the sketch). P-82e (clean > rough): HOLDS. **Decision: NEGATIVE for "fixes the content-change case".** The model reads the sketch (the right sketch helps, a wrong one hurts badly), but the gain is largest on easy triplets (+0.31 dB at level 0 with a clean sketch) and smallest on hard ones, and the falling Alice does not improve. Reading: a flow-warping model can use a sketch to refine content it can already move, but cannot draw content that is in neither key frame. This is the architectural limit predicted in section 83's motivation; it leaves the generative + sketch combination (section 83) as the remaining route. Side result: as a sketch-assisted interpolator, a clean sketch adds +0.23 dB overall (+0.31 on easy triplets). One seed; simulated sketches.
**Environment fixes (before any scored run; all in the separate ToonCrafter venv or our local copy of the third-party code, outside the repository; approved by the team member).** (1) `decord` (no Python 3.12 build; used only to read video files, which our runs never do): a stand-in module that raises if called. (2) pytorch-lightning 2.x moved `rank_zero_only`: the import was changed in `cldm/logger.py` and `ldm/models/diffusion/ddpm.py` (originals kept as .orig). (3) open_clip 4.x expects batch-first tensors where ToonCrafter passes sequence-first: open_clip_torch pinned to the version ToonCrafter specifies, 2.22.0. (4) `xformers` (no build for torch 2.11): a stand-in implementing only `ops.memory_efficient_attention` with torch's scaled_dot_product_attention (same maths and scale; checked against explicit attention: max difference 5e-7 for both tensor layouts; 3D inputs get a size-1 head dimension so the memory-efficient kernel is used; unsupported options raise). (5) The weights were moved into the checkout's expected folders. A 2-step test on the falling Alice ran end to end: both checkpoints load, output 16 frames of 320x512, peak GPU memory 23.1 GB. Loop changed to arm-major (all triplets get `none` and `a2s_rough` first).

### Section 83, smoke test on the falling Alice (ONE triplet, descriptive; `diag_e87/alice_toon_smoke.png`, 512x320 ToonCrafter crop for all panels; 50 DDIM steps, about 17-20 s per generation, peak GPU 23 GB)
PSNR / LPIPS against the true middle frame: AMT crop 512 20.55 / 0.115; AMT reading the rough sketch (section 82) 20.38 / 0.117; ToonCrafter no sketch 16.98 / 0.169; ToonCrafter + rough sketch (Anime2Sketch style) 17.56 / 0.156; **ToonCrafter + rough sketch (our style) 21.47 / 0.080**; **ToonCrafter + clean sketch (Anime2Sketch style) 22.08 / 0.072**; ToonCrafter + wrong sketch (control) 15.15 / 0.199. Visually: the AMT outputs are ghosted (smeared dress, double outlines); ToonCrafter without a sketch draws a sharp but wrong pose; with a sketch it draws Alice sharp and approximately in the true pose; with the wrong sketch a sharp wrong pose. **For this triplet P-83d holds** (ToonCrafter + rough sketch beats our AMT in PSNR and LPIPS), the first method of any kind that improves the falling Alice. Caveats: one triplet, chosen because it fails; the claim rests on the 92-triplet run. **A flaw in our `a2s_rough` arm (noted before the full results):** Anime2Sketch's strokes are faint grey, and binarising at 0.5 before the degradation removes most of them, so `a2s_rough` is not a fair "rough sketch in ToonCrafter's style"; it will be reported as such and not read as evidence that the style does not matter (`a2s_clean`, the style as is, is the best arm on this triplet).

### Section 83, interim results (arms none, a2s_rough, rough on all 92 triplets; `scripts/diagnostics/toon_sketch_score.py`; 512x320 crop; AMT = crop 512, seed 0, scale 1, through the same resize and crop)
PSNR / LPIPS / DISTS per level (n = 23 / 24 / 45): AMT 33.37 / 0.0205 / 0.0254, 30.01 / 0.0621 / 0.0569, 26.93 / 0.0921 / 0.0862; ToonCrafter none 25.32 / 0.0617 / 0.0478, 22.78 / 0.1364 / 0.0812, 22.27 / 0.1521 / 0.0919; **ToonCrafter + rough sketch (our style) 28.45 / 0.0449 / 0.0458, 26.00 / 0.1018 / 0.0821, 24.74 / 0.1138 / 0.0863**; a2s_rough (flawed arm, see above) 25.09 / 0.1171 / 0.0868, 23.00 / 0.1810 / 0.1246, 22.82 / 0.1719 / 0.1176. Falling Alice: AMT 20.51 / 0.1156 / 0.1537; rough 21.47 / 0.0796 / 0.1238.
Paired (95% CI). rough minus none: level 0 PSNR +3.13 [+1.77, +4.43], level 1 +3.23 [+1.53, +4.77], **level 2 +2.48 [+1.42, +3.42]**, level 2 DISTS -0.0056 [-0.0127, +0.0015]. rough minus AMT: level 0 -4.92, level 1 -4.01, level 2 PSNR -2.19 [-3.53, -0.83], level 2 DISTS +0.0001 [-0.0120, +0.0112]. a2s_rough minus none: level 2 +0.55 [-0.70, +1.62], DISTS worse at every level (consistent with the flaw: most strokes removed, letterbox noise left).
Per triplet, ToonCrafter + rough beats AMT on PSNR / DISTS in 13% / 9% (level 0), 17% / 21% (level 1), 33% / 42% (level 2) of the triplets. On the 10 level-2 triplets where AMT does worst (selected WITH the ground truth, so an upper bound, not a usable rule): mean PSNR 20.42 (AMT) against 22.57 (ToonCrafter + rough), DISTS 0.1074 against 0.0763; individual gains up to +4.5 dB.
**Scoring so far.** P-83a (rough beats none at level 2 by >= +1.5 dB and lowers DISTS): PSNR HOLDS (+2.48), DISTS not significant. P-83c (at level 2, matches or beats AMT in DISTS and within 1 dB in PSNR): DISTS matches (+0.0001), PSNR FAILS (-2.19). P-83d (falling Alice beats AMT in PSNR and DISTS): HOLDS. P-83e (below AMT at levels 0-1): HOLDS. P-83b (control) pending. **Reading:** the sketch removes much of ToonCrafter's wrong guessing at every level, but on average a generative model is still less accurate than AMT; the two are complementary: ToonCrafter + sketch wins where AMT fails (content change), AMT wins elsewhere. The practical method is a hybrid with a ground-truth-free signal of AMT failure, to be pre-registered after the control arm.

### Section 83, control arm result (`wrong` on all 92 triplets)
ToonCrafter + wrong sketch (frame-1 line map): PSNR / LPIPS / DISTS per level 24.78 / 0.0588 / 0.0469, 22.44 / 0.1357 / 0.0841, 21.11 / 0.1795 / 0.1013; Alice 15.15 / 0.1988 / 0.1524. Wrong minus none: level 0 -0.54 [-1.38, +0.26], level 1 -0.33 [-1.48, +0.77], **level 2 -1.16 [-1.81, -0.53]**, level 2 DISTS +0.0094 [+0.0028, +0.0162] (worse). **P-83b HOLDS:** a sketch without information about the middle drawing makes ToonCrafter worse, while the right rough sketch gives +2.48 dB at level 2; the gain comes from the sketch's information. **Decision (section 83 rules):** P-83a (PSNR part), P-83b and P-83d hold; P-83a's DISTS part is not significant; P-83c fails. Stated: **a sketch-guided generative model substantially improves the content-change failures (falling Alice: +0.96 dB, LPIPS 0.080 against 0.116, DISTS 0.124 against 0.154 over AMT; the right sketch, not the extra input, causes the gain), but on average it is less accurate than AMT (level 2: -2.19 dB), so the practical method is a hybrid.** Caveats: simulated sketches from the true frame, one generative sample (seed 123), 512x320, 92 triplets.

## 2026-11-11 — Section 84: AMT / ToonCrafter-with-sketch hybrid with a ground-truth-free switch (pre-registered before any run; analysis of existing outputs; `scripts/diagnostics/toon_hybrid.py`)
**Rule H1 (no free parameter, chosen before looking at any per-triplet result of the switch):** for each triplet, output whichever of {AMT, ToonCrafter + rough sketch} has Canny edges closer to the rough sketch's lines (symmetric Chamfer distance between the output's edge map and the sketch line mask, both at the 512x320 crop). The rough sketch is an input in this task, so the rule uses no ground truth. Rationale: where AMT ghosts or smears a changed drawing its lines disagree with the sketch; where the generative model drifts in colour but follows the drawing, its lines agree. **Comparisons** (92 triplets, per level, paired CIs): H1 against AMT and against ToonCrafter + rough; also the ground-truth oracle switch (upper bound, labelled as such).
**Predictions.** P-84a: H1 beats AMT at level 2 in PSNR with the CI excluding zero, and in DISTS. P-84b: at levels 0 and 1, H1 is not worse than AMT by more than 0.2 dB (it should pick AMT almost always there). P-84c: H1 captures at least half of the oracle switch's level-2 PSNR gain. P-84d: H1 picks ToonCrafter for the falling Alice.
**Decision rule.** "The hybrid improves on AMT when a rough sketch is available" only if P-84a and P-84b hold. Otherwise the switch is reported as not good enough, with the oracle as the potential. One generative sample, simulated sketches, 92 triplets; a held-out replication (other triplets) would be needed before any general claim.

### Section 84 result: hybrid switch H1 FAILS (`diag_e87/out/hybrid.npz`)
H1 picks ToonCrafter in 65% / 75% / 78% of the level-0 / 1 / 2 triplets. PSNR / LPIPS / DISTS per level: AMT 33.37 / 0.0205 / 0.0254, 30.01 / 0.0621 / 0.0569, 26.93 / 0.0921 / 0.0862; ToonCrafter + rough 28.45 / 0.0449 / 0.0458, 26.00 / 0.1018 / 0.0821, 24.74 / 0.1138 / 0.0863; **H1 29.98 / 0.0388 / 0.0395, 27.35 / 0.0817 / 0.0681, 25.94 / 0.0981 / 0.0836**; oracle (by PSNR, uses the ground truth) 33.59 / 0.0195 / 0.0251, 30.35 / 0.0573 / 0.0528, 27.95 / 0.0758 / 0.0747. H1 minus AMT: level 0 -3.39 [-5.41, -1.61], level 1 -2.66 [-4.61, -0.93], level 2 -1.00 [-2.18, +0.07]. Oracle minus AMT: level 0 +0.21, level 1 +0.34, **level 2 +1.02 [+0.56, +1.48], DISTS -0.0115 [-0.0193, -0.0046]**. Falling Alice: H1 picks ToonCrafter (Chamfer to the sketch: AMT 6.44, ToonCrafter 3.04).
**Scoring.** P-84a FAILS, P-84b FAILS (H1 is 3.4 and 2.7 dB below AMT at levels 0 and 1), P-84c FAILS (H1 at level 2 is below AMT, the oracle 1.02 dB above), P-84d HOLDS. **Decision: NEGATIVE.** **Why (a design error, ours):** the rule is circular: ToonCrafter was conditioned on that very sketch, so its edges match the sketch even when its colours and details are wrong; comparing both models' agreement with the sketch favours the sketch-conditioned model. **Potential:** a perfect switch would gain +1.02 dB and 13% DISTS at level 2 at no cost elsewhere, so a hybrid is worth a fair switch: one that judges only AMT (its own disagreement with the sketch, which is not biased towards either model) with a threshold chosen on held-out triplets (section 84b, pre-registered separately).

### Section 84b (pre-registered before any run): a fair switch, H2
**Rule H2:** switch to ToonCrafter + rough sketch when AMT's OWN disagreement with the rough sketch (symmetric Chamfer between AMT's Canny edges and the sketch lines, at the 512x320 crop) exceeds a threshold tau; otherwise AMT. Only AMT is judged, so the rule is not biased towards the sketch-conditioned model (the flaw of H1). **tau is chosen on 92 held-out VALIDATION triplets** (seeded random sample of the 500 validation triplets of the held-out training folders, `diag_e87/names_val.json`), on which ToonCrafter + rough sketch is generated with the same settings (rough-sketch seeds 200000 + index), by maximising the hybrid's mean PSNR over a grid of tau (the AMT Chamfer quantiles 0, 5, ..., 100%); then applied unchanged to the 92 test triplets. **Predictions.** P-84e: H2 beats AMT at level 2 in PSNR with the CI excluding zero and does not lose more than 0.2 dB at levels 0-1. P-84f: H2 captures at least a third of the oracle's level-2 gain (+1.02 dB). P-84g: H2 picks ToonCrafter for the falling Alice. **Decision rule:** "the hybrid improves on AMT when a rough sketch is available" only if P-84e holds. Otherwise the hybrid is reported as not achieved with a sketch-agreement switch, with the oracle as the potential. Script `scripts/diagnostics/toon_hybrid2.py`; driver `experiments/drivers/driver29.sh` (ToonCrafter on validation after the current run).

### Section 83, final results (all six arms, 92 triplets; `diag_e87/out/scores.npz`)
PSNR / LPIPS / DISTS per level (n = 23 / 24 / 45) and falling Alice:
| | level 0 | level 1 | level 2 | Alice |
|---|---|---|---|---|
| AMT crop 512 | 33.37 / 0.0205 / 0.0254 | 30.01 / 0.0621 / 0.0569 | 26.93 / 0.0921 / 0.0862 | 20.51 / 0.1156 / 0.1537 |
| ToonCrafter, no sketch | 25.32 / 0.0617 / 0.0478 | 22.78 / 0.1364 / 0.0812 | 22.27 / 0.1521 / 0.0919 | 16.98 / 0.1692 / 0.1565 |
| + rough, our style | 28.45 / 0.0449 / 0.0458 | 26.00 / 0.1018 / 0.0821 | 24.74 / 0.1138 / 0.0863 | 21.47 / 0.0796 / 0.1238 |
| + wrong (control) | 24.78 / 0.0588 / 0.0469 | 22.44 / 0.1357 / 0.0841 | 21.11 / 0.1795 / 0.1013 | 15.15 / 0.1988 / 0.1524 |
| + clean, our style | 30.86 / 0.0293 / 0.0357 | 27.76 / 0.0854 / 0.0728 | 26.83 / 0.0897 / 0.0756 | 21.12 / 0.0807 / 0.1271 |
| **+ clean, Anime2Sketch (its own style)** | 30.83 / 0.0256 / 0.0333 | 28.98 / 0.0612 / 0.0598 | **28.35 / 0.0609 / 0.0651** | **22.09 / 0.0714 / 0.1220** |
| + rough, Anime2Sketch (flawed arm) | 25.09 / 0.1171 / 0.0868 | 23.00 / 0.1810 / 0.1246 | 22.82 / 0.1719 / 0.1176 | 17.56 / 0.1555 / 0.1728 |
Paired against AMT (95% CI): **a2s_clean level 2 PSNR +1.42 [+0.34, +2.51], DISTS -0.0211 [-0.0312, -0.0113]**; level 1 PSNR -1.03 [-3.38, +0.80], DISTS +0.0030 [-0.0079, +0.0128]; level 0 PSNR -2.54 [-4.20, -0.88]. clean (our style): level 2 PSNR -0.11 [-1.56, +1.26], DISTS -0.0106 [-0.0220, +0.0003]. Against plain ToonCrafter at level 2: a2s_clean +6.09 dB, clean +4.56, rough +2.48, wrong -1.16.
**Scoring of the remaining predictions.** P-83c (at level 2, matches or beats AMT in DISTS and within 1 dB in PSNR) applied to the better-matched style as the amendment says: **HOLDS for a2s_clean, which beats AMT in both** (PSNR +1.42, DISTS -24%, LPIPS -34%); FAILS for our style's rough arm. P-83f (style match matters): the pre-registered pair (a2s_rough vs rough) is unscorable because of the a2s_rough flaw; the clean pair shows it clearly (a2s_clean beats clean by 1.52 dB at level 2 and 1.2 dB at level 1, same sketch content, different style). **Statement:** with an ideal sketch in the style its encoder was trained on, ToonCrafter beats our best AMT on the hardest class (+1.4 dB, DISTS -24%) and ties it at level 1 in the perceptual metrics; it still loses on easy triplets (colour and detail drift, -2.5 dB). The style match, suggested by the team member, accounts for about 1.5 dB. **Limits:** clean sketches are made from the true frame (an idealised sketch); a realistic ROUGH sketch in ToonCrafter's style has not been tested properly yet (our a2s_rough arm was flawed); one generative sample; 512x320; 92 triplets.

### Section 84b result: the fair switch H2 also FAILS (`diag_e87/out/hybrid2.npz`; ToonCrafter + rough sketch (our style) on 92 validation triplets: `diag_e87/out_val`)
Validation (92 random held-out triplets): AMT 32.453, ToonCrafter + rough 25.225, oracle switch 32.725 (+0.27): ToonCrafter + rough almost never beats AMT on typical triplets, so the PSNR-maximising threshold is "never switch" (tau = the 100% quantile, 197.9). Test: H2 switches in 0% / 4% / 4% of the level-0 / 1 / 2 triplets (the few switches are triplets where AMT's crop has no Canny edges, Chamfer = inf: an artefact, not a decision); H2 minus AMT: level 1 -0.08 [-0.23, +0.00], level 2 -0.17 [-0.49, +0.00], DISTS unchanged; oracle minus AMT at level 2 +1.02. Falling Alice: H2 picks AMT. **Scoring:** P-84e FAILS, P-84f FAILS, P-84g FAILS. **Decision: NEGATIVE.** **Lesson (a design error, ours):** choosing a switching threshold by mean PSNR on a typical held-out sample learns never to switch, because the cases the switch is for (content change) are rare there; a usable switch needs a held-out set rich in hard cases or an objective that weighs them, and a sketch style ToonCrafter reads well (with the clean Anime2Sketch-style sketch it already beats AMT on level 2 on its own, section 83). The automatic hybrid is NOT achieved; the result that stands is section 83's: with a good sketch in its own style, ToonCrafter beats AMT on the hardest cases.

## 2026-11-11 — Section 85: uncertainty-guided compositing: AMT where it can track the motion, ToonCrafter + sketch only where it cannot (pre-registered before any run)
**Motivation (sections 83-84b).** ToonCrafter + a clean sketch in its own style beats AMT on the hardest class (+1.42 dB) but loses on easy triplets (-2.5 dB at level 0) through colour and detail drift; the per-triplet switches H1 and H2 failed, while the ground-truth per-triplet oracle gains +1.02 dB at level 2. The losses and the gains sit in different PIXELS: ToonCrafter wins on the moving, changed drawing and loses on the static background. So we composite per pixel, with a region chosen by AMT's own uncertainty, and ask the animator for a sketch only of that region. This joins our accurate model and the generative model into one pipeline.

**Uncertainty map U (no ground truth, no sketch).** Per pixel, the disagreement between AMT's two committed single-source candidates (the output with the blending mask forced to frame 0 and to frame 1; hook `FORCE_MASK`, section 77): |W0 - W1| averaged over RGB, at ToonCrafter's 512x320 crop, Gaussian-smoothed (sigma 4 px). Where AMT's flows are right the two warps agree; where it cannot track (content change, large motion) they disagree. **Mask:** U > t, dilated 7 px, feathered (Gaussian sigma 3); composite = m * ToonCrafter + (1 - m) * AMT. **t is chosen on the 92 validation triplets** (`diag_e87/names_val.json`) by maximising the composite's mean PSNR over the U quantiles 50, 55, ..., 100% of all validation pixels (100% = AMT alone), then applied unchanged to the 92 test triplets. Lesson from 84b noted: a per-pixel composite can gain on typical triplets too (small moving parts), so a typical validation set is less likely to choose "never"; if it does, that is reported as the result.

**New sketch arm `a2s_rough2` (the realistic case, also the fair version of the flawed `a2s_rough`).** Anime2Sketch's grey sketch degraded WITHOUT binarising: ink = 1 - grey; stroke components of ink > 0.1 deleted with probability 0.3; the remaining ink displaced by the same smooth random field as `roughen` (amplitude 3 px, sigma 20); same seeds (test 100000 + index, validation 200000 + index). Function `roughen_grey` in `models/frame_interp/sketch.py`.

**Arms (92 test triplets, per level, paired 95% bootstrap CIs against AMT crop 512, seed 0, scale 1):**
- C0 (gate, upper bound, uses the ground truth): per-pixel oracle composite of AMT and ToonCrafter + a2s_clean (pick the lower error, error map smoothed with sigma 4, same feathering).
- C1: U-mask composite with ToonCrafter + a2s_clean (full clean sketch).
- C2: U-mask composite with ToonCrafter + a2s_rough2 (full rough sketch).
- C3 (partial sketch): ToonCrafter given the a2s_clean sketch ONLY inside the C1 mask (white elsewhere), composited with the same mask; reported with the sketched share of the frame. Run only if C1 holds.
- also standalone ToonCrafter + a2s_rough2 against AMT (the pending realistic-sketch test).

**Predictions.** P-85a (gate): C0 beats AMT by >= +1.5 dB at level 2 and >= +0.3 dB at levels 0 and 1; if it fails, compositing is dropped. P-85b (main): C1 beats AMT at level 2 in PSNR with the CI excluding zero and is not worse than AMT by more than 0.1 dB at levels 0-1. P-85c: C1 beats standalone ToonCrafter + a2s_clean at every level (compositing removes the drift). P-85d (realistic): C2 beats AMT at level 2 with the CI excluding zero. P-85e: C3 is within 0.3 dB of C1 at level 2 with a sketched share of at most 25% of the frame. P-85f: the falling Alice improves over AMT in C1 and C2. P-85g: C1 captures at least a third of C0's level-2 gain. Standalone a2s_rough2: no prediction of beating AMT (rough-style sketches lost 2.2 dB in section 83); predicted above standalone `rough` (our style) at level 2.

**Decision rule.** "Uncertainty-guided compositing improves on AMT when a sketch is available" only if P-85b holds; "it works with a rough sketch" only if P-85d also holds; "a sketch of the flagged region suffices" only if P-85e holds. DISTS and LPIPS reported alongside; Alice reported but not used for the decision. Caveats fixed in advance: simulated sketches from the true frame, one generative sample (seed 123), 512x320, 92 triplets. Scripts: `scripts/diagnostics/amt_uncertainty_cache.py` (AMT outputs and U for test and validation), `scripts/diagnostics/toon_composite.py` (C0-C2 and tuning), `toon_sketch.py` (arms `a2s_rough2` and `a2s_part`).

**Amendment before any generation (sketch generator).** `roughen_grey` first labelled strokes at ink > 0.1; Anime2Sketch's faint grey halo joined almost all strokes into one component, so only 1% of the ink was deleted on the falling Alice. Changed (before any ToonCrafter run with it) to label strokes at ink > 0.3 and delete each chosen stroke with its halo (dilated 2 px); on Alice 14% of the ink is removed, lines shifted up to 3 px, grey style kept (`diag_e87/alice_rough2_check.png`).

### Section 85, gate result (C0) and a localisation check (`diag_e88/amt_test.npz`; AMT values reproduce section 83 exactly: 33.37 / 30.01 / 26.93)
**C0 (per-pixel oracle composite with ToonCrafter + a2s_clean, uses the ground truth) minus AMT: level 0 +1.35 [+0.85, +1.90], level 1 +2.27 [+1.60, +3.10], level 2 +3.82 [+3.21, +4.43] dB; DISTS level 2 -0.0274 [-0.0358, -0.0193]; Alice 22.95 (AMT 20.51).** P-85a HOLDS (gate passed): per pixel, the potential is almost four times the per-triplet oracle's (+1.02, section 84), because ToonCrafter's wins and losses sit in different regions of the same frame. Caveat: a ground-truth per-pixel choice also picks noise-level wins; smoothing (sigma 4) and the 7 px dilation limit this but it remains an upper bound.
**Localisation (descriptive, not pre-registered):** per-triplet ROC AUC of U for AMT's top-10% error pixels: 0.949 / 0.892 / 0.874 (levels 0 / 1 / 2); for pixels that are in AMT's top 10% AND where ToonCrafter + a2s_clean is better: 0.896 / 0.864 / 0.862. AMT's two-source disagreement marks its own failures well without ground truth.

**Section 85, prior-work check (web search, 2026-11-11; to be cited).** Closest precedent: Plack et al., "Frame Interpolation Transformer and Uncertainty Guidance" (CVPR 2023, Disney Research): the interpolator predicts an error map; for RENDERED (CG) content, the patches with high predicted error are rendered for the middle frame and fed back to the model. So "the interpolator flags where it fails and asks for partial information about the middle frame there" is NOT new. ToonComposer (arXiv 2508.10881): region-wise control, but the USER draws the region where the model generates freely; no failure estimate, no flow-based model, partial sketches shown only qualitatively. What we did not find: (1) the idea for hand-drawn animation, where the extra information is an animator's SKETCH rather than a rendered patch; (2) uncertainty taken from an existing flow model's two-source disagreement without training an error head; (3) per-pixel compositing of a flow-based interpolator with a sketch-guided generative model; (4) a quantitative measure of how much of the frame must be sketched, and with what roughness. Claims will be worded as "to our knowledge" and cite both papers.

### Section 85c (pre-registered before C1 is scored): colour-matched compositing (one change on top of C1)
**Change:** inside the U mask, ToonCrafter's output is colour-corrected before compositing: ToonCrafter + a low-pass (Gaussian, sigma 16 px) of the difference AMT - ToonCrafter, where the low-pass is a normalised convolution over the CONFIDENT pixels only (weight 1 - mask; ToonCrafter's colours elsewhere are taken as the drift estimate), i.e. shapes and lines from ToonCrafter, low-frequency colour from AMT's reliable surroundings. Same mask and same threshold rule as C1 (t re-chosen on validation for this variant). No ground truth. **Prediction P-85h:** the colour-matched composite beats C1 at level 2 and at levels 0-1 in PSNR (CIs excluding zero at least at one level), with DISTS not worse by more than 0.002. **Decision rule:** adopted as the pipeline only if P-85h holds; otherwise C1 stays. Implemented as `--colour` in `toon_composite.py`.

### Section 85d (pre-registered before C1 is scored): ground-truth-free choice among ToonCrafter samples (one change on top of the adopted composite)
**Change:** ToonCrafter + a2s_clean is generated with three sampling seeds (123, as before, plus 7 and 2024; `toon_sketch.py --seed`, files `a2s_clean_s7.png`, `a2s_clean_s2024.png`) on test and validation. Per triplet, the sample used in the composite is the one with the lowest mean absolute difference to AMT over the CONFIDENT pixels (weight 1 - mask, the same mask as the composite); no ground truth. Rationale: a sample that drifts in colour or pose drifts also where AMT is reliable. The threshold is re-chosen on validation with the selection in place. **Prediction P-85i:** the selected-sample composite beats the seed-123 composite at level 2 in PSNR (CI excluding zero), not worse at levels 0-1 by more than 0.1 dB. Also reported (descriptive): the oracle choice among the three samples (by ground truth) as the potential. **Decision rule:** adopted only if P-85i holds.

### Section 85, exploratory (not pre-registered): is the sketch needed? Per-pixel oracle with plain ToonCrafter (no sketch)
Same C0 gate with the sketch-free ToonCrafter output (`none`): oracle composite minus AMT: level 0 +0.12 [+0.04, +0.22], level 1 +0.49 [+0.24, +0.77], level 2 +1.09 [+0.70, +1.56] dB; DISTS level 0 worse (+0.0041), level 2 n.s.; falling Alice 20.69 (AMT 20.51). With the clean sketch the same oracle gives +1.35 / +2.27 / +3.82 and Alice 22.95. **Reading:** even a perfect mask gains little from the generative model alone, and almost nothing on Alice; most of the potential comes from the sketch's information, not from the generator. So a fully automatic (sketch-free) composite is not worth pursuing; the method is "AMT flags, the animator sketches there".

### Section 85, C1 result (`diag_e87/out/composite_a2s_clean.npz`; masks `diag_e88/masks_C1.npz`)
Validation chose the 95% quantile (t = 0.0293; validation PSNR AMT 32.453 -> composite 32.562). Test, masked share of the frame 6.1% / 17.0% / 22.3% (levels 0 / 1 / 2), Alice 16.3%.
PSNR / LPIPS / DISTS: AMT 33.37 / 0.0205 / 0.0254, 30.01 / 0.0621 / 0.0569, 26.93 / 0.0921 / 0.0862; ToonCrafter + a2s_clean alone 30.83 / 0.0256 / 0.0333, 28.98 / 0.0612 / 0.0598, 28.35 / 0.0609 / 0.0651; **C1 32.75 / 0.0197 / 0.0260, 30.19 / 0.0538 / 0.0519, 28.64 / 0.0631 / 0.0663; Alice 22.10 / 0.0854 / 0.1256 (AMT 20.51 / 0.1156 / 0.1537)**.
C1 minus AMT: level 0 -0.62 [-1.43, +0.12], level 1 +0.18 [-1.35, +1.31], **level 2 +1.71 [+0.96, +2.44], DISTS -0.0199 [-0.0270, -0.0128]**; level 1 DISTS -0.0050 [-0.0135, +0.0028]. C1 minus ToonCrafter alone: level 0 +1.92 [+0.80, +3.13], level 1 +1.22 [+0.25, +2.61], level 2 +0.29 [-0.23, +0.84].
**Scoring.** P-85b FAILS on its second part (level 2 holds with the CI above zero, but level 0 loses 0.62 dB, more than the 0.1 allowed). P-85c partly (beats ToonCrafter alone at levels 0 and 1, not significantly at level 2). P-85f HOLDS for C1 (Alice +1.59 dB). P-85g HOLDS (1.71 of the oracle's 3.82, 45%). **Decision (pre-registered rule): the claim "compositing improves on AMT" is NOT made for C1.** What it does show: on the hardest class, the automatic composite beats AMT by +1.71 dB (more than ToonCrafter alone, +1.42) while losing far less on easy triplets (-0.62 against -2.54).
**Per triplet (descriptive):** the losses are a few catastrophes, not a general cost: median C1 minus AMT -0.24 / +0.38 / +1.60, wins 9/23, 17/24, 33/45; worst -6.08 (level 0), -13.84 (level 1, Japan_v2_3_048009_s2), -4.30 (level 2). Inspection of the worst (`diag_e88/worst_L1.jpg`): ToonCrafter redrew the whole frame slightly wider (geometric drift), AMT was right, and U flagged the opening doors (where AMT's two sources disagree although AMT handles them); pasting ToonCrafter's misplaced doors costs 14 dB. U says where AMT MIGHT fail, not where ToonCrafter is better.

### Section 85c result: colour matching FAILS (P-85h)
Validation chose the same t (composite 32.675, better than C1's 32.562 on validation), but on test it is worse than C1 at level 2: minus AMT -0.61 / +0.09 / +1.47 [+0.80, +2.15] (C1: -0.62 / +0.18 / +1.71). Decision: not adopted; C1's plain compositing stays.

### Section 85e (pre-registered now, after seeing C1 and the worst case; one change on top of C1): a drift gate
**Change:** per triplet, ToonCrafter's drift D = mean |ToonCrafter - AMT| over the CONFIDENT pixels (weight 1 - mask, the C1 mask; no ground truth). If D > d, the triplet uses AMT alone (mask set to 0). t stays C1's; d is chosen on the 92 validation triplets by maximising mean PSNR over the D quantiles 50, 55, ..., 100% (100% = no gate). Rationale: a ToonCrafter output that disagrees with AMT where AMT is reliable has drifted (as in the worst case) and should not be trusted where AMT is unsure either. **Prediction P-85j:** gated C1 beats AMT at level 2 (CI excluding zero) and is not worse than AMT by more than 0.1 dB at levels 0 and 1 (i.e. P-85b's criterion). **Decision rule:** if P-85j holds, the claim "uncertainty-guided compositing with a drift gate improves on AMT when a sketch is available" is made, with the caveat that the gate was designed after seeing C1's test failures (the threshold is still chosen on validation only). Option `--drift_gate` in `toon_composite.py`.

### Section 85e result: the drift gate (P-85j FAILS on level 0; fixes level 1)
Validation chose d at the 80% quantile (d = 0.0206; validation PSNR 32.562 -> 32.819). Test (gate removes ToonCrafter from some triplets; masked share 6.1% / 12.1% / 20.0%): gated C1 minus AMT: level 0 -0.62 [-1.43, +0.12] (unchanged: no level-0 triplet is gated), **level 1 +0.53 [+0.05, +1.06] (was +0.18; the -13.8 dB door case is gated), level 2 +1.66 [+0.93, +2.40]**; DISTS level 1 -0.0041 [-0.0084, -0.0006], level 2 -0.0195 [-0.0265, -0.0128]; Alice unchanged (22.10). P-85j fails (level 0 loses 0.62 dB > 0.1). Inspection of the two worst level-0 triplets (`diag_e88/worst_L0.jpg`, low drift, so not gated): ToonCrafter adds a hand that is not there (masked share 9.7%), and the mask covers burnt-in subtitles that ToonCrafter garbles (2.1%); at level 0 AMT is near 40 dB, so small wrong pastes cost several dB.
**Stopping rule for test-driven changes.** The gate was designed after looking at test failures; further fixes found by inspecting these 92 test triplets would overfit them. The pipeline is FROZEN here (section 85f).

### Section 85f (pre-registered; confirmation on fresh test triplets)
**Frozen pipeline:** AMT crop 512 (seed 0, scale 1) + ToonCrafter + a2s_clean sketch (seed 123) composited inside the U mask (t from validation, 95% quantile), with the drift gate (d from validation, 80% quantile); both thresholds as chosen on validation, unchanged. If section 85d (sample selection, pre-registered earlier) passes its own rule on test set 1, it is part of the frozen pipeline; otherwise not. **Fresh test set 2:** 92 ATD-12K test triplets (23 / 24 / 45 per level, as set 1), seeded random (RandomState 20261111) from the test triplets not used in sections 52, 83-85 (`diag_e89/names_test2.json`); nobody has looked at them.
**Predictions (test set 2).** P-85k: the frozen pipeline beats AMT at level 2 in PSNR and DISTS with CIs excluding zero. P-85l: at level 1 it is not worse than AMT (PSNR CI upper bound above zero). P-85m: at level 0 it loses less than 1.0 dB (expected about -0.6, the known cost).
**Decision rule.** The claim "AMT-uncertainty-guided compositing with a sketch-guided generative model improves the hardest class over our best AMT (with a small cost on easy triplets)" is made only if P-85k and P-85l hold on test set 2. The earlier, stricter P-85b criterion (no loss above 0.1 dB at levels 0-1) failed on set 1 and is reported as failed; the claim is the weaker one above.
**Amendment to C3 (partial sketch):** C3 was to run only if C1 held. C1 failed P-85b only on level 0; C3 asks a relative question (partial against full sketch, same mask), so it is run on test set 1 with the gated C1 masks (`diag_e88/masks_C1gate.npz`); P-85e unchanged.

### Section 85g (pre-registered before any extra-seed output exists): two-sided uncertainty: AMT unsure AND ToonCrafter sure
**Idea.** The remaining failures (a hallucinated hand, garbled subtitles, redrawn doors) are content ToonCrafter invents. Invented content varies between sampling seeds; content fixed by the sketch and the key frames does not. So ToonCrafter's per-pixel spread over its three samples (seeds 123, 7, 2024; queued for section 85d) is a ground-truth-free map of where IT is unsure. **Change (one, on top of the frozen gated C1):** composite weight m = soft(U > t) * (1 - soft(S > s)), where S = per-pixel standard deviation across the three samples (mean over RGB, Gaussian sigma 4), and the composited ToonCrafter image is the per-pixel MEDIAN of the three samples (the consensus drawing). t and d as frozen; s chosen on validation by mean PSNR over the S quantiles 50, 55, ..., 100% (100% = no ToonCrafter-side mask). **Prediction P-85n:** on test set 1, the two-sided composite beats the frozen gated C1 at level 0 (removes invented details; CI excluding zero) without losing more than 0.2 dB at level 2. **Decision rule:** of 85d (sample selection) and 85g, at most one joins the frozen pipeline before test set 2: the one whose prediction holds; if both hold, the one with the higher validation PSNR (decided before scoring test set 2).

### Section 85, standalone realistic rough sketch (`a2s_rough2`, test set 1, `diag_e87/out/scores.npz`)
PSNR / LPIPS / DISTS: 28.11 / 0.0415 / 0.0437, 27.09 / 0.0793 / 0.0702, **26.72 / 0.0784 / 0.0740** (levels 0 / 1 / 2); Alice 21.10 / 0.0857 / 0.1280. Minus AMT: level 0 -5.26, level 1 -2.92, **level 2 -0.22 [-1.43, +0.95], DISTS -0.0123 [-0.0219, -0.0032]**. Minus plain ToonCrafter: level 2 +4.45 [+3.46, +5.37]. Against our-style rough (section 83): +1.98 dB at level 2 (prediction "above `rough` at level 2" HOLDS). **Reading:** a rough sketch in ToonCrafter's own style keeps most of the clean sketch's benefit (level 2: 26.72 rough vs 28.35 clean vs 24.74 our-style rough); alone it ties AMT in PSNR on the hardest class and beats it in DISTS (-14%), and beats AMT on Alice (+0.59 dB). The style match matters more than the sketch's precision.

### Section 85h (pre-registered before any run): a style adapter for the animator's own sketch
**Motivation:** sections 83 and 85 show the sketch's STYLE matters more than its precision (level 2: our-style rough 24.74, ToonCrafter-style rough 26.72, clean 28.35). An animator will not draw in Anime2Sketch's style. **Change:** our-style rough sketch (black lines on white, the `rough` arm, same seeds) passed through Anime2Sketch (the extractor ToonCrafter's sketch style comes from) before ToonCrafter; arm `rough_a2s`, standalone, test set 1 (Alice check: `diag_e87/alice_adapter_check.png`, thinner grey strokes). **Prediction P-85o:** at level 2, `rough_a2s` beats `rough` by at least +1.0 dB (CI excluding zero), recovering at least half of the style gap to `a2s_rough2` (+1.98). **Decision rule:** "a style adapter recovers the benefit for sketches in the animator's own style" only if P-85o holds. Caveat: our-style sketches are line maps of the true frame, not real drawings.

### Section 85, C2 result (realistic rough sketch `a2s_rough2` composited): P-85d FAILS
Validation chose "never composite" (t = inf; validation PSNR AMT 32.453, best composite at the 95% quantile 31.619, i.e. -0.83 dB), with or without the drift gate, so C2 as pre-registered equals AMT on test. P-85d fails; P-85f fails for C2 (Alice stays at AMT's 20.51). **Exploratory (not a pre-registered rule; thresholds borrowed from C1 / the gate, t = 0.0293, d = 0.0206):** minus AMT level 0 -1.64 [-2.47, -0.84], level 1 -0.42 [-1.07, +0.20], level 2 +0.58 [-0.26, +1.31]; DISTS level 2 -0.0132 [-0.0201, -0.0067]; Alice 21.20. **Reading:** with a simulated rough sketch, the composite does not improve PSNR over AMT: inside the flagged region the rough sketch puts lines up to 3 px off and drops strokes, which costs pixel accuracy (though level-2 DISTS still improves). The PSNR gain of compositing needs an accurate sketch of the flagged region; a rough sketch helps perceptually only. Same lesson as 84b also applies: typical validation triplets rarely reward compositing.

### Section 85d result: sample selection FAILS (P-85i) (2026-11-12, 02:20; `diag_e88/score_85d.txt`)
Validation re-chose t = 0.0293 (95% quantile) and d = 0.0168 (80% quantile; validation 32.891). Test, selected-sample composite minus the frozen gated C1 (seed 123), paired, 2,000 resamples (`scripts/diagnostics/composite_diff.py`): PSNR level 0 +0.28 [-0.18, +1.04], level 1 **-0.24** [-1.18, +0.45], level 2 **+0.71 [+0.29, +1.17]**; DISTS level 2 -0.0036 [-0.0060, -0.0016]; Alice unchanged (22.10). P-85i fails on its second part (level 1 loses 0.24 dB > 0.1). Not adopted.

### Section 85g result: two-sided composite HOLDS (P-85n), but through the MEDIAN, not the spread mask (`diag_e88/score_85g_frozen.txt`)
Run as pre-registered (t = 0.0293 and d = 0.0206 frozen; s tuned on validation). Validation chose **s = inf** (no ToonCrafter-side mask; validation 33.199 against 32.70 at the 95% quantile and about 32.47 below): the spread mask itself is rejected, so the adopted change is that the composited ToonCrafter image is the per-pixel median of the three samples (seeds 123, 7, 2024) and the drift gate is computed on that median.
Test set 1, minus the frozen gated C1: PSNR **level 0 +0.83 [+0.40, +1.52], level 1 +0.88 [+0.49, +1.38], level 2 +1.32 [+0.89, +1.79]**; DISTS n.s. at all levels (level 2 -0.0011 [-0.0037, +0.0011]); **Alice 24.26 (gated C1 22.10, AMT 20.51)**. Minus AMT: level 0 +0.21 [-0.43, +0.79], level 1 +1.41 [+0.85, +2.08], **level 2 +2.97 [+2.29, +3.65]**; DISTS level 2 -0.0206 [-0.0275, -0.0140]; masked share 6.1 / 12.2 / 21.2%. The median ToonCrafter alone is also much better than one sample (level 2 30.45 vs 28.35; Alice 24.64 vs 22.09): averaging samples removes per-sample inventions and drift.
P-85n HOLDS (level 0 CI above zero; level 2 gains). With d re-tuned on validation (0.0168, descriptive) the result is the same within 0.15 dB. **Reading:** the hypothesis "ToonCrafter's sample spread marks its inventions" is not supported (validation rejects the mask); the useful part is the consensus image. Cost: three ToonCrafter samples per frame instead of one. **Decision (pre-registered rule of 85g: only 85g holds): the median of three samples joins the frozen pipeline.** Frozen pipeline for test set 2: AMT crop 512 + per-pixel median of ToonCrafter + a2s_clean seeds 123 / 7 / 2024, U mask t = 0.0293, drift gate d = 0.0206 on the median, s = inf. Seeds 7 and 2024 queued on test set 2 (`experiments/drivers/driver31.sh`).
**Test-set-2 protocol (fixed now, before test set 2 is scored):** primary = the pipeline above, scored once with all thresholds fixed (`toon_composite.py --arm a2s_clean --samples _s7,_s2024 --two_sided --drift_gate --t 0.0293 --d 0.0206 --s inf`); P-85k / l / m and the 85f decision rule apply to it. Secondary, reported alongside but not used for the decision: the 85f pipeline with one sample (gated C1, seed 123).

### Section 85, C3 result (partial sketch): P-85e FAILS (`diag_e88/score_C3.txt`)
ToonCrafter given the a2s_clean sketch only inside the gated C1 mask (white elsewhere), composited with t = 0.0293 and its own drift gate (d = 0.0206). Standalone, the partial-sketch output is much worse than with the full sketch (level 2 25.53 vs 28.35; level 0 26.80 vs 30.83) and the gate removes 18 triplets (C1: 7). C3 minus gated C1: PSNR level 0 -0.86 [-1.29, -0.41], level 1 -0.56 [-1.02, -0.16], **level 2 -0.97 [-1.65, -0.38]**; DISTS worse at every level; sketched share 4.9 / 8.7 / 18.1%; Alice 21.61 (C1 22.10). C3 minus AMT at level 2: +0.69 [-0.10, +1.50]. P-85e fails (more than 0.3 dB below C1). **Reading:** ToonCrafter reads blank areas of the control frame as "no lines here", not "unknown", and redraws the unsketched parts badly; the drift spreads into the flagged region. With this generator, the animator must sketch the whole frame; a partial-sketch claim would need a generator trained with masked controls (as ToonComposer's region-wise control is).

### Section 85h result: style adapter FAILS (P-85o) (`diag_e88/score_adapter.txt`)
Standalone, test set 1: `rough_a2s` 28.43 / 25.64 / **24.79** (levels 0 / 1 / 2), Alice 20.93; `rough` 28.45 / 26.00 / 24.74; `a2s_rough2` 28.11 / 27.09 / 26.72. rough_a2s minus rough at level 2: +0.05 dB (P-85o needed +1.0). **Correction of the earlier reading:** the gap between `rough` and `a2s_rough2` is not a style gap: Anime2Sketch applied to the TRUE frame captures more of the drawing (interior lines, shading boundaries) than our line map, and restyling our sketch afterwards cannot add that information. "The style matters more than the precision" (section 85, standalone a2s_rough2) is withdrawn; the sketch's information content is what matters.

### Section 85f result: CONFIRMED on fresh test set 2 (2026-11-12, 03:20; `diag_e89/score_primary.txt`, `score_secondary.txt`)
Scored once, all thresholds fixed as recorded before scoring (t = 0.0293, d = 0.0206, s = inf; median of ToonCrafter + a2s_clean seeds 123 / 7 / 2024). 92 unseen triplets (23 / 24 / 45); Alice is not in this set. Masked share 7.8 / 13.4 / 21.8%.
PSNR / LPIPS / DISTS: AMT 33.11 / 0.0252 / 0.0269, 28.36 / 0.0467 / 0.0426, 27.98 / 0.0803 / 0.0718; **pipeline 33.27 / 0.0225 / 0.0279, 29.87 / 0.0355 / 0.0426, 30.27 / 0.0562 / 0.0581**.
Pipeline minus AMT: level 0 **+0.16 [-0.60, +0.95]**, level 1 **+1.51 [+0.96, +2.08]**, level 2 **+2.29 [+1.59, +3.02]**, DISTS level 2 **-0.0137 [-0.0188, -0.0089]** (level 0 +0.0010 n.s., level 1 0.0000 n.s.). Oracle (C0) potential +1.86 / +2.93 / +4.24.
**P-85k HOLDS** (level 2 PSNR and DISTS CIs exclude zero). **P-85l HOLDS** (level 1 is better than AMT, CI above zero). **P-85m HOLDS** (level 0 +0.16, no loss). **Decision (pre-registered): the claim is made:** AMT-uncertainty-guided compositing with a sketch-guided generative model (median of three samples, drift gate) improves the hardest class over our best AMT by +2.3 dB PSNR (and DISTS), improves the medium class, and costs nothing measurable on easy triplets, given a clean sketch of the middle frame.
Secondary (one sample, the 85f pipeline before 85g): minus AMT -0.72 [-1.60, +0.06] / +1.08 [+0.45, +1.66] / +0.84 [+0.08, +1.65]; the median-of-three pipeline minus it: +0.88 [+0.38, +1.48] / +0.43 [-0.12, +0.95] / +1.45 [+0.95, +1.98], so the 85g gain also replicates on unseen data.
**Limits of the claim (fixed in advance):** simulated sketches (Anime2Sketch on the true middle frame; a rough version of the same sketch did not give a PSNR gain, C2; a partial sketch did not work with this generator, C3); one dataset (ATD-12K), 512x320; 92 + 92 triplets; three ToonCrafter samples per frame (about 3 x 20 s on our GPU); the gate and the median were chosen after looking at test set 1, and test set 2 is the confirmation.

## 2026-11-12 — Section 86: the frozen compositing pipeline on a second interpolator, and the sketch budget curve (pre-registered before any run)
### 86a: RIFE 4.26 + our recipe as the base model
**Why.** Section 85 is shown for one interpolator (AMT). If the idea is general, "an interpolator's own two-source disagreement marks where a sketch-guided generator should take over", it should transfer to a different architecture. RIFE + our recipe (section 80, `runs/RIFE426_lpips/best.pth`, inference scale 1) is our perceptually best model, and its output is literally mask * W0 + (1 - mask) * W1 with warps of the two key frames along its final flows.
**Uncertainty map (one change: the base model).** U_RIFE = |W0 - W1| averaged over RGB, Gaussian sigma 4, at ToonCrafter's 512x320 crop, with W0, W1 = the two key frames warped by RIFE's final flows (recomputed from `flow_list[-1]`, no change to the model). Script `scripts/diagnostics/rife_uncertainty_cache.py` (same layout as `amt_uncertainty_cache.py`).
**Pipeline (frozen design, thresholds re-chosen because U has a different scale):** per-pixel median of ToonCrafter + a2s_clean seeds 123 / 7 / 2024 (the outputs already generated; ToonCrafter does not depend on the base model), U_RIFE mask, drift gate on the median, s = inf; t and d chosen on the 92 validation triplets by the section-85 rules (U quantiles 50..100%, then D quantiles 50..100%).
**Prediction P-86a (test set 2, the confirmation set; nothing about RIFE was tuned on it):** the composite beats RIFE + recipe at level 2 in PSNR and DISTS (CIs excluding zero), is not worse at level 1 (PSNR CI upper bound above zero), and loses less than 1.0 dB at level 0. Test set 1 reported alongside (descriptive). Also reported: the RIFE composite against the AMT composite (no prediction).
**Decision rule.** "The compositing pipeline transfers to a second interpolator" only if P-86a holds on test set 2.
### 86b: sketch budget curve (descriptive, no prediction)
With the frozen AMT pipeline (median of three, d = 0.0206), sweep t over the validation U quantiles 50, 60, 70, 80, 85, 90, 95, 97.5, 99% and report per level the mean masked share of the frame and the PSNR gain over AMT, on test sets 1 and 2. Purpose: a poster plot of "how much of the frame the generator replaces" against the gain. Thresholds are not re-chosen from this curve. Script `scripts/diagnostics/budget_curve.py`.

### Section 86a result: the pipeline TRANSFERS to RIFE + our recipe (P-86a HOLDS) (`diag_e90/score_rife_test1.txt`, `score_rife_test2.txt`)
Caches `diag_e90/rife_{test,val,test2}.npz` (`rife_uncertainty_cache.py`). Validation chose t = 0.0273 (95% quantile; 32.342 -> 32.592) and d = 0.0513 (85% quantile; 32.698). RIFE + recipe at the 512x320 crop: set 2 32.95 / 28.13 / 28.22 (levels 0 / 1 / 2).
**Test set 2, composite minus RIFE + recipe: level 0 +0.35 [-0.42, +1.15], level 1 +1.67 [+1.10, +2.23], level 2 +2.47 [+1.70, +3.23]; DISTS level 2 -0.0046 [-0.0086, -0.0008]** (level 0 +0.0025 [-0.0000, +0.0050], level 1 +0.0025 n.s.). Masked share 9.1 / 14.3 / 22.0%. Test set 1 (descriptive): +0.34 / +0.94 / +2.77, DISTS level 2 -0.0040 n.s.; Alice 24.04 (RIFE 20.43).
P-86a HOLDS on all parts. **Decision: "the compositing pipeline transfers to a second interpolator" is stated.** RIFE composite minus AMT composite: set 1 -0.13 / -0.56 / -0.03 (n.s.), set 2 +0.03 / -0.08 / +0.41 [+0.09, +0.90]; the two final systems are about equal in PSNR; the DISTS gain over the base model is smaller for RIFE because RIFE + recipe is already perceptually sharper.

### Section 86b result: sketch budget curve (descriptive; `diag_e90/budget_curve.txt`, `.npz`)
Masked share (L0 / L1 / L2) and gain over AMT (dB), set 1 | set 2:
- 99% quantile: 0.8 / 1.3 / 5.7% -> +0.31 / +0.44 / +1.26 | 1.1 / 2.9 / 4.4% -> +0.44 / +0.42 / +1.10
- 97.5%: 2.5 / 4.6 / 11.2% -> +0.33 / +0.89 / +2.07 | 4.0 / 6.4 / 10.6% -> +0.38 / +0.93 / +1.73
- **95% (frozen): 6.1 / 12.1 / 21.2% -> +0.21 / +1.41 / +2.97 | 7.8 / 13.4 / 21.8% -> +0.16 / +1.51 / +2.29**
- 90%: 14.3 / 19.4 / 34.4% -> +0.09 / +1.71 / +3.44 | 17.0 / 23.0 / 35.3% -> +0.00 / +1.82 / +2.84
- 80%: 26.5 / 30.5 / 49.5% -> -0.36 / +1.61 / +3.61 | 32.2 / 35.4 / 48.7% -> -0.36 / +1.95 / +2.84
- 50%: 67-80% of the frame -> level 0 -0.76 to -0.97, level 2 +2.8 to +3.6
**Reading:** the generator needs to replace only about 5% of a hard frame for +1.1-1.3 dB and about 11% for +1.7-2.1 dB; the level-2 gain saturates near 35-50%; replacing more costs on easy triplets. The frozen 95% point is on the cautious side (90% would have been slightly better on both sets); not re-chosen.

### Section 86, overall check (descriptive; all 92 triplets of a set together, paired CIs)
Composite minus base model: set 1 AMT +1.87 [+1.40, +2.30] dB, DISTS -0.0110; set 2 AMT +1.56 [+1.10, +2.02], DISTS -0.0065 [-0.0097, -0.0034]; set 2 RIFE +1.73 [+1.24, +2.23], DISTS -0.0010 n.s.
**Composite minus the median ToonCrafter + sketch ALONE: set 1 +0.27 [-0.37, +0.96], set 2 +0.00 [-0.40, +0.41] (RIFE base +0.20 [-0.15, +0.55]); DISTS -0.003 to -0.006.** Per level (set 2): +0.99 [+0.02, +2.04] at level 0, -0.15 at level 1, -0.00 at level 2.
**Honest reading for the poster:** most of the gain over AMT comes from the sketch-guided generator with the median of three samples (section 85g); averaged over all triplets the composite is NOT more accurate than that generator alone. What compositing adds: (1) easy triplets keep the interpolator's accuracy (+1.0 dB over the generator at level 0); (2) outside the flagged region (78-93% of the frame) the output is the interpolator's pixels, so static backgrounds and text are not redrawn; (3) a small, significant DISTS gain over the generator on the RIFE base. The claim of section 85f (vs AMT) stands; "compositing beats the generator alone" is NOT claimed.

### Section 86c: Alice poster figure (`diag_e90/alice_figure.png`, outside the repository; ATD-12K frames, not to be published without checking the terms)
`scripts/diagnostics/alice_figure.py` (sketch from `save_a2s_sketch.py`): key frames, AMT 20.51 dB, U with the mask outline (16.4% of the frame, on Alice's arm and dress), simulated sketch, median ToonCrafter 24.64 dB, composite 24.26 dB, ground truth.

### Section 86d (pre-registered before any Sakuga generation): replication of the frozen pipeline on a second source (Sakuga)
**Data.** Sakuga held-out-video TEST triplets (`sakuga_triplets`, 480p web video, JPG; never used for training or tuning any model here; coursework only). Eligible: widescreen frames (width / height >= 1.6, so ToonCrafter's 512x320 crop needs no padding) and not in `leak_flagged.csv`: 720 triplets from 30 videos. Sakuga has no difficulty levels, so the levels are the TERTILES of AMT crop-512 PSNR over the 720 eligible triplets (`diag_e79/eval_sakuga_S.csv`; this uses the ground truth only to define the slices, as the earlier hard slice did). 30 triplets per tertile, seeded random (RandomState 20261112), `diag_e91/names_sakuga.json` (90 triplets).
**Pipeline: exactly the frozen AMT pipeline of section 85 with ATD-12K's thresholds (t = 0.0293, d = 0.0206, s = inf; median of ToonCrafter + a2s_clean seeds 123 / 7 / 2024); nothing re-tuned on Sakuga.** Sketches from the true middle frame (Anime2Sketch), as on ATD-12K. `toon_sketch.py` and `amt_uncertainty_cache.py` get `--split sakuga`.
**Prediction P-86d:** hardest tertile: composite beats AMT in PSNR and DISTS (CIs excluding zero); middle tertile: not worse in PSNR (CI upper bound above zero); easiest tertile: loses less than 1.0 dB. Also reported: composite against the median ToonCrafter alone (no prediction).
**Decision rule.** "The pipeline replicates on a second source with thresholds transferred unchanged" only if P-86d holds. Caveats fixed now: 90 triplets from at most 30 videos (triplet-level bootstrap ignores clustering by video); web-video compression; tertiles defined by AMT's own PSNR.

### Section 86e: seam check by inspection (not a human study; `diag_e90/seam_check.jpg`, outside the repository)
The four test-set-2 triplets with the largest replaced share (51-60% of the frame): AMT | composite | composite with the mask outline | ground truth, viewed at 0.75 scale. No seam is visible along the mask outline in any of the four (the mask is feathered, and inside it ToonCrafter's colours match AMT's closely once the drift gate has passed). Three of the four gain 3.4-3.6 dB (AMT's ghosted limbs and blurred face are replaced by clean drawings); the fourth (`Japan_v2_1_058398_s3`, a sparkling portal effect) loses 3.1 dB without a visible seam: the generator redraws the fine sparkle texture differently. One viewer (the author's assistant), downscaled; the seam question for the poster stays a pilot until outside raters see full-size frames.

### Section 86d result: Sakuga replication PARTLY holds; P-86d FAILS on DISTS (`diag_e91/score_sakuga.txt`)
Frozen pipeline, ATD-12K thresholds unchanged, 90 Sakuga test triplets (tertiles of AMT PSNR; level 2 = hardest). AMT 33.43 / 23.86 / 18.07; composite 33.73 / 25.39 / 19.25; median ToonCrafter + sketch alone 32.25 / 27.94 / 22.86.
Composite minus AMT: easiest +0.31 [-0.25, +0.89], middle **+1.53 [+0.64, +2.55]**, hardest **+1.18 [+0.38, +2.10]**, DISTS hardest -0.0062 [-0.0153, +0.0002]; overall +1.01 [+0.56, +1.51].
**Scoring:** P-86d fails on one part: the hardest-tertile PSNR gain holds (CI above zero), middle and easiest parts hold, but the hardest-tertile DISTS CI just includes zero. **Decision (pre-registered): "replicates on a second source" is NOT stated in full; stated: the PSNR gain over AMT replicates on Sakuga with thresholds transferred unchanged (+1.2 dB hardest, +1.5 dB middle, no cost on easy).**
**Why the gain is smaller (descriptive):** the drift gate switches the generator off for 23 of 30 hardest triplets (middle 13, easiest 7). On Sakuga's hardest frames (AMT 18 dB, large camera and character motion) AMT is wrong almost everywhere, so the generator disagrees with AMT on the "confident" pixels too, and the gate (which assumes AMT is right outside the flagged region) wrongly reads that as drift. Here the composite is far below the generator alone (overall -1.56 [-2.58, -0.48]; hardest -3.62).
**Exploratory (not pre-registered; a test-driven change, not to be claimed): without the drift gate** the composite gains +0.39 / +2.35 / **+3.09 [+2.19, +3.98]** over AMT, DISTS hardest -0.0364 [-0.0554, -0.0212], still -1.7 dB below the generator alone on the two harder tertiles. **Lesson:** the gate's threshold is source-dependent (it encodes how often AMT is globally wrong); a gate that does not rely on AMT being right elsewhere, or a threshold set on validation data from the target source, is future work. The masked share on Sakuga's hardest tertile (12% with the gate) is far below what the budget curve says pays off there.

## 2026-11-12 — Sections 87-89 (pre-registered before any run)
### Section 87: a source-independent drift gate (static-pixel gate)
**Why.** Section 86d: the drift gate (mean |ToonCrafter - AMT| on AMT's confident pixels) wrongly switched the generator off on 23 of 30 hard Sakuga frames, where AMT is wrong almost everywhere. **Change (one, replacing the drift gate):** measure drift only on STATIC pixels, where the two key frames agree, so the right answer is known without trusting AMT: static map S0 = Gaussian(sigma 2) of max over RGB |I0 - I1| at the 512x320 crop, static = S0 < e with e = 0.03 fixed now; D_static = mean |median ToonCrafter - AMT| over static pixels outside the U mask (weight static * (1 - m)). If D_static > d_s the triplet uses AMT alone; if fewer than 1% of the pixels are static, there is no gate (the generator is used). d_s is chosen on the 92 ATD-12K validation triplets (D_static quantiles 50..100%), everything else frozen (median of seeds 123 / 7 / 2024, t = 0.0293, s = inf). The cache scripts store S0 as `s_<name>`; `toon_composite.py --static_gate`.
**Fresh Sakuga set 2:** 90 new triplets, same rules as section 86d (widescreen, not leak-flagged, tertiles of AMT PSNR over the 720 eligible, 30 per tertile), disjoint from set 1, RandomState 20261113 (`diag_e91/names_sakuga2.json`).
**Predictions.** P-87a (Sakuga set 2): the static-gate pipeline beats AMT on the hardest tertile in PSNR and DISTS (CIs excluding zero); middle tertile not worse (PSNR CI upper bound above zero); easiest tertile loses less than 1.0 dB. P-87b (Sakuga set 2): the static gate beats the old drift gate on the hardest tertile in PSNR (CI excluding zero). P-87c (ATD-12K test set 2): the static gate is not worse than the old gate by more than 0.2 dB (mean) at any level.
**Decision rule.** The static gate replaces the drift gate in the pipeline only if P-87a, P-87b and P-87c all hold; then "the pipeline works across sources with one set of thresholds" is stated. Sakuga set 1 is reported as descriptive only (seen).

### Section 88: how many generator samples (descriptive, no prediction)
Extra ToonCrafter + a2s_clean samples on test set 1 with seeds 11, 42, 99, 314, 2718. With the frozen pipeline (t = 0.0293, d = 0.0206, median, s = inf), report per level the gain over AMT and the median ToonCrafter's own PSNR for k = 1 (seed 123), 2 (123, 7), 3 (123, 7, 2024), 5 (+11, 42), 8 (+99, 314, 2718), with the time per frame. For a cost-versus-gain poster plot; the pipeline's k = 3 is not re-chosen from it.

### Section 89: video demo and flicker check (descriptive)
Clip 111170 (Sakuga mirror, the presentation demo clip, coursework only, not published), same 97-frame window, centre-cropped to 16:10 (640x400) so that ToonCrafter's crop needs no padding; 48 x2 triplets (`diag_e92/clip`, `scripts/diagnostics/clip_triplets.py`). The frozen pipeline fills every dropped frame (AMT, ToonCrafter seeds 123 / 7 / 2024 with the simulated sketch of the dropped frame, composite). Reported: PSNR of the dropped frames for AMT, median ToonCrafter and the composite; a flicker proxy defined now: per dropped frame, mean |G(output - truth)| with G a Gaussian of sigma 8 (low-frequency colour and brightness error, which shows up as flicker when generated frames alternate with real ones); x2 videos for viewing. No prediction; a demonstration.

### Section 87, interim (before Sakuga set 2 exists)
Validation (ATD-12K, 92) chose d_s = 0.1105 (95% quantile of D_static; validation 33.228 against 33.100 without a gate and 33.199 with the old drift gate); no validation triplet has fewer than 1% static pixels. The static gate is loose: it fires only on large redraws of unchanging areas. **P-87c (ATD test set 2): HOLDS**: static gate minus old gate +0.00 / +0.00 / +0.21 [+0.00, +0.58] dB, DISTS level 2 -0.0024 n.s.; static-gate pipeline on set 2: 33.27 / 29.87 / 30.48 (minus AMT +0.16 / +1.51 / +2.50).
Sakuga set 1 (seen; descriptive): gates 3 / 0 / 1 triplets (old gate 7 / 13 / 23); minus AMT +0.39 / +2.35 / +3.09 [+2.19, +3.98], DISTS hardest -0.0364 [-0.0554, -0.0212] (equal to the no-gate result to two decimals). P-87a and P-87b are decided on Sakuga set 2 (generation running, `driver33.sh`).

### Section 90 (pre-registered before any drawing): hand-drawn sketch pilot
**Frames:** 12 level-2 triplets of ATD-12K test set 2 drawn at random (RandomState 20261114) plus the falling Alice (reported separately): `CSC490/human_sketch/names.json`; crops in `human_sketch/frames/` (outside the repository; copyrighted stills, coursework only). Drawing page `human_sketch/draw.html` (local): key frames above, a white 512x320 canvas, optional faint ground-truth overlay; files saved as `NAME_trace.png` (overlay used) or `NAME_keys.png` (drawn from the key frames only).
**Procedure:** each drawing is fed to ToonCrafter as the control frame (seeds 123 / 7 / 2024, mapped back to frame size as in arm `a2s_part`), then the frozen pipeline (median, U mask t = 0.0293, the gate adopted by section 87's rule, s = inf). Compared on the same triplets with AMT and with the simulated Anime2Sketch sketch.
**Predictions (pilot, one drawer).** P-90a: with traced hand sketches the pipeline beats AMT on the 12 level-2 triplets (mean PSNR gain > 0, paired CI reported; n = 12 is small, so a CI including zero is reported as inconclusive, not as failure). P-90b: hand sketches give less than the simulated sketch (they carry fewer interior lines); the gap is reported. Drawings from the key frames only (if any) are reported separately and descriptively.
**Decision rule:** "works with a real hand-drawn sketch (pilot, one drawer)" only if P-90a's mean gain is positive with the CI above zero; otherwise reported as inconclusive or negative.

**Section 90, amendment (2026-11-12, before any generation with the drawings):** the drawing page labelled 8 of the first 9 files `_keys` although the ground-truth overlay was on (the checkbox stayed ticked across frames while the label reset per frame). An overlay of each drawing on the ground truth and on key frame 0 shows that all 9 follow the ground-truth lines, so all 9 are traced; renamed to `_trace`; page fixed (the label now also reads the checkbox). Drawings so far: 9 of the 12 level-2 frames (missing: Japan_v2_2_151160_s1, Japan_v2_3_056088_s3, Japan_v2_3_058024_s2) and not Alice.

### Section 90 result: hand-drawn sketches (pilot, one drawer, 10 traced drawings): P-90a FAILS (`diag_e93/score_hand.txt`, `score_a2s_clean.txt`)
9 of the 12 pre-selected level-2 frames of test set 2 plus Alice, all traced over the faint ground truth (section 90 amendment). Frozen pipeline as in section 85f (median of seeds 123 / 7 / 2024, t = 0.0293, drift gate d = 0.0206, s = inf; section 87 is not decided yet), same frames for the simulated Anime2Sketch sketch.
9 hard frames, PSNR / DISTS: AMT 29.91 / 0.0494; **hand-sketch pipeline 28.15 / 0.0570 (minus AMT -1.76 [-3.02, -0.83], DISTS +0.0076 [+0.0019, +0.0149])**; median ToonCrafter with the hand sketch alone 25.41; simulated-sketch pipeline on the same frames 31.36 (minus AMT +1.45 [+0.64, +2.26]); hand minus simulated -3.21 [-4.15, -2.18]. Alice: AMT 20.51, hand 20.91 (ToonCrafter alone 20.01), simulated 24.26. The drift gate switched the generator off in 1 of 10 (Japan_v2_1_081017_s2).
**Scoring:** P-90a FAILS (the hand-sketch pipeline is WORSE than AMT, CI below zero). P-90b holds strongly (hand sketches give much less than the simulated sketch). **Decision: "works with a real hand-drawn sketch" is NOT stated; the pilot is a negative result.**
**Inspection (`diag_e93/hand_check.jpg`):** the traced lines are accurate (section 90 amendment overlay), so the failure is not the drawing's precision. ToonCrafter renders the hand strokes literally as thick black outlines on the character (the lion is drawn with heavy black contours; eye colour changes) and shifts the background colours (a warm cast on the girl's frame). This is the same failure as our own black-line sketch style in section 83 (`clean`, a line map of the TRUE frame: 26.83 at level 2 against 28.35 for Anime2Sketch's grey strokes) and fits sections 85 C3 and 85h: ToonCrafter's sketch encoder was trained on Anime2Sketch output (thin grey strokes with interior detail) and is brittle to anything else: blank areas, missing interior lines and uniform black strokes.
**Consequence for the claims:** every positive result of sections 85-87 holds only for sketches in Anime2Sketch's style; with the generator used here, a real animator's sketch (even an accurate trace) does not help. The method's value with real sketches depends on a sketch-guided generator that accepts real drawing styles (for example one fine-tuned on hand-drawn roughs, or a style adapter that works on real drawings; the 85h adapter failed on simulated sketches). One drawer, 10 frames, traced: a pilot, but a clear one.

### Section 90b (pre-registered before any run; the last experiment before the results freeze): converting the hand drawings toward Anime2Sketch's style
**Why.** Section 90: ToonCrafter renders the hand strokes literally as thick black outlines. **Two conversions of the same 10 traced drawings** (arms in `toon_sketch.py`, mapped to frame size first): `hand_thin` = morphological skeleton of the ink, dilated 1 px, Gaussian sigma 0.8, drawn at 70% grey (thin grey strokes, no new content); `hand_a2s` = the drawing passed through Anime2Sketch (the 85h adapter, here on real drawings). Seeds 123 / 7 / 2024; frozen pipeline and frames exactly as section 90.
**Prediction P-90c:** at least one conversion makes the pipeline beat AMT on the 9 hard frames (mean PSNR gain with the CI above zero). Expected: unlikely (85h failed on simulated sketches; the drawings lack interior detail), about 25%.
**Decision rule.** "A simple style conversion makes real hand sketches usable (pilot, one drawer)" only if P-90c holds; if only one arm passes, it is stated with the caveat that two conversions were tried on the same 10 frames. Otherwise section 90's negative stands. **After this run all results are frozen for the poster.**

### Section 87 result (fresh Sakuga set 2, 90 triplets; `diag_e91/score_sakuga2_static.txt`, `score_sakuga2_old.txt`)
AMT 31.04 / 23.67 / 17.47 (tertiles easiest / middle / hardest). Static-gate pipeline (d_s = 0.1105 from ATD validation): 31.48 / 25.75 / 19.70; old drift gate: 31.36 / 24.95 / 18.65; median ToonCrafter alone 30.67 / 27.33 / 21.90. Triplets gated: static 1 / 1 / 1, old 8 / 17 / 19.
Static gate minus AMT: easiest +0.44 [-0.32, +1.17], middle **+2.07 [+1.08, +3.22]**, hardest **+2.23 [+1.33, +3.25]**, DISTS hardest -0.0112 [-0.0255, +0.0031] (n.s.). Old gate minus AMT: +0.32 / +1.27 [+0.47, +2.26] / +1.18 [+0.44, +2.15], DISTS hardest -0.0079 [-0.0169, -0.0008]. **Static minus old gate: +0.12 / +0.80 [+0.07, +1.60] / +1.05 [+0.41, +1.82]**, DISTS n.s.
**Scoring.** P-87a FAILS on one part (hardest-tertile PSNR holds, middle and easiest hold, but the hardest-tertile DISTS CI includes zero). P-87b HOLDS (the static gate beats the old gate on the hardest tertile by +1.05 dB, CI above zero). P-87c HOLDS (section 87 interim). **Decision (pre-registered: replace only if all three hold): the static gate is NOT adopted; the frozen pipeline keeps the old drift gate, and "the pipeline works across sources with one set of thresholds" is NOT stated.**
**What may be stated (P-87b, pre-registered):** the cause of the Sakuga shortfall was identified (the drift gate assumes AMT is right outside the flagged region) and a gate that measures drift only on unchanging pixels removes it: it gates 3 instead of 44 of 90 Sakuga triplets and gains +1.05 dB on the hardest third over the old gate on unseen data, with no cost on ATD-12K. The DISTS criterion is missed (the perceptual gain is in the right direction but not significant on 30 triplets). The composite remains below the median ToonCrafter alone on the two harder Sakuga tertiles (-1.6 / -2.2 dB): on Sakuga, where AMT is far worse than on ATD-12K, the U mask (t from ATD-12K) replaces too little.

### Section 89 result: video demo and flicker check (`diag_e92/clip_scores.txt`, videos in `diag_e92/videos/`, outside the repository)
48 dropped frames of clip 111170 (an effects shot: drifting clouds and smoke, no character). PSNR / flicker proxy (mean |G8(output - truth)|, in /255) / its mean frame-to-frame change: **AMT 35.13 / 3.38 / 2.66; median ToonCrafter + sketch 22.28 / 15.55 / 9.85; composite 35.14 / 3.38 / 2.66.** The drift gate switched the generator off in 46 of 48 frames (masked share 0.1%), so the composite equals AMT.
**Reading:** on this shot the generator fails badly (it invents and moves cloud shapes; `diag_e92/clip_check.jpg`) and would flicker strongly (4.6x AMT's low-frequency error, alternating with real frames), and the gate correctly refuses it: the pipeline does not make an easy video worse. The demo shows the safety behaviour, not a gain; a character shot with large motion would be needed to show the repair in motion. One clip; descriptive.

### Section 90b result: converting the hand drawings does NOT help; P-90c FAILS (`diag_e93/score_hand_thin.txt`, `score_hand_a2s.txt`)
Same frozen command as section 90 (t 0.0293, d 0.0206, s inf, median of seeds 123 / 7 / 2024), 9 hard frames + Alice. Pipeline minus AMT on the 9 hard frames: raw hand drawings -1.76 dB [-3.02, -0.83] (section 90), **thinned (hand_thin) -1.54 [-2.81, -0.63]**, **Anime2Sketch of the drawing (hand_a2s) -1.76 [-2.96, -0.80]**; DISTS worse in both (+0.0082, +0.0087, CIs above zero). Median ToonCrafter alone on those frames: 25.41 (raw) / 25.80 (thin) / 25.75 (a2s) against 32.07 with the simulated sketch on the same frames (`score_a2s_clean.txt`; pipeline 31.36, i.e. +1.45 over AMT), so the conversions move the generator by under 0.4 dB of a 6.7 dB gap. Alice: 20.91 (raw) / 21.04 (thin) / 21.05 (a2s), against 24.26 with the simulated sketch.
**Scoring.** P-90c FAILS for both arms (both CIs entirely below zero). **Decision (pre-registered): section 90's negative stands.** A simple style conversion does not make one person's traced drawings usable with this generator; the gap is in content (the simulated sketch is extracted from the true frame and carries its interior lines and exact shapes), not only line style. Pilot, one drawer, 10 drawings.

### Section 88 result: how many generator samples (descriptive; `diag_e88/score_88_k{1,2,3,5,8}.txt`)
Test set 1 (the development test set, NOT fresh), frozen thresholds, median over the first k seeds (123; 7; 2024; 11, 42; 99, 314, 2718). k = 1 runs without the median (single sample). Reproduction checks pass: k = 1 equals section 85 (+1.66, Alice 22.10) and k = 3 equals 85g (+0.21 / +1.41 / +2.97, Alice 24.26).

| k | time / frame | composite minus AMT, PSNR L0 / L1 / L2 (95% CI on L2) | DISTS L2 minus AMT | median ToonCrafter alone, PSNR L0 / L1 / L2 | its DISTS L2 | Alice (composite) |
|---|---|---|---|---|---|---|
| 1 | ~20 s | -0.62 / +0.53 / +1.66 [+0.93, +2.40] | -0.0195 | 30.83 / 28.98 / 28.35 | 0.0651 | 22.10 |
| 2 | ~39 s | -0.08 / +1.22 / +2.47 [+1.83, +3.11] | -0.0154 | 31.79 / 30.43 / 29.87 | 0.0743 | 23.49 |
| 3 | ~58 s | +0.21 / +1.41 / +2.97 [+2.29, +3.65] | -0.0206 | 32.29 / 30.58 / 30.45 | 0.0649 | 24.26 |
| 5 | ~1.6 min | +0.43 / +1.72 / +3.51 [+2.81, +4.24] | -0.0200 | 32.86 / 31.23 / 31.28 | 0.0670 | 25.50 |
| 8 | ~2.6 min | +0.56 / +1.93 / +3.86 [+3.16, +4.57] | -0.0194 | 33.23 / 31.59 / 31.86 | 0.0699 | 26.22 |

AMT: 33.37 / 30.01 / 26.93, DISTS L2 0.0862, Alice 20.51. Time = 19.5 s per sample per frame on our GPU (queue log: 1,785-1,802 s per 92 frames per seed), times k.
**Reading.** (1) PSNR keeps rising with k with no plateau by 8 (+1.66 -> +3.86 dB on L2), and the easy-level cost disappears from k = 3 on. (2) The perceptual gain does NOT grow: composite DISTS on L2 stays at about -0.02 for every k, and the median ToonCrafter's own DISTS gets slightly worse (0.065 -> 0.070), as does its LPIPS at k = 2. The extra PSNR is therefore mostly the per-pixel median averaging samples toward the mean (less wrong, slightly softer), not better drawing. (3) Even k = 1 beats AMT on L1 and L2 with CIs above zero. (4) From k = 3, the median ToonCrafter alone is above the composite on L2 PSNR (30.45 vs 29.91 at k = 3; 31.86 vs 30.80 at k = 8), consistent with section 86's "compositing = safety, not accuracy". The pipeline keeps k = 3 (pre-registered; not re-chosen here). For the poster: a cost-versus-gain plot, stated as descriptive and on the development test set.

## 2026-11-12 — RESULTS FROZEN
Sections 88 and 90b were the last pre-registered runs. No further experiments before the poster; every claim on the poster and in the report comes from sections up to 90b. Anything new after this point is labelled exploratory.

### Section 88b (pre-registered before any run; an approved exception to the freeze, the last run before the poster): samples curve on fresh test set 2
Section 88 was on the development test set (set 1). To state it on the poster, it is repeated on test set 2 (`diag_e89`, 92 triplets, already used once for the 85f confirmation but never for choosing anything about k). Five extra ToonCrafter + a2s_clean samples with seeds 11, 42, 99, 314, 2718 (same driver as 85f), then the frozen pipeline (t 0.0293, d 0.0206, s inf) with the median of the first k seeds, k = 1, 2, 3, 5, 8, scored exactly as in section 88.
**Predictions.** P-88b (PSNR): on the hardest class, the composite with k = 8 beats the composite with k = 3 (paired difference, 95% bootstrap CI above zero). P-88c (perceptual): on the hardest class, the k = 8 minus k = 3 DISTS difference CI includes zero or favours k = 3 (the extra PSNR is averaging, not better drawing). Expected: both hold (about 75% each), from section 88.
**Decision rule.** The poster may say "more samples raise PSNR on unseen frames" only if P-88b holds, and "but the perceptual gain does not grow" only if P-88c holds; otherwise the samples curve is shown as development-set only. The pipeline stays at k = 3 whatever happens. After this the results are frozen again.

### Section 88b result: samples curve on test set 2; P-88b HOLDS (narrowly), P-88c HOLDS (`diag_e89/score_88b_k{1,2,3,5,8}.txt`, `diff_88b_k8_vs_k3.txt`)
Scored exactly as section 88 (frozen t, d, s = inf; median of the first k seeds). Reproduction check passes: k = 3 equals section 85f (+0.16 / +1.51 / +2.29, DISTS L2 -0.0137). Time per sample per frame about 20 s (queue35: 1,800-1,840 s per seed of 92 frames).

| k | composite minus AMT, PSNR L0 / L1 / L2 (95% CI on L2) | DISTS L2 minus AMT | median ToonCrafter alone, PSNR L0 / L1 / L2 | its DISTS L2 |
|---|---|---|---|---|
| 1 | -0.72 / +1.08 / +0.84 [+0.08, +1.65] | -0.0117 | 30.68 / 29.08 / 28.56 | 0.0593 |
| 2 | -0.12 / +1.31 / +1.59 [+0.85, +2.32] | -0.0081 | 31.80 / 29.60 / 29.77 | 0.0666 |
| 3 | +0.16 / +1.51 / +2.29 [+1.59, +3.02] | -0.0137 | 32.28 / 30.02 / 30.68 | 0.0574 |
| 5 | +0.39 / +1.88 / +2.58 [+1.90, +3.27] | -0.0138 | 32.81 / 30.68 / 31.27 | 0.0586 |
| 8 | +0.68 / +2.18 / +2.85 [+2.20, +3.52] | -0.0133 | 33.26 / 31.24 / 31.82 | 0.0616 |

AMT: 33.11 / 28.36 / 27.98, DISTS L2 0.0718.
**Paired k = 8 minus k = 3 (composite):** PSNR L0 +0.52 [+0.29, +0.77], L1 +0.67 [+0.24, +1.15], **L2 +0.56 [+0.01, +1.06]**; DISTS L2 **+0.0003 [-0.0016, +0.0023]**. Median ToonCrafter alone, k = 8 minus k = 3: PSNR L2 +1.14 [+0.55, +1.67], DISTS L2 +0.0043 [+0.0012, +0.0072] (perceptually WORSE with more samples).
**Scoring.** P-88b HOLDS, but only just (lower CI bound +0.01 dB). P-88c HOLDS (DISTS CI includes zero; for the generator alone, more samples make DISTS worse). **Decision (pre-registered):** the poster may say "more samples raise PSNR on unseen frames, but the perceptual gain does not grow", and must give the size honestly: on fresh frames 3 -> 8 samples adds about +0.6 dB on the hardest class (development set: about +0.9), at 2.7x the generator time. The pipeline stays at k = 3. The dev-set curve overstated the gains at every k (e.g. k = 1: +1.66 dev vs +0.84 fresh), which is another reason fresh-set numbers are the ones to report.

## 2026-11-12 — RESULTS FROZEN AGAIN (after 88b)
No further experiments before the poster. Every poster and report claim comes from sections up to 88b. Anything new after this point is labelled exploratory.

### Poster figure (not an experiment; results stay frozen): three random unseen examples
For the practice poster, three hard (level-2) triplets of fresh test set 2 were drawn with numpy RandomState(20261113).choice over all level-2 names, without replacement and with no re-draws, and shown as AMT | frozen composite | truth, cropped (120 x 192 px) where U inside the repainted mask is largest. Whole-frame PSNR: Disney_v4_19_000732_s2 36.24 -> 39.36 (+3.12), Japan_v2_2_119006_s2 34.71 -> 32.34 (-2.37; ToonCrafter shifts a railing), Disney_v4_21_022277_s1 24.85 -> 28.45 (+3.60). The loss is shown on the poster. Script `presentation/poster/make_poster_figs.py` (outside the repository; ATD-12K frames).
Replaced on the poster (user's request) by CHOSEN examples, labelled "chosen, not random" on the poster: the three largest whole-frame PSNR gains among the 45 hard triplets of test set 2, at most one per film: Japan_v2_0_095947_s3 28.71 -> 36.24 (+7.53), Disney_v4_20_006878_s1 21.54 -> 28.72 (+7.18), Japan_v2_2_151160_s1 26.21 -> 33.12 (+6.91). Base model in all of these: AMT-S fine-tuned with 512 crops (seed 0, scale 1), the model the section-85 pipeline was frozen on; the self-cascade pass is not used. The random draw above stays the honest sample; the poster's average claim is box 4 (+2.29 dB on hard frames).

## 2026-11-23 — Section 91: a learned sketch translator for real hand drawings (pre-registered before any code is run; an approved exception after the poster freeze, labelled as new work; target freeze 29 Nov)
**Why.** Sections 90 and 90b: traced hand drawings make the pipeline WORSE than AMT on hard frames (-1.76 dB), and simple style conversions do not help, because ToonCrafter's sketch encoder only reads Anime2Sketch-style input and the simulated sketch carries content (interior lines) a tracing lacks. Retraining ToonCrafter's sketch encoder is out of reach (no training code for it in the release; video-diffusion training memory). Instead: a small network T that turns (hand sketch, AMT's output) into an Anime2Sketch-style sketch of the middle frame, which ToonCrafter is then given unchanged. The interior lines can come from AMT's output, the outline geometry from the human.
**Data (train_10k only; no test frame is used in training).** All ATD-12K training triplets except the 500 validation triplets of `split_atd` (these are T's validation set). Frames scaled to 540 px high (the test geometry). Target: Anime2Sketch of the true middle frame, then ToonCrafter's resize/centre crop to 512x320. Inputs: (1) a synthetic hand sketch made from the target (binarise, drop small components, morphological skeleton, randomly drop whole strokes, smooth random displacement of up to a few px, redraw black at 2-4 px), (2) Anime2Sketch of AMT's output, (3) AMT's output (RGB), all at the crop. **AMT for the training inputs is the PUBLISHED AMT-S** (never trained on ATD-12K): our fine-tuned AMT has seen these triplets, so its outputs there would be unrealistically good and T would learn to over-trust AMT. At test time T gets our fine-tuned AMT (crop 512, seed 0), the frozen pipeline's model; the mismatch is in the conservative direction. The synthetic-sketch parameters are set by eye on TRAINING triplets only; the only statistic compared with the real drawings is the mean ink fraction, and that comparison is reported.
**Model.** A small U-Net (about 2-8 M parameters), L1 to the target with extra weight on line pixels, random 256x256 crops, one seed, checkpoint chosen by validation L1 (synthetic sketches with fixed seeds). Ablation T0: the same network and training with the hand-sketch channel removed (inputs (2) and (3) only).
**Test (fixed now).** The 10 traced drawings of section 90 (9 hard frames of test set 2 + Alice), frozen pipeline (t 0.0293, d 0.0206, s inf, median of ToonCrafter seeds 123 / 7 / 2024), each condition given to ToonCrafter through the same hand-sketch path (sketch at the 512x320 crop, white outside it). Conditions: raw hand (section 90, existing), **tr** = T(hand, AMT), **tr0** = T0(AMT), **amt_a2s** = Anime2Sketch of AMT's output (no human input, no training), **a2s_crop** = the simulated sketch through the same path (ceiling). Secondary (synthetic, larger n): the 45 hard triplets of test set 2 with synthetic hand sketches (seed per triplet): **syn_raw** and **syn_tr**.
**Predictions.** P-91a: tr beats raw hand on the 9 hard frames (paired PSNR difference, 95% bootstrap CI above zero). Expected likely (about 70%). P-91b: tr beats AMT on the 9 hard frames (CI above zero). Expected about 35%. P-91c: tr beats tr0 (the human sketch adds information beyond AMT; CI above zero). About 50%. P-91d: tr beats amt_a2s (CI above zero). About 50%. P-91e (synthetic, 45 hard frames): syn_tr beats AMT and beats syn_raw (both CIs above zero). About 70%.
**Decision rule.** "A learned translator makes traced sketches usable (pilot: one drawer, 9 frames)" only if P-91b AND P-91c hold. If P-91b holds but P-91c fails, the gain comes from AMT's own output, not the human: reported as that, and the human-sketch claim is not made. If P-91a holds but P-91b fails: "the translator narrows the gap but real sketches still lose to AMT". P-91e alone (synthetic) is not a claim about real drawings. Every arm is reported, including failures. No other variant is tried on the 10 real drawings; if T fails, it fails.

### Section 91, interim (real drawings; `diag_e94/score_{tr,tr0,amt_a2s,a2s_crop,raw_hand}.txt`): P-91a HOLDS, P-91b, P-91c, P-91d FAIL
Pipeline minus AMT on the 9 hard drawn frames (paired, 95% CI): raw hand -1.76, **tr -0.69 [-1.64, -0.08]**, tr0 -0.52 [-1.16, +0.01], amt_a2s -0.42 [-1.07, +0.12], a2s_crop (simulated sketch through the same path) **+1.22 [+0.22, +2.11]**. tr minus raw hand **+1.07 [+0.68, +1.48]** (P-91a holds); tr minus tr0 -0.17 [-0.60, +0.14] (P-91c fails); tr minus amt_a2s -0.27 [-0.71, +0.10] (P-91d fails). Alice: raw 20.91, tr 21.09, tr0 20.42, amt_a2s 20.28, a2s_crop 24.29. Validation (synthetic tracings, weighted L1): T 0.0238, T0 0.0265, amt_a2s 0.0270 (the first run printed a wrong reference value from a broadcasting bug, fixed). **Decision (pre-registered): the human-sketch claim is NOT made; the translator narrows the gap but traced sketches still lose to AMT.** P-91e (synthetic) still running.
**Diagnosis (after seeing the result, descriptive).** Stroke statistics against the true Anime2Sketch lines: the real drawings sit a median 2.3 px off the true lines with 29% of the ink more than 4 px away; the synthetic training tracings sit 0.5 px off with 1% beyond 4 px (stroke widths similar, about 2 px). T learned to trust the sketch's position, which the real drawings violate; this matches T beating T0 on synthetic validation but not on the real drawings. The 10 real drawings have now been used to diagnose and are no longer a clean test set.

## 2026-11-23 — Section 91b (pre-registered before any code is changed; the user cannot make new drawings, so the test uses SIMULATED tracings from a second, independent simulator)
**Change (one).** Training tracings get realistic position error: per-stroke offsets plus a finer smooth displacement, with strength set on TRAINING triplets so that the two statistics above match the real drawings (median distance to the true line about 2.3 px, about 29% of ink beyond 4 px). Network, data, steps and selection as T: model **T2**. T0 (no hand channel) is unchanged and reused.
**Test sketches: simulator B, never used in training.** From the TRUE middle frame's Canny edges (not Anime2Sketch), long contours only, each simplified to a polyline whose vertices are jittered by a random walk plus a per-contour offset, drawn with anti-aliased 2-3 px lines; its jitter is set on TRAINING triplets to the same two statistics. Different line source and different wobble model from the training simulator, so a translator that only fits its own simulator is exposed.
**Test set.** The 45 hard triplets of test set 2 (never used to choose anything in section 91), frozen pipeline (t 0.0293, d 0.0206, s inf, median of seeds 123 / 7 / 2024). Conditions: **b_raw** (simulator-B sketch as drawn), **b_tr2** = T2(simulator-B sketch, AMT), **tr0** = T0(AMT), **amt_a2s** = Anime2Sketch of AMT's output.
**Predictions.** P-91f: b_tr2 beats AMT on the 45 hard frames (CI above zero). Expected about 55%. P-91g: b_tr2 beats tr0, i.e. the simulated sketch adds information beyond AMT (CI above zero). About 55%. P-91h: b_tr2 beats b_raw (CI above zero). About 80%.
**Decision rule.** Only if P-91f AND P-91g hold: "with simulated wobbly tracings (an independent simulator calibrated to one person's drawings), the translator makes the sketch useful". It is NEVER stated that real drawings work: the only real drawings failed (section 91 interim). T2 is also applied to the 10 real drawings, reported as descriptive only (they were used for the diagnosis). Every arm is reported.

**Section 91b: SUPERSEDED, not run** (2026-11-23). Before any 91b code ran, a dataset with real professional animators' sketches became available (section 92), which tests the actual question directly instead of through a simulator. 91b's pre-registration stays above for the record.

## 2026-11-23 — Section 92: the frozen pipeline with REAL animators' sketches (Anita dataset; pre-registered before any triplet is drawn or any model is run)
**Data.** Anita Dataset (https://github.com/zhenglinpan/AnitaDataset; 16,000+ professional hand-drawn keyframes from 14 animations, exported from production files; per-work licences CC BY or CC BY-NC-SA 4.0; downloaded to `external_dl/anita`, outside the repository). It has, per scene, numbered colour frames and the animator's sketch of the same drawing (4,183 sketch-colour pairs). None of our models has seen it.
**Triplets (rule fixed now).** Within a scene, three consecutive colour frames (consecutive entries of the sorted colour list) whose middle frame has its sketch; transparent backgrounds composited on white; frames scaled to 540 px high (test geometry); only wide frames (aspect >= 1.6, as for Sakuga); the middle frame must differ from both neighbours (mean absolute difference > 1/255; no held drawings). Draw 90 triplets with numpy RandomState(20261123), at most 3 per scene. Difficulty: tertiles of the AMT crop-512 PSNR at ToonCrafter's 512x320 crop (30 per tertile), as for Sakuga.
**Pipeline.** Frozen, unchanged (t 0.0293, d 0.0206, s inf, median of ToonCrafter seeds 123 / 7 / 2024, AMT-S crop 512 seed 0). Every sketch is given at the 512x320 crop through the hand-sketch path. Conditions: **sk_raw** = the animator's sketch as is; **sk_a2s** = Anime2Sketch applied to the animator's sketch (a fixed conversion into the style ToonCrafter's sketch encoder was trained on; no tuning); **gt_a2s** = Anime2Sketch of the true colour frame (the simulated sketch used in all earlier sections; reference).
**Predictions.** P-92a: sk_a2s beats AMT on the hardest tertile (paired PSNR, 95% CI above zero). Expected about 65%. P-92b: sk_raw beats AMT on the hardest tertile (CI above zero). About 45%. P-92c: the better of sk_a2s / sk_raw is within 1 dB of gt_a2s on the hardest tertile (mean difference). About 50%. P-92d: sk_a2s loses less than 0.5 dB (mean) to AMT on the easiest tertile. About 70%. DISTS reported for every arm.
**Decision rule.** "The pipeline works with real animators' sketches (one dataset of professional line-art keyframes)" only if P-92a or P-92b holds AND that arm's hardest-tertile DISTS is not worse than AMT's (mean); the claim names the arm (raw sketch, or sketch passed through Anime2Sketch). If both fail: the hand-drawn-sketch limitation stands, now with professional drawings too. Every arm is reported. Caveats fixed now: these are production line-art keyframes (cleaner than a quick sketch), one dataset, 90 triplets, thresholds carried over from ATD-12K unchanged.

**Section 92 amendment (before any ToonCrafter generation or scoring):** 12 of the 90 drawn sketches (all from the work "dogmatism") are stored as light lines on a black background. Format normalisation, fixed now: a sketch whose median grey value is below 128 is inverted (dark lines on white) before it is used in sk_raw and sk_a2s. No other change. Triplets drawn: 90 from 10 works (rejected while drawing: 61 not wide, 49 held drawings); AMT crop PSNR tertile cuts 19.65 / 24.25 dB, mean AMT PSNR per tertile 31.12 / 22.54 / 15.45.

### 91 result, synthetic part (P-91e), 2026-11-23

45 hard test-set-2 triplets, synthetic tracings (made from A2S of the true frame, 0.5 px median line offset), frozen pipeline, median of seeds 123 / 7 / 2024 (`diag_e94/score_syn_tr.txt`, `score_syn_raw.txt`, `diff_syn_tr_vs_raw.txt`). AMT 27.98 dB / DISTS 0.0718.
- syn_tr (translated) pipeline minus AMT: PSNR **+0.03 [-0.49, +0.52]**, DISTS -0.0012 [-0.0051, +0.0019]. ToonCrafter alone 27.53.
- syn_raw (tracing fed directly) pipeline minus AMT: PSNR **-0.73 [-1.43, -0.09]**, DISTS +0.0055 [-0.0001, +0.0105].
- syn_tr minus syn_raw: PSNR **+0.76 [+0.12, +1.48]**, DISTS **-0.0066 [-0.0106, -0.0025]**.

**P-91e fails** (it needed both): the translator beats feeding the tracing directly, but even with near-perfect synthetic tracings it only ties AMT. So the translator recovers part of the loss, not all of it, even with no wobble at all: this is not only a drawing-quality problem. **Section 91 overall: the human-sketch claim is not made.** What can be said: "a learned translator consistently narrows the gap between traced sketches and the simulated sketch (+1.07 dB real, +0.76 dB synthetic), but traced sketches still do not beat AMT." Section 92 (real animators' sketches, Anita) is unaffected and is running.

### 92 result, 2026-11-24

Frozen pipeline (AMT-S crop512, U mask t = 0.0293, drift gate d = 0.0206, median of seeds 123 / 7 / 2024), 90 Anita triplets from 10 works, tertiles of AMT crop PSNR. Run paused by the user at 19:40 on 2026-11-23 and resumed 11:19 on 2026-11-24 (`driver38.sh`, skips complete runs; the interrupted sk_a2s seed-2024 and sk_raw seed-123 runs were redone; all 810 outputs present). Files: `diag_e95/score_{sk_a2s,sk_raw,gt_a2s}.txt`, `diag_e95/diffs_92.txt`.

PSNR / DISTS per tertile (0 easiest, 2 hardest):

| | L0 | L1 | L2 |
|---|---|---|---|
| AMT | 31.10 / 0.0806 | 22.54 / 0.1181 | 15.45 / 0.1766 |
| pipeline, sk_a2s | 30.29 / 0.0743 | 23.78 / 0.1079 | 16.60 / 0.1585 |
| pipeline, sk_raw | 30.39 / 0.0767 | 23.50 / 0.1089 | 16.74 / 0.1572 |
| pipeline, gt_a2s (reference) | 30.66 / 0.0726 | 24.62 / 0.1016 | 17.13 / 0.1581 |

Pipeline minus AMT, paired, 95% CI:
- sk_a2s: L0 -0.81 [-3.49, +0.87] | L1 **+1.24 [+0.71, +1.84]** | L2 **+1.14 [+0.56, +1.79]**; L2 DISTS **-0.0181 [-0.0335, -0.0051]**.
- sk_raw: L0 -0.71 [-3.56, +1.07] | L1 **+0.96 [+0.38, +1.57]** | L2 **+1.28 [+0.41, +2.19]**; L2 DISTS **-0.0193 [-0.0389, -0.0019]**.
- gt_a2s: L0 -0.44 [-3.17, +1.28] | L1 +2.08 [+1.60, +2.59] | L2 +1.68 [+1.02, +2.34]; L2 DISTS -0.0185 [-0.0300, -0.0083].
Between conditions (PSNR): sk_raw minus sk_a2s L2 +0.14 [-0.50, +0.84]; sk_raw minus gt_a2s L2 -0.39 [-1.21, +0.34]; sk_a2s minus gt_a2s L2 -0.53 [-1.13, +0.04].

**P-92a holds** (sk_a2s L2 +1.14, CI above zero). **P-92b holds** (sk_raw L2 +1.28, CI above zero). **P-92c holds** (better arm sk_raw is 0.39 dB below gt_a2s at L2, within 1 dB). **P-92d fails** (sk_a2s loses 0.81 dB mean at L0, more than 0.5; CI wide, [-3.49, +0.87], gt_a2s also loses 0.44 there).
**Decision (pre-registered): the claim is made.** "The frozen pipeline works with real animators' sketches: on 90 triplets of professional line-art keyframes (Anita dataset, 10 works, unseen by every model), it beats AMT on the hardest third by +1.28 dB with the raw sketch and +1.14 dB with the sketch passed through Anime2Sketch, with better DISTS, and comes within 0.4 dB of the simulated sketch." The raw sketch needs no Anime2Sketch step (the two arms do not differ). Caveats as fixed in advance: production line art (cleaner than a quick sketch), one dataset, 90 triplets, thresholds carried over from ATD-12K unchanged; and on the easiest third the pipeline costs a little on average (P-92d fails), so the gain is for hard motion.
**Exploratory, not a claim (seen after scoring):** ToonCrafter alone beats the composite on the hardest third in every arm (sk_a2s 18.27 vs 16.60, sk_raw 18.63 vs 16.74, gt_a2s 21.27 vs 17.13), so on Anita the mask/gate keeps too much of AMT, as on Sakuga (section 86d). Not tuned on Anita: these 90 triplets are a test set.

## 2026-11-27 — Section 93: two inference-only changes on top of the frozen pipeline (teammate Rahul's trials; pre-registered before any compositing run; post-freeze work, labelled as such)
**Origin.** Rahul's findings (26 Nov, branch `rahul/pipeline-trials`, fast-forwarded into main as 78bf4cc; scripts `amt_scale_blend_crop.py`, `amt_trial_cache.py`, `toon_anchor.py`, `toon_trial_score.py`, read before use). He measured, at AMT level only: the section 70 half-size motion blend ("B") on AMT-S crop 512, (t0, w) chosen on the 500 validation triplets, scored at ToonCrafter's 512x320 crop: L2 +0.56 [+0.49, +0.64] dB on the 2,000 test triplets, +0.64 [+0.40, +0.98] on test set 2's 45 L2 triplets. His 10-triplet validation trial of AMT-anchored ToonCrafter ("A") shows direction only (no interval excludes zero). His own predictions were not in this log, so his AMT-level result counts as exploratory. Review notes (Adriana, 26 Nov): (1) at full 540p the same blend added only +0.10 dB overall on this checkpoint (section 75: 29.457 -> 29.557), against about +0.26 overall at the crop, so the gain is resolution-dependent and must not be compared with the training gains measured at 540p; (2) with A, the drift gate cannot fire by construction (ToonCrafter is pinned to AMT on the pixels the gate measures), so A must be compared with the pipeline WITHOUT the gate, not only with the gated one (on Sakuga, removing the gate alone gave L2 +3.09 vs +1.18, section 86d); (3) test set 2 has been used in sections 85, 86 and 88b: this is its fourth use, reported as "test set 2, reused".

**93a: B on the full pipeline (no new generation).** Caches regenerated on our machine (RTX 5090, float32) with `amt_scale_blend_crop.py --skip_full` (its validation selection rule as written in its docstring, unchanged); Rahul's AMD-made caches used only as a cross-check. Frozen compositing (`toon_composite.py --arm a2s_clean --drift_gate --samples _s7,_s2024 --two_sided --t 0.0293 --d 0.0206 --s inf`) on the existing float32 test-set-2 ToonCrafter outputs (`diag_e89/out`), once with `cache_test2_s1.npz` (reproduction) and once with `cache_test2_blend.npz` (B: AMT pixels, U map and static map from the blended output). Paired difference B minus reproduction with `composite_diff.py`.
- Reproduction check (not a prediction): the s1 run must reproduce the frozen pipeline (L2 +2.29 dB vs AMT, within 0.05 dB). If it does not, stop and find out why before reading the B run.
- **P-93a:** B minus frozen pipeline at L2: at least +0.2 dB mean, 95% CI above zero. Expected about 60%.
- **P-93b:** at L0 the mean difference is at least -0.1 dB.
- **P-93c:** L2 DISTS not worse (mean difference <= 0).
- **Decision rule.** "The half-size pass improves the full pipeline" only if P-93a, P-93b and P-93c hold; named as post-freeze, test set 2 reused, gain measured at 512x320. Otherwise reported as negative. No (t0, w) or threshold is re-chosen.

**93b: A, AMT-anchored ToonCrafter (pre-registered now; run only after 93a and after the checks below).** `toon_anchor.py` extended with `--split test` (read test_2k_540p as `toon_sketch.py`) and seed-suffixed file names; float32 (no `--half`), seeds 123 / 7 / 2024, per-pixel median, arms anc_s1 and anc_blend on test set 2's 92 triplets. **Equivalence check first:** the script's `free` arm on 2 validation triplets must match `toon_sketch.py`'s a2s_clean outputs for seed 123 (`diag_e87/out_val`) to within 0.5 dB PSNR (ideally identical); if not, a free arm is generated for all 92 triplets and 3 seeds and used as the control instead of the existing outputs.
- **P-93d (main):** anc_s1 composite without the gate beats the frozen composite without the gate (same ToonCrafter seeds, existing outputs) at L2, CI above zero. This isolates anchoring from removing the gate.
- **P-93e:** anc_s1 composite without the gate beats the frozen gated pipeline at L2, CI above zero (Rahul's proposed test).
- **P-93f:** anc_blend (A+B) at L2 is at least as good as the better of A alone and B alone (mean).
- **Decision rule.** "Anchoring improves the pipeline" only if P-93d holds and L2 DISTS is not worse than the no-gate frozen composite. P-93e alone is reported as "removing the gate plus anchoring", not as an anchoring gain. Sakuga and Anita only if P-93d holds.

### Section 93a result, 2026-11-27 (`diag_e96/`: `halfscale.log`, `score_93a_{s1,blend}.txt`, `diff_93a_blend_vs_s1.txt`)
Caches rebuilt on our RTX 5090 (float32) with `amt_scale_blend_crop.py --skip_full`. Validation chose (t0, w) = (4, 16) (scale 1 32.538, blend 32.728 dB on the 500 validation triplets at the crop, Chamfer 3.267 vs 3.325), the same setting as Rahul's. AMT level on test set 2: L2 27.99 -> 28.63 (+0.64 [+0.40, +0.98]), L0 +0.13, L1 +0.19, reproducing his numbers. The rebuilt scale-1 cache equals the frozen one (`diag_e89/amt_test2.npz`): mean |difference| 0.001 of 255, identical U maps.
- **Reproduction check passed:** frozen compositing with the rebuilt scale-1 cache gives L0 +0.16 / L1 +1.51 / L2 +2.29 [+1.59, +3.02] dB vs AMT, identical to section 85.
- With B: pipeline 33.43 / 29.94 / 30.45 dB (frozen 33.27 / 29.87 / 30.27); the U mask shrinks at L2 (21.8% -> 19.7%).
- **B minus frozen pipeline (paired):** PSNR L0 +0.16 [+0.03, +0.34], L1 +0.07 [-0.01, +0.14], **L2 +0.18 [+0.08, +0.29]**; DISTS L0 +0.0004 [-0.0000, +0.0008], L1 +0.0003, **L2 -0.0008 [-0.0025, +0.0007]**.
**P-93a fails** (L2 +0.18: CI above zero, but below the pre-registered +0.2 dB minimum). P-93b holds (L0 +0.16, no cost). P-93c holds (L2 DISTS -0.0008). **Decision (pre-registered): the claim "the half-size pass improves the full pipeline" is not made.** What can be said: a small, consistent gain (+0.18 dB at L2, CI above zero, no cost on easy frames, DISTS unchanged). Why so much smaller than the +0.64 at AMT level: the half-size pass helps exactly where motion is large, and those are largely the pixels the U mask already hands to ToonCrafter, so the two fixes overlap. No setting re-chosen. Test set 2, fourth use.

### Section 93b result, 2026-11-27 (`diag_e96/out_anchor`, driver `experiments/drivers/driver39.sh`; score files in `results/final/93_teammate_trials/`)
**Equivalence check passed:** `toon_anchor.py`'s `free` arm on 2 validation triplets matches the existing `toon_sketch.py` a2s_clean outputs at 52 to 58 dB PSNR (same output up to GPU nondeterminism), so the existing float32 test-set-2 outputs (`diag_e89/out`) are the control. Generation: arms anc_s1 and anc_blend, seeds 123 / 7 / 2024, 92 triplets, float32 on the RTX 5090, about 18 s per triplet and arm, 54 min per seed, peak 24 GB.
**Scoring bug found and fixed before the result was read.** In `toon_composite.py`, the test-time drift gate used `--d` whenever it was given, even without `--drift_gate`, so the first "no-gate" runs were gated (the frozen no-gate minus gated difference came out exactly 0). Fixed (one line: the gate now applies only with `--drift_gate`); the frozen gated run still gives L2 +2.29 [+1.59, +3.02] after the fix, and no earlier reported run is affected (every earlier run with `--d` also had `--drift_gate`; checked in `experiments/drivers/`). All numbers below are from the corrected runs (`--t 0.0293 --s inf`, no `--d`).

Composite PSNR / DISTS per level (test set 2, 92 triplets; AMT 33.11 / 28.36 / 27.98 dB for scale 1):

| composite | L0 | L1 | L2 | L2 minus AMT |
|---|---|---|---|---|
| frozen, gated (section 85) | 33.27 / 0.0279 | 29.87 / 0.0426 | 30.27 / 0.0581 | +2.29 [+1.59, +3.02] |
| frozen, no gate (control) | 33.27 / 0.0279 | 29.87 / 0.0426 | 30.48 / 0.0557 | +2.50 [+1.77, +3.22] |
| A: anc_s1, no gate | 33.58 / 0.0266 | 30.16 / 0.0385 | 30.74 / 0.0549 | +2.76 [+2.22, +3.32] |
| A+B: anc_blend, no gate | 33.67 / 0.0264 | 30.24 / 0.0392 | 30.92 / 0.0547 | +2.94 (vs scale-1 AMT; +2.30 [+1.80, +2.82] vs the blended AMT) |

Paired differences (95% CI):
- **P-93d, A minus frozen no-gate:** PSNR L0 +0.31 [+0.05, +0.61], L1 +0.29 [-0.03, +0.70], **L2 +0.26 [-0.09, +0.64]**; DISTS L2 -0.0008 [-0.0029, +0.0014].
- **P-93e, A minus frozen gated:** L2 +0.47 [+0.03, +0.97]; DISTS L2 -0.0032 [-0.0094, +0.0010].
- Removing the gate alone (frozen no-gate minus gated): L0 and L1 0 (the gate fires only on L2 triplets of test set 2), L2 +0.21 [+0.00, +0.58].
- **P-93f:** A+B at L2 30.92 dB vs A 30.74 and B (93a, gated) 30.45. A+B minus A: L2 +0.18 [+0.02, +0.36].
- Under A the gate never fires (anc_s1 gated and ungated identical), as expected from the review note.

**P-93d fails** (L2 +0.26, CI includes zero). **P-93e holds** (+0.47, CI above zero). **P-93f holds** (30.92 >= 30.74). **Decision (pre-registered): the claim "anchoring improves the pipeline" is not made.** The +0.47 dB of P-93e is "removing the gate plus anchoring", of which removing the gate alone is +0.21 dB. Sakuga and Anita are not run (they were conditional on P-93d).
**Exploratory, not claims (levels and metrics not pre-registered for A):** anchoring does help the easy and middle classes: L0 PSNR +0.31 [+0.05, +0.61], DISTS L0 -0.0014 [-0.0025, -0.0003] and L1 -0.0041 [-0.0063, -0.0021]. ToonCrafter's own frame becomes cleaner (L0 32.28 -> 32.83 dB, DISTS L1 0.0488 -> 0.0425): pinning the confident region to AMT stops the generator from redrawing the background. The combination of all three changes (half-size pass + anchoring + no gate) minus the frozen gated pipeline is L0 +0.40 [+0.11, +0.74], L1 +0.37 [+0.05, +0.77], L2 +0.65 [+0.19, +1.20] (`diff_93x_blend_vs_frozen_gated.txt`). That is three changes at once, chosen after seeing test set 2 for the fourth time, so it is a lead for a fresh test set, not a result.

## 2026-11-27 — Section 94: the section 93 combination on fresh test set 3 (pre-registered before any test-set-3 output exists; post-freeze)
**Why.** Section 93 left one lead: the half-size AMT pass (B) + AMT-anchored ToonCrafter (A) + no drift gate, together, beat the frozen gated pipeline on test set 2 by L2 +0.65 [+0.19, +1.20] dB. That is three changes chosen after a fourth look at test set 2, so it is tested once on triplets nobody has seen. Rationale for dropping the gate: under A the gate cannot fire (section 93b), and anchoring itself stops the generator from redrawing the confident region, which is what the gate protected against.
**Test set 3.** 92 ATD-12K test triplets (23 / 24 / 45 per level, as sets 1 and 2), numpy RandomState(20261127) per level from the 1,541 test triplets whose names appear nowhere in the project folder (any .json, file or folder name; 459 excluded: test sets 1 and 2, section 52's 100, the combine study, human-check pages, showcases). Checked disjoint from test sets 1 and 2, section 52, sections 89 and 90. Names: `diag_e97/names_test3.json` (copied to `results/final/94_test3/`). Caveat: AMT-level metrics over all 2,000 test triplets have been reported before (never used to choose anything), so "fresh" means no ToonCrafter, composite or human look.
**Runs (driver40, local RTX 5090, float32), nothing re-chosen:** `amt_scale_blend_crop.py --skip_full --names names_test3.json --set_name test3` (validation re-run with its fixed rule; it must choose (t0, w) = (4, 16) again, else stop); `toon_sketch.py --arms a2s_clean` and `toon_anchor.py --arms anc_blend` with seeds 123 / 7 / 2024; scoring with the frozen thresholds (t 0.0293, d 0.0206, s inf, per-pixel median of 3 seeds).
- **Frozen (control):** `toon_composite.py --arm a2s_clean --cache_test cache_test3_s1.npz --drift_gate --d 0.0206`.
- **Combined:** `toon_composite.py --arm anc_blend --cache_test cache_test3_blend.npz` (no `--drift_gate`, no `--d`).
- **P-94a (main):** combined minus frozen at L2: CI above zero. Expected about 55%.
- **P-94b:** at L0 the mean difference is at least -0.1 dB.
- **P-94c:** L2 DISTS mean difference <= 0.
- **P-94d (replication of the main claim, not of section 93):** the frozen pipeline beats AMT at L2 on test set 3, CI above zero.
- **Decision rule.** "The combination improves the pipeline" only if P-94a, b and c hold; reported as a post-freeze improvement measured on test set 3 with the poster's pipeline still the frozen one. If P-94a fails, section 93 is closed as negative; no further variant is tried on test set 3. P-94d is reported either way. Descriptive only (no claim): B with the gate vs frozen, frozen without the gate vs with it.

### Section 94 result, 2026-11-27 (`diag_e97/`, driver40; score files in `results/final/94_test3/`)
Validation chose (t0, w) = (4, 16) again (the stop check passed). Generation: 92 triplets x 3 seeds x 2 arms, no errors, 15:52 to 18:48. AMT level on test set 3: half-size blend minus scale 1, L2 +0.30 [+0.21, +0.39] dB (test set 2: +0.64).

| composite (test set 3) | L0 PSNR / DISTS | L1 | L2 | L2 minus AMT (scale 1) |
|---|---|---|---|---|
| frozen, gated (control) | 34.53 / 0.0300 | 29.72 / 0.0466 | 29.64 / 0.0627 | +2.02 [+1.50, +2.58] |
| combined (B + A, no gate) | 34.79 / 0.0298 | 30.27 / 0.0421 | 29.92 / 0.0595 | +2.30 |
| B, gated (descriptive) | 34.65 / 0.0307 | 29.81 / 0.0465 | 29.84 / 0.0611 | +2.22 |
| frozen, no gate (descriptive) | 34.53 / 0.0300 | 29.72 / 0.0466 | 29.76 / 0.0620 | +2.14 |

- **P-94a, combined minus frozen:** PSNR L0 +0.25 [-0.02, +0.53], L1 +0.55 [-0.04, +1.34], **L2 +0.27 [-0.04, +0.61]**. **Fails** (CI includes zero).
- **P-94b:** L0 +0.25, holds. **P-94c:** L2 DISTS -0.0032 [-0.0064, -0.0002], holds.
- **P-94d, frozen pipeline minus AMT:** L0 +1.02 [+0.33, +1.69], L1 +1.18 [-0.05, +2.18], **L2 +2.02 [+1.50, +2.58]**, L2 DISTS -0.0061 [-0.0100, -0.0025]. **Holds.**
- Descriptive: B gated minus frozen L2 +0.20 [+0.09, +0.31] (as in 93a, +0.18); removing the gate alone L2 +0.12 [+0.00, +0.33]; combined minus B gated L2 +0.08 [-0.21, +0.36], L1 DISTS -0.0044 [-0.0091, -0.0006].

**Decision (pre-registered): the claim "the combination improves the pipeline" is not made; section 93 is closed as negative and no further variant is tried on test set 3.** The direction is the same as on test set 2 (+0.27 here vs +0.65 there, the earlier number inflated by selection on that set), with better DISTS, but the PSNR interval includes zero. Of the parts, the half-size pass is the only one with a consistent PSNR effect (+0.18 and +0.20 dB at L2 on two sets, both CIs above zero, but below the +0.2 bar fixed in 93a; not re-decided); anchoring adds about +0.1 dB at L2 and helps DISTS on the middle class.
**The main claim replicates on a third untouched set (P-94d):** the frozen pipeline beats AMT on the hardest class by +2.02 dB [+1.50, +2.58] (test set 2: +2.29 [+1.59, +3.02]), with better DISTS, and on this set also on the easiest class (+1.02 [+0.33, +1.69]).
