# Final report

| File | What it is |
|---|---|
| `neurips_2026.tex` | **The final report**, in the official NeurIPS 2026 style (preprint mode, with the footer replaced by the course name). The PDF is submitted on Quercus. |
| `neurips_2026.sty` | Official NeurIPS 2026 style file. |

`neurips_2026.tex` was built from Rahul's draft `report.tex` (7 Dec). All of the draft's content is in the final version, so the draft was removed; it is in git history (commit efdf5b5).

## Figures (not committed)

The figures show ATD-12K frames, which are copyrighted, so they and the PDF are not in the repository. This table records where each figure came from:

| File in `fig/` | Content | Made by |
|---|---|---|
| `key0.png`, `key1.png`, `target.png` | the "falling Alice" ATD-12K triplet: key frames and the true middle frame | copies of ATD-12K test frames, cut by the same poster script as the row below |
| `alice_amt.png`, `alice_unc.png`, `alice_sketch.png`, `alice_ours.png`, `alice_gt.png` | AMT output, uncertainty map with the mask outline, simulated sketch, our composite, ground truth | the frozen pipeline as in `alice_figure.py` (sketch from `save_a2s_sketch.py`). The single tiles used here were cut by the poster script `presentation/poster/make_poster_figs.py`, which lives outside the repository with the other poster files |
| `linecrops.png` | line crops: ground truth, published, plain fine-tune, fine-tune with LPIPS | `scripts/figures/make_line_zoom3.py` |
| `dists_chart.png` | DISTS at three AMT sizes on ATD-12K and Sakuga | `scripts/figures/make_figures2.py` (the "independent metric" figure) |

Every other figure in the report (the method diagram, and the training, budget and sample curves) is drawn in the `.tex` itself with TikZ and pgfplots, from numbers in `RESULTS.md` and the research log.
