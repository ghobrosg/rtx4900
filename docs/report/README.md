# Final report

| File | What it is |
|---|---|
| `neurips_2026.tex` | **The final report**, in the official NeurIPS 2026 style (preprint mode, with the footer replaced by the course name). This is the version submitted on Quercus. |
| `neurips_2026.sty` | Official NeurIPS 2026 style file. |
| `report.tex` | Rahul's draft (7 Dec) in a NeurIPS-like layout. `neurips_2026.tex` was built from it, and the draft is kept for the record. |
| `checklist.tex` | NeurIPS paper checklist from the template. It isn't used; the course rubric doesn't ask for it. |

## Build

```bash
cd docs/report
pdflatex neurips_2026.tex && pdflatex neurips_2026.tex   # twice, for references
```

This needs TeX Live or MiKTeX with `tikz`, `pgfplots`, `algorithmicx`, `subcaption` and `enumitem`.

## Figures (`fig/`, not committed)

The figures show ATD-12K frames, which are copyrighted, so `fig/` is git-ignored. So is the built PDF. Rebuild `fig/` before compiling:

| File in `fig/` | Content | Made by |
|---|---|---|
| `key0.png`, `key1.png`, `target.png` | the "falling Alice" ATD-12K triplet: key frames and the true middle frame | copies of ATD-12K test frames (same poster script) |
| `alice_amt.png`, `alice_unc.png`, `alice_sketch.png`, `alice_ours.png`, `alice_gt.png` | AMT output, uncertainty map with the mask outline, simulated sketch, our composite, ground truth | the frozen pipeline as in `alice_figure.py` (sketch from `save_a2s_sketch.py`). The single tiles used here were cut by the poster script `presentation/poster/make_poster_figs.py`, which lives outside the repository with the other poster files |
| `linecrops.png` | line crops: ground truth, published, plain fine-tune, fine-tune with LPIPS | `scripts/figures/make_line_zoom3.py` |
| `dists_chart.png` | DISTS at three AMT sizes on ATD-12K and Sakuga | `scripts/figures/make_figures2.py` (the "independent metric" figure) |

Every other figure in the report (the method diagram, and the training, budget and sample curves) is drawn in the `.tex` itself with TikZ and pgfplots, from numbers in `RESULTS.md` and the research log.
