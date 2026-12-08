# Changes (newest first)

## 2026-12-08
- **Added the bonus pretrained model (Chronos-Bolt-Small, grey) to every chart and the chart notes.** Its weights are loaded from a local copy, so no internet is needed. Overall error is 59%, second to Global LightGBM (52%). The model is loaded once and reused across folds. Value labels on grouped charts are smaller so five bars fit.
- **Removed the note saying Chronos was untested;** it now runs in the main results via `--bonus`.
- **First full results (1,556 new items, about 4 minutes).** Charts redrawn with shorter titles, a "<1 s" runtime label and a `--charts-only` option; added CHART_NOTES.md.
- **Bonus Chronos-Bolt first added as optional `--bonus`** (weights were not reachable from the build environment at that point).
- **Prophet: hard 10-second limit per fit, a shortcut for flat histories, and a category-average fallback if a fit fails.** The Stan optimiser hung for over 5 minutes on some short series; the number of failed fits is printed and counted in `fallback_share`.
- **Local classical: replaced auto-ETS with simple exponential smoothing (ETS A,N,N).** Auto-ETS refuses to fit fewer than ~4 points ("tiny datasets").
- **Added README, requirements, ASSUMPTIONS and this log.**
- **First version of the pipeline:** `data_prep.py` (M5 store CA_1, monthly, launch month from first shelf price), `experiment.py` (5-fold item split, k = 0/1/3/6/12, horizons 1-6, baseline + local + global LightGBM + Prophet), `charts.py` (4 charts, summary.csv), `run_all.py` (one command).
- **Dataset chosen: M5 (Walmart).** The supervisor had suggested it; it has many related products with attributes and real launch dates.
