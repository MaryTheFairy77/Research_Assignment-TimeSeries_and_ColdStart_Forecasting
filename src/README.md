# Cold-start forecasting: practical example (M5 / Walmart)

**The story:** a Walmart store puts a new product on the shelf. How well can we forecast its monthly sales
when it has 0, 1, 3, 6 or 12 months of history, by borrowing from the many similar products already on sale?
(This is the same idea as a smoothie shop forecasting a new flavour from its similar existing smoothies.)

## Run everything (one command)

```bash
pip install -r src/requirements.txt
python src/run_all.py --bonus      # all five approaches (drop --bonus to skip Chronos)
```

This takes about 10-12 minutes on a laptop. Add `--max-items 100` for a 1-minute test run, or `--charts-only` to redraw the charts from saved results.

### Data
Download the M5 files from Kaggle (https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and put
these three in `src/data/` (the folder is git-ignored):

- `sales_train_evaluation.csv`
- `calendar.csv`
- `sell_prices.csv`

## What it does

| Step | File | What |
|---|---|---|
| 1 | `data_prep.py` | One store (CA_1), daily → monthly sales, launch month = first week with a shelf price |
| 2 | `experiment.py` | 5-fold split **by item**; reveal first k = 0..12 months of each held-out item; forecast 1–6 months |
| 3 | `charts.py` | Accuracy (100% − WAPE) summaries and 4 presentation charts |

Approaches (same colour in every chart):

- ⬛ **Simple baseline**: category average (k=0), last month (k<12), same month last year (k=12)
- 🔵 **Local classical**: per-item exponential smoothing + Croston-SBA + historical mean, averaged
- 🟢 **Global LightGBM**: one model trained on all products together
- 🟣 **ZIG MC**: the reference paper's two-stage model (chance of a sale × Gamma size, Monte Carlo)
- 🟠 **Prophet**: fitted per item
- ⚪ **Chronos-Bolt-Small** (bonus, pretrained, zero-shot). Install with `pip install chronos-forecasting`. Put `config.json` and `model.safetensors` from https://huggingface.co/amazon/chronos-bolt-small in `src/data/chronos-bolt-small/` (otherwise it downloads them from Hugging Face).

Blue and Orange cannot be fitted with fewer than 3 months of history, so there they use the category average.
This fallback is part of the finding.

## Outputs

- `figures/1_overall_accuracy.png`: one bar per approach
- `figures/2_accuracy_vs_history.png`: the key cold-start chart (line chart, accuracy vs months of history 0-12)
- `figures/3_accuracy_by_horizon.png`: accuracy 1, 3 and 6 months ahead
- `figures/4_runtime.png`: compute cost
- `figures/CHART_NOTES.md`: plain-English talking points for each chart
- `results/summary.csv`: all summary numbers (WAPE, bias, fallback share, runtime)
- `ASSUMPTIONS.md`: every assumption with its reason
- `CHANGES.md`: log of changes
