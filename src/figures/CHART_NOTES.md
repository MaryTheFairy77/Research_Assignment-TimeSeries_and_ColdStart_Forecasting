# Chart notes: read-aloud talking points

Setting: 1,556 real product launches in one Walmart store (CA_1, California), 2011–2014.
Each product was hidden from training and treated as brand new.
Grey = Chronos-Bolt-Small, a model pretrained by Amazon on a large collection of other time series and used as-is (zero-shot).
**Error = WAPE: of all the units actually sold, what percentage did the forecast get wrong.** Lower is better.

---

## Chart 1: Overall error per approach (`1_overall_error.png`)

**What it shows:** the average forecast error across all new products, all amounts of history and all three horizons.

- 🔵 **Local classical (63%)**
  - Strength: it is a little better than the simple baseline (65%) with almost no effort.
  - Weakness: in its first month it has nothing to fit, so it can only copy the category average.
- 🟢 **Global LightGBM (52%)**
  - Strength: it has the lowest error, about a fifth less than the baseline, because it learns from every similar product at once.
  - Weakness: it is the hardest to explain to a manager ("why did the model say 30 units?").
- 🟠 **Prophet (99%)**
  - Strength: it is easy to set up, and on long, regular histories it is a popular, readable tool.
  - Weakness: on short histories it is the worst approach, worse even than the simple baseline.
- ⚪ **Chronos, pretrained (59%)**
  - Strength: it comes second without any training on our data. It learned general patterns from millions of other time series.
  - Weakness: it only sees each product's own sales, not its department or price, so it cannot help on launch day.

**Comparison:** borrowing information beats fitting each product on its own. Borrowing from similar products in the same shop (green) beats borrowing from the world's time series in general (grey).

---

## Chart 2: Error vs months of history (`2_error_vs_history.png`). The key cold-start chart.

**What it shows:** how the error changes as a new product builds up 0, 1, 3, 6 and 12 months of sales. Faded bars mean the model had too little data and fell back to the category average.

- 🔵 **Local classical**
  - Strength: once it has a year of history it is almost as good as the global model (44% vs 42%).
  - Weakness: with 0 or 1 month it cannot run at all and is stuck at the category average (87–89%).
- 🟢 **Global LightGBM**
  - Strength: on launch day it already beats everyone (74% vs 89%), because it uses what similar products did when they launched.
  - Weakness: it still misses about three-quarters of sales on launch day. With no history, every method struggles.
- 🟠 **Prophet**
  - Strength: its error falls steadily as history grows (138% → 101% → 77%).
  - Weakness: with only 3 months it draws a straight trend line far into the future and overshoots badly (138%).
- ⚪ **Chronos (pretrained)**
  - Strength: from 3 months onward it is consistently second-best, and after a year it nearly ties the global model (44% vs 42%).
  - Weakness: with no sales it has nothing to read (faded bar). With 1 month it can only repeat that month, the same as the simple baseline (73%).

**Comparison:** the less history a product has, the more it pays to borrow from similar products. With a year of history, the gap almost closes, and the pretrained model catches up without any training.

Extra point if asked: the simple baseline at 1 month (73%) is poor because the launch month is usually a partial month, so "repeat last month" under-forecasts.

---

## Chart 3: Error by forecast horizon (`3_error_by_horizon.png`)

**What it shows:** error when forecasting 1, 3 or 6 months ahead (averaged over all amounts of history).

- 🔵 **Local classical**
  - Strength: its error grows only slowly with the horizon (56% → 66%), because flat forecasts are "safe".
  - Weakness: it never pulls clearly ahead of the simple baseline at any horizon.
- 🟢 **Global LightGBM**
  - Strength: it is the best at every horizon (44%, 55%, 56%).
  - Weakness: its error still rises by about 12 points from 1 to 6 months ahead, so far-ahead forecasts stay rough.
- 🟠 **Prophet**
  - Strength: 1 month ahead it is within reach of the others (68%).
  - Weakness: its trend line keeps going, so the error nearly doubles by 6 months (131%).
- ⚪ **Chronos (pretrained)**
  - Strength: 1 month ahead it is close to the global model (47% vs 44%).
  - Weakness: further ahead it slips back to roughly the local models' level (63–65%).

**Comparison:** every method gets worse further ahead. Trend-following Prophet degrades fastest, and the global model stays best throughout.

---

## Chart 4: Runtime per approach (`4_runtime.png`)

**What it shows:** total computing time to produce all forecasts for 1,556 products, 5 history levels and 5 folds, on a 2-core laptop.

- 🔵 **Local classical (4 s)**
  - Strength: it is extremely fast and cheap to run every night.
  - Weakness: speed does not help when there is no history to fit.
- 🟢 **Global LightGBM (65 s)**
  - Strength: one model covers every product, so it scales well to thousands of items.
  - Weakness: it needs training, feature building and retraining, so it is more engineering work.
- 🟠 **Prophet (165 s)**
  - Strength: it is simple code per product.
  - Weakness: it is the slowest (one optimisation per product), and some fits even hung and needed a time limit.
- ⚪ **Chronos (pretrained) (9 s)**
  - Strength: there is no training, so it just reads the history and answers. It is fast even on a laptop CPU.
  - Weakness: a 190 MB model has to be downloaded and stored, and you cannot easily see why it made a forecast.

**Comparison:** the most accurate approach (green) is not the most expensive. Prophet costs the most and delivers the least here, while the pretrained model gives good accuracy for very little compute.
