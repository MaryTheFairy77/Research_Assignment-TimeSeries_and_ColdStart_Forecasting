# Chart notes: read-aloud talking points

Setting: 1,556 real product launches in one Walmart store (CA_1, California), 2011–2014.
Each product was hidden from training and treated as brand new.

**Accuracy = 100% − WAPE: the share of actual units sold that the forecast got right.** Higher is better. If a forecast's error is bigger than total sales, accuracy is shown as 0%.

Approaches:
- ⬛ **Simple baseline** (hatched):
  - on launch day, the department's average sales for products at the same age;
  - after that, repeat last month;
  - at 12 months, same month last year.
- 🔵 **Local classical**: smoothing, Croston and average, fitted to each product alone.
- 🟢 **Global LightGBM**: one model learned from all products.
- 🟣 **ZIG MC**: the paper's two-stage model. It estimates the chance of any sale, then how many units, and simulates both 500 times.
- 🟠 **Prophet**: fitted to each product alone.
- ⚪ **Chronos**: Amazon's pretrained model, used as-is.

---

## Chart 1: Overall accuracy (`1_overall_accuracy.png`)

**What it shows:** average accuracy across all new products, every month of history from launch day to 12 months, and 1, 3 and 6 months ahead.

- 🔵 **Local classical (45%)**
  - Strength: it is simple and cheap.
  - Weakness: it does slightly worse than the simple baseline overall, because in its first two months it has nothing to fit.
- 🟢 **Global LightGBM (54%)**
  - Strength: it is the most accurate, because it learns from every similar product at once.
  - Weakness: it is harder to explain than a simple average.
- 🟣 **ZIG MC (47%)**
  - Strength: it beats the baseline using only a few simple, explainable regressions.
  - Weakness: it is built for spare parts that rarely sell. Here only about 11% of months are zero, so its "will it sell at all?" stage adds little, and it under-forecasts by about a quarter.
- 🟠 **Prophet (5%)**
  - Strength: it is easy to set up and popular for long, regular series.
  - Weakness: with short histories it extends a straight trend line and misses badly.
- ⚪ **Chronos (50%)**
  - Strength: it comes second, with no training on our data at all.
  - Weakness: it only sees each product's own sales, not its department or price.

**Comparison:** borrowing information beats fitting each product alone. Borrowing from similar products in the same shop (green) works best.

---

## Chart 2: Accuracy vs months of history (`2_accuracy_vs_history.png`). The key cold-start chart.

**What it shows:** how accuracy grows as a new product builds up sales history, month by month from launch day to 12 months. Hollow markers and dotted lines mean the model had too little data and used the category average instead.

- 🔵 **Local classical**
  - Strength: from about 4 months it climbs close to the leaders (56% at 12 months).
  - Weakness: for the first 2 months it cannot run at all (11–13%).
- 🟢 **Global LightGBM**
  - Strength: it is the most accurate at every stage. On launch day it is more than twice as accurate as the category average (26% vs 11%).
  - Weakness: even so, on launch day it gets only about a quarter of sales right. No method solves a true cold start.
- 🟣 **ZIG MC**
  - Strength: it is second-best on launch day and after 1 month (20%, 31%), because, like the global model, it uses product attributes.
  - Weakness: it flattens out around 50% and is overtaken once products have a few months of history.
- 🟠 **Prophet**
  - Strength: it improves steadily once it has 7 or more months.
  - Weakness: with 3–6 months its error is bigger than total sales (shown as 0%).
- ⚪ **Chronos**
  - Strength: from 3 months on it is usually second (56% at 12 months).
  - Weakness: on launch day it has nothing to read, and with 1 month it can only repeat that month.

**Comparison:** the gap is widest at launch and narrows as history builds up. The less you know about a product, the more you should borrow from similar ones.

Extra point if asked: the baseline drops at 12 months because "same month last year" means copying the product's first months on sale. Those include the partial launch month and the ramp-up, so they are a poor guide.

---

## Chart 3: Accuracy by forecast horizon (`3_accuracy_by_horizon.png`)

**What it shows:** accuracy when forecasting 1, 3 or 6 months ahead, averaged over all amounts of history.

- 🔵 **Local classical**
  - Strength: it holds up fairly evenly (51% → 41%).
  - Weakness: it is near the baseline at every horizon.
- 🟢 **Global LightGBM**
  - Strength: it is the most accurate at every horizon (63%, 52%, 49%).
  - Weakness: it still loses about 14 points from 1 to 6 months ahead.
- 🟣 **ZIG MC**
  - Strength: it drops the least as the horizon grows (52% → 44%), and is second-best 6 months ahead.
  - Weakness: it is weaker than the baseline 1 month ahead.
- 🟠 **Prophet**
  - Strength: 1 month ahead it is at least usable (38%).
  - Weakness: by 6 months its error exceeds total sales (0%).
- ⚪ **Chronos**
  - Strength: 1 month ahead it is almost as good as the global model (61% vs 63%).
  - Weakness: it fades further out (42% at 6 months).

**Comparison:** every method gets less accurate further ahead. The global model stays on top throughout, and trend-following Prophet falls apart fastest.

---

## Chart 4: Runtime per approach (`4_runtime.png`)

**What it shows:** total computing time for all forecasts (1,556 products, 13 history levels, 5 folds) on a 2-core laptop. Lower is cheaper.

- 🔵 **Local classical (9 s)**
  - Strength: it is extremely fast.
  - Weakness: speed does not help when there is no history.
- 🟢 **Global LightGBM (67 s)**
  - Strength: one model covers every product.
  - Weakness: it needs feature building and retraining.
- 🟣 **ZIG MC (63 s)**
  - Strength: it costs about the same as LightGBM, and it gives a full range of outcomes, not just one number.
  - Weakness: Monte Carlo simulation adds compute for a point forecast.
- 🟠 **Prophet (432 s)**
  - Strength: it is simple code per product.
  - Weakness: it is by far the slowest, and some fits even hung and needed a time limit.
- ⚪ **Chronos (33 s)**
  - Strength: there is no training, so it just reads the history and answers.
  - Weakness: a 190 MB model has to be downloaded and stored.

**Comparison:** the most accurate approach (green) is not the most expensive. Prophet costs the most and delivers the least.
