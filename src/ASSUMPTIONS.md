# Assumptions

One line each, with the reason. Grouped by data, experiment, models and evaluation.

## Data
- **Dataset: M5 (Walmart), Kaggle.** The supervisor suggested it. It has thousands of related products with category/department/price attributes, and real launches (items appear on the shelf at different dates).
- **Business story:** "A Walmart store adds a new product to the shelf and must forecast it from similar products already on sale", the same idea as a smoothie shop forecasting a new flavour from similar smoothies.
- **Subset: one store (CA_1, California) only.** This keeps it small enough to run in minutes on a laptop and avoids mixing store effects into the cold-start story; any of the 10 stores could be swapped in.
- **Item = one product in that store (item_id).** This gives 3,049 products, of which 1,556 are real launches that we can test.
- **Monthly totals of daily sales, complete calendar months only (Feb 2011 – Apr 2016).** The brief asked for monthly data, and partial first/last months would look like fake drops.
- **Launch month = the month of the first week the item has a shelf price in the store.** Prices only exist once an item is stocked, so this is an objective launch date, and the zero sales before it are not real demand and are dropped.
- **Only launches from March 2011 onward count as "new".** Items priced in the first weeks of the data were probably already on the shelf before the data started.
- **Test items need at least 18 months of history after launch (launched Mar 2011 – Nov 2014).** That is the minimum needed to test k = 12 months of history plus a 6-month horizon on exactly the same items for every k, so the k comparison is fair.
- **The launch month is usually a partial month (the item arrives mid-month).** We keep it as month 1 because a real business faces the same thing; this is why month-1 sales are low (~17 vs ~40 units later).
- **Attributes used for similarity: department (7), category (3), launch price, price relative to department median, launch month.** These are all known before the first sale, like a smoothie's ingredients and price.
- **Intermittency is mild (~11% zero months at monthly level).** Monthly totals smooth out the many daily zeros; weekly or daily data would be far more zero-heavy.

## Experiment design
- **Split by item, 5 folds (as in Sendhil Nathan B. et al., 2026).** Each new item is in exactly one test fold; models never see any sales from test items when training.
- **Training items = every other launched item (including launches after Nov 2014).** This matches the paper's part-level split; the test is "a product never seen before", not "a future date".
- **Caveat: training items cover the same calendar period as the test items.** A training item may have sales from a later calendar date than a test item's forecast date; this follows the paper's protocol and keeps the example simple, but a strict "only the past" split would be slightly harsher on the global model.
- **Cold starts simulated with every k from 0 to 12 months of revealed history.** The brief's values were 0, 1, 3, 6 and 12; every month in between is included so chart 2 can show the trend as a line. k = 0 is "launch day, no sales yet".
- **Horizons 1, 3, 6 months ahead, measured from the last revealed month.** These are the brief's values; models forecast months 1-6 and we score 1, 3 and 6.
- **Category average = average sales of training items in the same department at the same months-since-launch.** This is a "launch curve" for the department, and it is the natural guess when nothing is known about the item.

## Models
- **Baseline: category average (k = 0), last observed month (k = 1-11), seasonal naive (k = 12).** Seasonal naive needs 12 months of history, so it is only possible at k = 12; the last value is the simplest stand-in before that. At k = 12 it copies the product's first months (partial launch month, ramp-up), which is why the baseline dips there.
- **Blue (local classical) = average of simple exponential smoothing (ETS A,N,N), Croston-SBA and the historical mean, fitted per item.** Averaging several simple models is a robust classical approach; Croston covers zero-heavy items; trend/seasonal ETS cannot be fitted on 3-12 points.
- **"Bagged" here means an ensemble average of different models, not bootstrap resampling.** It is quicker and gives the same robustness idea for a presentation.
- **Blue and Orange need at least 3 months to fit; with k = 0 or 1 they use the category average.** You cannot fit a per-item model on 0-1 points; this fallback is reported as part of the finding (faded bars in chart 2).
- **Prophet fits get a hard 10-second limit, and flat histories are forecast as that flat line.** Stan's optimiser hung for minutes on some short series. Only 1 of ~4,700 fits failed and used the category average (counted in `fallback_share`).
- **Magenta: ZIG MC, after Sendhil Nathan B. et al. (2026).** Stage 1 is a logistic regression for P(any sales); stage 2 is a Gamma GLM with log link for units given a sale. Both are trained on all training items (cross-sectional, like the paper) with the same scaled target and features as LightGBM.
- **ZIG features are standardised with training-item statistics only; missing history is filled with the department launch curve and flagged.** The paper standardises on training data to prevent leakage; the fill lets one model work from k = 0 to 12.
- **ZIG Gamma shape is from the Pearson dispersion of training residuals; 500 Monte Carlo draws; the point forecast is the median draw.** The median fits the absolute-error metric, but it makes ZIG under-forecast by about 24% (bias in summary.csv).
- **ZIG is a weaker fit for this data than for spare parts.** Only about 11% of item-months are zero, so the occurrence stage matters less.
- **Orange (Prophet): trend only, no yearly/weekly seasonality, fitted per item.** A yearly pattern cannot be learned from at most 12 months of one item.
- **Green (global LightGBM): one model trained on all training items at once.** It learns how new products in each department typically ramp up, so it can forecast with k = 0.
- **Green scaling: each item's sales are divided by a blend of its own average and the department average, i.e. (sum of observed sales + dept average) / (k + 1).** This lets big and small sellers share one model; with k = 0 the scale is just the department average, so nothing about the new item is used.
- **Green features: k, horizon, months since launch, department, category, launch price, relative price, launch month, target calendar month, last 3 months, same month last year (if seen), average and share of zeros so far, department launch curve.** These cover the brief's lags, item attributes, months since launch and calendar features.
- **Green is one direct multi-horizon model (horizon is a feature), trained with absolute-error loss.** It is simpler than six separate models, and absolute error matches the WAPE metric.
- **Green uses fixed hyperparameters (400 trees, learning rate 0.05, 31 leaves), not tuned.** There was no time to tune; tuning would only help Green, so the result is if anything conservative.
- **All forecasts are clipped at zero.** Negative sales are impossible.
- **Bonus (grey): Chronos-Bolt-Small (Amazon, 48M parameters), zero-shot, loaded from a local copy of its weights (`src/data/chronos-bolt-small/`).** It is a pretrained model that needs no training on our data; Hugging Face was blocked in the build environment, so the weights were downloaded by hand. It is the "foundation model" comparison point.
- **Chronos gets only each product's own sales history (no department, price or calendar), and uses its median forecast.** That is how zero-shot foundation models are normally used; the median fits the absolute-error metric.
- **Chronos with k = 0 uses the category average; with k = 1 it effectively repeats the single month.** It cannot forecast from an empty history, so the fallback is reported in chart 2 like Blue and Orange.
- **Caveat: pretrained models may have seen public benchmark datasets such as M5 during pretraining.** We cannot rule this out, so Chronos's numbers could be slightly flattering.
- **TimesFM and TimeGPT not used.** TimesFM's 925 MB weights were too large to transfer into the build environment, and TimeGPT needs an API key and sends data to Nixtla's servers (the brief said no API keys).

## Evaluation
- **Charts show accuracy = 100% − WAPE (floored at 0%), so a taller bar is better.** This is the usual retail "forecast accuracy"; WAPE above 100% (error bigger than total sales) is shown as 0% and flagged on the chart. Raw WAPE is also saved in summary.csv.
- **Headline metric underneath: WAPE = sum of |actual − forecast| / sum of actual sales.** It reads as "% of sales we got wrong", it never divides by zero for an individual item (unlike MAPE), and it weights big sellers more, as a business would.
- **Why not MASE:** MASE needs an in-sample naive error to scale by, which does not exist at k = 0 or k = 1.
- **WAPE is pooled over all test items, folds, k = 0-12 and horizons 1/3/6 for the overall number.** This gives one big number per approach for chart 1.
- **Bias = sum(forecast − actual) / sum(actual), saved in summary.csv only.** It is a secondary number: positive means over-forecasting.
- **Runtime = wall-clock time per approach across all 5 folds, on a 2-CPU machine, including training.** It is relative compute cost, not a benchmark; Prophet fitting dominates its time and feature building dominates LightGBM's.
- **Fixed random seed 42 for folds and LightGBM.** This makes runs reproducible.
