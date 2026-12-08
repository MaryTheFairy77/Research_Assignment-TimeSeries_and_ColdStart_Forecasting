"""Step 2: cold-start experiment.

Item-level 5-fold split (as in Sendhil Nathan B. et al., 2026): each held-out item is a "new launch"
the models have never seen. For each held-out item we reveal only its first k months of sales and
forecast the next 1..6 months.

Approaches (colour used in every chart):
  baseline  (black)  category average if k=0, last value if k<12, seasonal naive at k=12
  local     (blue)   per-item simple exp. smoothing (ETS A,N,N) + Croston-SBA + historic average, averaged; category average if k<3
  global    (green)  one LightGBM trained on all training items, pooled after scaling
  prophet   (orange) Prophet per item; category average if k<3
  zig       (magenta) ZIG MC from Sendhil Nathan B. et al. (2026): P(sale) x Gamma(size), Monte Carlo
  chronos   (grey)   optional bonus: pretrained Chronos-Bolt, zero-shot; category average if k=0
"""
import logging
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
logging.getLogger("prophet").setLevel(logging.ERROR)

K_VALUES = list(range(13))  # 0 (launch day) to 12 months of revealed history
H_MAX = 6
MIN_FIT = 3          # fewer than 3 months -> local models fall back to the category average
N_FOLDS = 5
SEED = 42
PROPHET_FAILED = set()  # (item, k) pairs where the Prophet fit crashed -> category average
FIRST_LAUNCH = pd.Timestamp("2011-03-01")  # earlier "launches" are items already on the shelf when data starts


# ----------------------------------------------------------------------------- setup
def make_panel(monthly: pd.DataFrame):
    """Wide matrix of sales by age (rows = items, cols = age 1..N) plus item attributes."""
    launched = monthly[monthly.launch_month >= FIRST_LAUNCH]
    wide = launched.pivot(index="item_id", columns="age", values="sales")
    attrs = launched.groupby("item_id").agg(dept_id=("dept_id", "first"), cat_id=("cat_id", "first"),
                                            launch_month=("launch_month", "first"),
                                            launch_price=("launch_price", "first"),
                                            price_rel_dept=("price_rel_dept", "first"))
    n_obs = wide.notna().sum(axis=1)
    eligible = n_obs[n_obs >= max(K_VALUES) + H_MAX].index  # enough months to test k=12 and h=6
    return wide, attrs, eligible


def folds(eligible, n=N_FOLDS, seed=SEED):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(np.array(eligible))
    return {f: set(ids[f::n]) for f in range(n)}


def category_curve(wide, attrs, train_ids):
    """Average sales by department and months-since-launch, from training items only."""
    w = wide.loc[sorted(train_ids)]
    curve = w.groupby(attrs.loc[w.index, "dept_id"]).mean()
    return curve.ffill(axis=1)


def truth_rows(wide, attrs, test_ids):
    rows = []
    for it in test_ids:
        for k in K_VALUES:
            for h in range(1, H_MAX + 1):
                rows.append((it, k, h, wide.at[it, k + h]))
    return pd.DataFrame(rows, columns=["item_id", "k", "h", "y"])


def fallback(curve, attrs, it, k):
    d = attrs.at[it, "dept_id"]
    return np.array([curve.at[d, k + h] for h in range(1, H_MAX + 1)])


def month_dates(attrs, it, k):
    return pd.date_range(attrs.at[it, "launch_month"], periods=k, freq="MS")


# ----------------------------------------------------------------------------- approaches
def run_baseline(wide, attrs, curve, test_ids):
    out = {}
    for it in test_ids:
        for k in K_VALUES:
            if k == 0:
                out[(it, k)] = fallback(curve, attrs, it, k)
            elif k < 12:
                out[(it, k)] = np.repeat(wide.at[it, k], H_MAX)
            else:  # seasonal naive: same month last year
                out[(it, k)] = np.array([wide.at[it, k + h - 12] for h in range(1, H_MAX + 1)])
    return out


def run_local(wide, attrs, curve, test_ids):
    from statsforecast import StatsForecast
    from statsforecast.models import CrostonSBA, HistoricAverage, SimpleExponentialSmoothingOptimized as SES

    out = {}
    for k in K_VALUES:
        if k < MIN_FIT:
            for it in test_ids:
                out[(it, k)] = fallback(curve, attrs, it, k)
            continue
        df = pd.concat([pd.DataFrame({"unique_id": it, "ds": month_dates(attrs, it, k),
                                      "y": wide.loc[it, 1:k].values}) for it in test_ids])
        sf = StatsForecast(models=[SES(alias="SES"), CrostonSBA(), HistoricAverage()], freq="MS", n_jobs=1)
        fc = sf.forecast(df=df, h=H_MAX)
        fc["yhat"] = fc[["SES", "CrostonSBA", "HistoricAverage"]].clip(lower=0).mean(axis=1)
        for it, g in fc.groupby("unique_id"):
            out[(it, k)] = g.yhat.values
    return out


def run_prophet(wide, attrs, curve, test_ids):
    from prophet import Prophet

    logging.getLogger("cmdstanpy").disabled = True
    logging.getLogger("prophet").setLevel(logging.ERROR)
    out = {}
    for it in test_ids:
        for k in K_VALUES:
            if k < MIN_FIT:
                out[(it, k)] = fallback(curve, attrs, it, k)
                continue
            y = wide.loc[it, 1:k].values
            if np.all(y == y[0]):  # flat history: Prophet's answer is the same flat line, and Stan can hang
                out[(it, k)] = np.repeat(y[0], H_MAX)
                continue
            df = pd.DataFrame({"ds": month_dates(attrs, it, k), "y": y})
            try:
                m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                            uncertainty_samples=0)
                m.fit(df, algorithm="LBFGS", iter=2000, timeout=10)  # hard 10 s limit per fit
                fut = m.make_future_dataframe(periods=H_MAX, freq="MS").tail(H_MAX)
                out[(it, k)] = np.clip(m.predict(fut).yhat.values, 0, None)
            except Exception:
                PROPHET_FAILED.add((it, k))
                out[(it, k)] = fallback(curve, attrs, it, k)
    return out


def _global_rows(wide, attrs, curve, ids, ks, with_target):
    """Feature rows for the pooled model. Everything is divided by a per-item scale so that
    big and small sellers can share one model; the scale blends the category average with the
    item's own observed average (pure category average when k=0)."""
    dept_prior = curve.loc[:, 1:12].mean(axis=1)
    rows = []
    for it in ids:
        d = attrs.at[it, "dept_id"]
        series = wide.loc[it]
        n_obs = series.notna().sum()
        for k in ks:
            obs = series.loc[1:k].values if k else np.array([])
            scale = (obs.sum() + dept_prior[d]) / (k + 1)
            for h in range(1, H_MAX + 1):
                age = k + h
                if with_target and age > n_obs:
                    break
                target_month = (attrs.at[it, "launch_month"] + pd.DateOffset(months=age - 1)).month
                rows.append({
                    "item_id": it, "k": k, "h": h, "age": age, "scale": scale,
                    "dept_id": d, "cat_id": attrs.at[it, "cat_id"],
                    "price_rel_dept": attrs.at[it, "price_rel_dept"], "launch_price": attrs.at[it, "launch_price"],
                    "launch_moy": attrs.at[it, "launch_month"].month, "target_moy": target_month,
                    "lag1": obs[-1] / scale if k >= 1 else np.nan,
                    "lag2": obs[-2] / scale if k >= 2 else np.nan,
                    "lag3": obs[-3] / scale if k >= 3 else np.nan,
                    "lag12": series.loc[age - 12] / scale if age - 12 >= 1 and age - 12 <= k else np.nan,
                    "obs_mean": obs.mean() / scale if k else np.nan,
                    "obs_zero_frac": (obs == 0).mean() if k else np.nan,
                    "cat_curve": curve.at[d, age] / scale,
                    "y": series.loc[age] / scale if with_target else np.nan,
                })
    df = pd.DataFrame(rows)
    for c in ["dept_id", "cat_id"]:
        df[c] = df[c].astype(pd.CategoricalDtype(sorted(attrs[c].unique())))
    return df


GLOBAL_FEATURES = ["k", "h", "age", "dept_id", "cat_id", "price_rel_dept", "launch_price", "launch_moy",
                   "target_moy", "lag1", "lag2", "lag3", "lag12", "obs_mean", "obs_zero_frac", "cat_curve"]


def run_global(wide, attrs, curve, test_ids, train_ids):
    train = _global_rows(wide, attrs, curve, train_ids, range(0, 13), with_target=True)
    model = lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=0.05, num_leaves=31,
                              min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                              random_state=SEED, verbose=-1, n_jobs=2)
    model.fit(train[GLOBAL_FEATURES], train.y)
    test = _global_rows(wide, attrs, curve, test_ids, K_VALUES, with_target=False)
    test["yhat"] = np.clip(model.predict(test[GLOBAL_FEATURES]), 0, None) * test.scale
    return {(it, k): g.sort_values("h").yhat.values for (it, k), g in test.groupby(["item_id", "k"])}


_CHRONOS = {}


ZIG_DRAWS = 500


def _zig_matrix(df, depts):
    """Numeric design matrix for the ZIG model: missing history is filled with the category curve
    (the prior) and flagged, so the same model works from k = 0 to k = 12."""
    X = pd.DataFrame({"k": df.k, "h": df.h, "age": df.age, "price_rel_dept": df.price_rel_dept,
                      "log_price": np.log(df.launch_price), "cat_curve": df.cat_curve,
                      "moy_sin": np.sin(2 * np.pi * df.target_moy / 12), "moy_cos": np.cos(2 * np.pi * df.target_moy / 12),
                      "obs_zero_frac": df.obs_zero_frac.fillna(0)})
    for c in ["lag1", "lag2", "lag3", "obs_mean"]:
        X[c] = df[c].fillna(df.cat_curve)
        X[c + "_missing"] = df[c].isna().astype(float)
    for d in depts:
        X["dept_" + d] = (df.dept_id == d).astype(float)
    return X


def run_zig(wide, attrs, curve, test_ids, train_ids):
    """Two-stage zero-inflated Gamma model with Monte Carlo (ZIG MC), after Sendhil Nathan B. et al. (2026).
    Stage 1: logistic regression for P(any sales). Stage 2: Gamma GLM (log link) for how much, given a sale.
    Monte Carlo: draw sale/no-sale x Gamma size 500 times; the point forecast is the median draw."""
    from sklearn.linear_model import GammaRegressor, LogisticRegression
    from sklearn.preprocessing import StandardScaler

    depts = sorted(attrs.dept_id.unique())
    train = _global_rows(wide, attrs, curve, train_ids, range(0, 13), with_target=True)
    test = _global_rows(wide, attrs, curve, test_ids, K_VALUES, with_target=False)
    scaler = StandardScaler().fit(_zig_matrix(train, depts))  # statistics from training items only
    Xtr, Xte = scaler.transform(_zig_matrix(train, depts)), scaler.transform(_zig_matrix(test, depts))
    pos = train.y.values > 0
    occ = LogisticRegression(max_iter=2000).fit(Xtr, pos)
    size = GammaRegressor(alpha=1e-3, max_iter=2000).fit(Xtr[pos], train.y.values[pos])
    mu_tr = size.predict(Xtr[pos])
    phi = np.mean(((train.y.values[pos] - mu_tr) / mu_tr) ** 2)  # Pearson dispersion -> Gamma shape = 1/phi
    shape = 1 / phi
    p, mu = occ.predict_proba(Xte)[:, 1], size.predict(Xte)
    rng = np.random.default_rng(SEED)
    draws = (rng.random((len(p), ZIG_DRAWS)) < p[:, None]) * rng.gamma(shape, (mu / shape)[:, None], (len(p), ZIG_DRAWS))
    test["yhat"] = np.median(draws, axis=1) * test.scale
    return {(it, k): g.sort_values("h").yhat.values for (it, k), g in test.groupby(["item_id", "k"])}


def run_chronos(wide, attrs, curve, test_ids):
    import torch
    from chronos import BaseChronosPipeline

    from pathlib import Path
    local = Path(__file__).resolve().parent / "data" / "chronos-bolt-small"  # config.json + model.safetensors
    source = str(local) if (local / "model.safetensors").exists() else "amazon/chronos-bolt-small"
    if source not in _CHRONOS:  # load once, reuse across folds (load time counted in the first fold)
        _CHRONOS[source] = BaseChronosPipeline.from_pretrained(source, device_map="cpu", torch_dtype=torch.float32)
    pipe = _CHRONOS[source]
    out = {}
    for k in K_VALUES:
        if k == 0:
            for it in test_ids:
                out[(it, k)] = fallback(curve, attrs, it, k)
            continue
        ids = list(test_ids)
        ctx = [torch.tensor(wide.loc[it, 1:k].values, dtype=torch.float32) for it in ids]
        _, mean = pipe.predict_quantiles(ctx, prediction_length=H_MAX, quantile_levels=[0.5])
        for it, m in zip(ids, mean.numpy()):
            out[(it, k)] = np.clip(m, 0, None)
    return out


# ----------------------------------------------------------------------------- driver
APPROACHES = {"baseline": run_baseline, "local": run_local, "global": run_global, "zig": run_zig,
              "prophet": run_prophet}
NEEDS_TRAIN = {"global", "zig"}


def run(monthly, approaches=None, max_items=None, log=print):
    approaches = approaches or list(APPROACHES)
    wide, attrs, eligible = make_panel(monthly)
    if max_items and len(eligible) > max_items:
        eligible = pd.Index(np.random.default_rng(SEED).choice(np.array(eligible), max_items, replace=False))
    all_launched = set(wide.index)
    fold_ids = folds(eligible)
    results, runtime = [], {a: 0.0 for a in approaches}
    for f, test_ids in fold_ids.items():
        test_ids = sorted(test_ids)
        train_ids = all_launched - set(test_ids)  # every other launched item; held-out items never seen
        curve = category_curve(wide, attrs, train_ids)
        truth = truth_rows(wide, attrs, test_ids)
        for a in approaches:
            t0 = time.perf_counter()
            fn = run_chronos if a == "chronos" else APPROACHES[a]
            preds = fn(wide, attrs, curve, test_ids, train_ids) if a in NEEDS_TRAIN else fn(wide, attrs, curve, test_ids)
            runtime[a] += time.perf_counter() - t0
            t = truth.copy()
            t["approach"], t["fold"] = a, f
            t["yhat"] = [preds[(i, k)][h - 1] for i, k, h in zip(t.item_id, t.k, t.h)]
            results.append(t)
        log(f"fold {f + 1}/{N_FOLDS} done ({len(test_ids)} new items) | runtime so far: "
            + ", ".join(f"{a}={s:.0f}s" for a, s in runtime.items()))
    res = pd.concat(results, ignore_index=True)
    res["fallback"] = np.where(res.approach.isin(["local", "prophet"]), res.k < MIN_FIT,
                               np.where(res.approach == "chronos", res.k == 0, False))
    failed = res.approach.eq("prophet") & pd.Series(list(zip(res.item_id, res.k))).isin(PROPHET_FAILED).values
    res.loc[failed, "fallback"] = True
    log(f"Prophet fits that failed and used the category average: {len(PROPHET_FAILED)}")
    return res, runtime, len(eligible)
