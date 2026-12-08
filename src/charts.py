"""Step 3: summary numbers + presentation charts (16:9 PNG, large fonts, one colour per approach)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RES = HERE / "results"

# one colour per approach, used everywhere (palette checked for colour-blind separation)
STYLE = {
    "baseline": {"label": "Simple baseline", "color": "#5F6368", "hatch": "//"},
    "local": {"label": "Local classical", "color": "#2563C9", "hatch": None},
    "global": {"label": "Global LightGBM", "color": "#0F7B4B", "hatch": None},
    "prophet": {"label": "Prophet", "color": "#F29A2E", "hatch": None},
    "chronos": {"label": "Chronos (pretrained)", "color": "#A3A9B0", "hatch": None},
}
ORDER = [a for a in STYLE]
EVAL_H = [1, 3, 6]
TEXT = "#202124"
MUTED = "#5F6368"

plt.rcParams.update({
    "font.size": 18, "axes.titlesize": 26, "axes.titleweight": "bold", "axes.labelsize": 18,
    "xtick.labelsize": 18, "ytick.labelsize": 15, "legend.fontsize": 16, "axes.edgecolor": "#BDC1C6",
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
})


def wape(g):
    return np.abs(g.y - g.yhat).sum() / g.y.sum()


def bias(g):
    return (g.yhat - g.y).sum() / g.y.sum()


def summarise(res: pd.DataFrame, runtime: dict) -> pd.DataFrame:
    r = res[res.h.isin(EVAL_H)]
    rows = []
    for view, keys in [("overall", []), ("by_k", ["k"]), ("by_h", ["h"])]:
        groups = r.groupby(["approach"] + keys)
        for key, g in groups:
            key = key if isinstance(key, tuple) else (key,)
            rows.append({"view": view, "approach": key[0], "level": key[1] if keys else "all",
                         "wape": round(wape(g), 4), "bias": round(bias(g), 4),
                         "fallback_share": round(g.fallback.mean(), 3), "n_forecasts": len(g)})
    for a, s in runtime.items():
        rows.append({"view": "runtime", "approach": a, "level": "all", "runtime_s": round(s, 1)})
    return pd.DataFrame(rows)


def _clean(ax):
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color="#EEEEEE", linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)


def _bar(ax, x, h, a, width, label=True, fmt="{:.0%}", hatch_mask=None):
    st = STYLE[a]
    bars = ax.bar(x, h, width=width * 0.92, color=st["color"], label=st["label"],
                  hatch=st["hatch"], edgecolor="white", linewidth=0)
    if hatch_mask is not None:
        for b, m in zip(bars, hatch_mask):
            if m:
                b.set_hatch("xx")
                b.set_alpha(0.45)
    if label:
        for b, v in zip(bars, h):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v), ha="center", va="bottom",
                    fontsize=12.5 if width < 0.18 else 15 if width < 0.3 else 20, color=TEXT, fontweight="bold")
    return bars


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    plt.close(fig)


def _name(a):
    return STYLE[a]["label"]


def chart_overall(s, approaches):
    d = s[s.view == "overall"].set_index("approach").wape.reindex(approaches)
    best = d.drop("baseline", errors="ignore").idxmin()
    fig, ax = plt.subplots(figsize=(16, 9))
    for i, a in enumerate(approaches):
        _bar(ax, [i], [d[a]], a, 0.7)
    ax.set_xticks(range(len(approaches)), [_name(a) for a in approaches])
    ax.set_ylabel("Forecast error (WAPE, lower is better)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_title(f"Across all new items, {_name(best)} makes the smallest errors", loc="left", pad=20)
    ax.set_ylim(0, d.max() * 1.18)
    _clean(ax)
    _save(fig, "1_overall_error.png")
    return d


def chart_by_k(s, approaches):
    d = s[s.view == "by_k"].pivot(index="level", columns="approach", values="wape")[approaches]
    fb = s[s.view == "by_k"].pivot(index="level", columns="approach", values="fallback_share")[approaches]
    ks = list(d.index)
    w = 0.88 / len(approaches)
    fig, ax = plt.subplots(figsize=(16, 9))
    for j, a in enumerate(approaches):
        x = np.arange(len(ks)) + (j - (len(approaches) - 1) / 2) * w
        _bar(ax, x, d[a].values, a, w, hatch_mask=(fb[a].values > 0.5) if a != "baseline" else None)
    ax.set_xticks(range(len(ks)), [f"{k} month{'s' if k != 1 else ''}" if k else "0 (launch day)" for k in ks])
    ax.set_xlabel("Months of sales history the new item has when we forecast")
    ax.set_ylabel("Forecast error (WAPE)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    best0 = d.loc[0].drop("baseline", errors="ignore").idxmin()
    best12 = d.loc[ks[-1]].drop("baseline", errors="ignore").idxmin()
    title = f"No history: {_name(best0)} wins"
    last = d.loc[ks[-1]].drop(["baseline", best0], errors="ignore")
    runner = last.idxmin()
    if best0 != best12:
        title += f". After a year: {_name(best12)} wins"
    elif last[runner] - d.at[ks[-1], best0] < 0.03:
        title += f". After a year: {_name(runner)} nearly ties"
    else:
        title += " and it stays ahead as history grows"
    ax.set_title(title, loc="left", pad=20, fontsize=23)
    ax.set_ylim(0, min(d.max().max() * 1.15, 1.6))
    handles, labels = ax.get_legend_handles_labels()
    if (fb.drop(columns="baseline", errors="ignore") > 0.5).any().any():
        handles.append(matplotlib.patches.Patch(facecolor="white", edgecolor=MUTED, hatch="xx"))
        labels.append("Faded = too little history, used category average")
    ax.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _clean(ax)
    _save(fig, "2_error_vs_history.png")
    return d


def chart_by_h(s, approaches):
    d = s[s.view == "by_h"].pivot(index="level", columns="approach", values="wape")[approaches]
    hs = list(d.index)
    w = 0.88 / len(approaches)
    fig, ax = plt.subplots(figsize=(16, 9))
    for j, a in enumerate(approaches):
        x = np.arange(len(hs)) + (j - (len(approaches) - 1) / 2) * w
        _bar(ax, x, d[a].values, a, w)
    ax.set_xticks(range(len(hs)), [f"{h} month{'s' if h != 1 else ''} ahead" for h in hs])
    ax.set_ylabel("Forecast error (WAPE)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    best = {h: d.loc[h].drop("baseline", errors="ignore").idxmin() for h in hs}
    if len(set(best.values())) == 1:
        title = f"{_name(best[hs[0]])} is best whether we look 1, 3 or 6 months ahead"
    else:
        title = "The best approach depends on how far ahead we look"
    ax.set_title(title, loc="left", pad=20, fontsize=24)
    ax.set_ylim(0, d.max().max() * 1.2)
    ax.legend(frameon=False, ncol=len(approaches), loc="upper center", bbox_to_anchor=(0.5, -0.07))
    _clean(ax)
    _save(fig, "3_error_by_horizon.png")
    return d


def chart_runtime(s, approaches):
    d = s[s.view == "runtime"].set_index("approach").runtime_s.reindex(approaches)
    fig, ax = plt.subplots(figsize=(16, 9))
    for i, a in enumerate(approaches):
        bars = _bar(ax, [i], [d[a]], a, 0.7, label=False)
        ax.text(i, d[a], "<1 s" if d[a] < 1 else f"{d[a]:.0f} s", ha="center", va="bottom",
                fontsize=20, color=TEXT, fontweight="bold")
    ax.set_xticks(range(len(approaches)), [_name(a) for a in approaches])
    ax.set_ylabel("Total run time, all 5 folds (seconds)")
    slow = d.drop("baseline", errors="ignore").idxmax()
    fast = d.drop("baseline", errors="ignore").idxmin()
    ax.set_title(f"{_name(slow)} is the slowest to run; {_name(fast)} is the fastest", loc="left", pad=20)
    ax.set_ylim(0, d.max() * 1.18)
    _clean(ax)
    _save(fig, "4_runtime.png")
    return d


def make_all(res, runtime):
    FIG.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)
    s = summarise(res, runtime)
    s.to_csv(RES / "summary.csv", index=False)
    approaches = [a for a in ORDER if a in res.approach.unique()]
    out = {"overall": chart_overall(s, approaches), "by_k": chart_by_k(s, approaches),
           "by_h": chart_by_h(s, approaches), "runtime": chart_runtime(s, approaches)}
    return s, out
