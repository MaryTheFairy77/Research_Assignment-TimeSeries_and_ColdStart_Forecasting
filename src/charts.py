"""Step 3: summary numbers + presentation charts (16:9 PNG, large fonts, one colour per approach).

Charts show ACCURACY = 1 - WAPE (higher bar = better), floored at 0%: an error bigger than
total sales (WAPE > 100%) is shown as 0% accuracy and flagged on the chart.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
RES = HERE / "results"

# one colour (+ marker) per approach, used everywhere; palette checked for colour-blind separation
STYLE = {
    "baseline": {"label": "Simple baseline", "color": "#5F6368", "hatch": "//", "marker": "X"},
    "local": {"label": "Local classical", "color": "#2563C9", "hatch": None, "marker": "o"},
    "global": {"label": "Global LightGBM", "color": "#0F7B4B", "hatch": None, "marker": "s"},
    "zig": {"label": "ZIG MC (paper)", "color": "#B0207A", "hatch": None, "marker": "D"},
    "prophet": {"label": "Prophet", "color": "#F29A2E", "hatch": None, "marker": "^"},
    "chronos": {"label": "Chronos (pretrained)", "color": "#A3A9B0", "hatch": None, "marker": "v"},
}
ORDER = list(STYLE)
EVAL_H = [1, 3, 6]
TEXT = "#202124"
MUTED = "#5F6368"

plt.rcParams.update({
    "font.size": 18, "axes.titlesize": 24, "axes.titleweight": "bold", "axes.labelsize": 18,
    "xtick.labelsize": 17, "ytick.labelsize": 15, "legend.fontsize": 15, "axes.edgecolor": "#BDC1C6",
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": MUTED,
    "font.family": "DejaVu Sans",
})
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
ACC_LABEL = "Forecast accuracy (100% − WAPE, higher is better)"


def wape(g):
    return np.abs(g.y - g.yhat).sum() / g.y.sum()


def bias(g):
    return (g.yhat - g.y).sum() / g.y.sum()


def summarise(res: pd.DataFrame, runtime: dict) -> pd.DataFrame:
    r = res[res.h.isin(EVAL_H)]
    rows = []
    for view, keys in [("overall", []), ("by_k", ["k"]), ("by_h", ["h"])]:
        for key, g in r.groupby(["approach"] + keys):
            key = key if isinstance(key, tuple) else (key,)
            w = wape(g)
            rows.append({"view": view, "approach": key[0], "level": key[1] if keys else "all",
                         "wape": round(w, 4), "accuracy": round(max(0.0, 1 - w), 4), "bias": round(bias(g), 4),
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


def _name(a):
    return STYLE[a]["label"]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150, facecolor="white")
    plt.close(fig)


def _bars(ax, x, vals, a, width, wapes=None, fontsize=20, fmt="{:.0%}"):
    st = STYLE[a]
    bars = ax.bar(x, vals, width=width * 0.92, color=st["color"], label=st["label"], hatch=st["hatch"],
                  edgecolor="white", linewidth=0)
    for i, (b, v) in enumerate(zip(bars, vals)):
        txt = fmt.format(v)
        if wapes is not None and wapes[i] > 1:
            txt = "0%\n(error >\nsales)" if width > 0.3 else "0%*"
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, txt, ha="center", va="bottom",
                fontsize=fontsize, color=TEXT, fontweight="bold", linespacing=0.9)
    return bars


def _pivot(s, view, col, approaches):
    return s[s.view == view].pivot(index="level", columns="approach", values=col)[approaches]


# ----------------------------------------------------------------------------- chart 1
def chart_overall(s, approaches):
    o = s[s.view == "overall"].set_index("approach").reindex(approaches)
    best = o.accuracy.drop("baseline", errors="ignore").idxmax()
    fig, ax = plt.subplots(figsize=(16, 9))
    for i, a in enumerate(approaches):
        _bars(ax, [i], [o.accuracy[a]], a, 0.7, wapes=[o.wape[a]])
    ax.set_xticks(range(len(approaches)), [_name(a).replace(" (", "\n(") for a in approaches])
    ax.set_ylabel(ACC_LABEL)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_title(f"Across all new products, {_name(best)} is the most accurate", loc="left", pad=20)
    ax.set_ylim(0, max(o.accuracy.max() * 1.2, 0.1))
    _clean(ax)
    _save(fig, "1_overall_accuracy.png")
    return o.accuracy


# ----------------------------------------------------------------------------- chart 2 (line)
def chart_by_k(s, approaches):
    acc = _pivot(s, "by_k", "accuracy", approaches)
    wp = _pivot(s, "by_k", "wape", approaches)
    fb = _pivot(s, "by_k", "fallback_share", approaches)
    ks = np.array(acc.index, dtype=int)
    fig, ax = plt.subplots(figsize=(16, 9))
    ends = {}
    for a in approaches:
        st = STYLE[a]
        y = acc[a].values
        is_fb = fb[a].values > 0.5 if a != "baseline" else np.zeros(len(ks), bool)
        lw = 4 if a == "global" else 2.5
        # dotted where the approach could not fit and used the category average
        if is_fb.any():
            last_fb = np.where(is_fb)[0].max()
            ax.plot(ks[: last_fb + 2], y[: last_fb + 2], color=st["color"], lw=lw, ls=(0, (2, 2)), alpha=0.8)
            ax.plot(ks[last_fb + 1:], y[last_fb + 1:], color=st["color"], lw=lw)
        else:
            ax.plot(ks, y, color=st["color"], lw=lw, ls=(0, (6, 3)) if a == "baseline" else "-")
        ax.scatter(ks[~is_fb], y[~is_fb], color=st["color"], marker=st["marker"], s=90, zorder=3,
                   edgecolor="white", linewidth=1.5, label=st["label"])
        ax.scatter(ks[is_fb], y[is_fb], facecolor="white", edgecolor=st["color"], marker=st["marker"], s=90,
                   zorder=3, linewidth=2)
        ends[a] = y[-1]
    # direct labels at the right end, nudged apart so they don't collide
    placed = []
    for a in sorted(ends, key=ends.get):
        yv = ends[a]
        if placed and yv - placed[-1] < 0.035:
            yv = placed[-1] + 0.035
        placed.append(yv)
        ax.text(ks[-1] + 0.25, yv, f"{_name(a)}  {ends[a]:.0%}", va="center", fontsize=15,
                color=TEXT, fontweight="bold" if a == "global" else "normal")
    ax.set_xlim(-0.3, ks[-1] + 3.6)
    ax.set_xticks(ks, ["Launch\nday" if k == 0 else str(k) for k in ks])
    ax.set_xlabel("Months of sales history the new product has when we forecast")
    ax.set_ylabel(ACC_LABEL)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_ylim(0, min(1, acc.max().max() + 0.12))
    winners = acc.drop(columns="baseline", errors="ignore").idxmax(axis=1)
    best0 = winners.loc[0]
    if (winners == best0).all():
        title = f"{_name(best0)} is the most accurate at every stage"
    else:
        title = f"No history: {_name(best0)} is most accurate"
    ax.set_title(title, loc="left", pad=20)
    for a in approaches:  # explain any stretch floored at 0%
        flo = ks[(wp[a].values > 1)]
        if len(flo):
            ax.text(flo.mean(), 0.015, f"{_name(a)}: error bigger than total sales (shown as 0%)",
                    ha="center", va="bottom", fontsize=13, color=MUTED)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(matplotlib.lines.Line2D([], [], color=MUTED, ls=(0, (2, 2)), marker="o", mfc="white", lw=2))
    labels.append("Hollow / dotted = too little history, used category average")
    ax.legend(handles, labels, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.15),
              fontsize=14)
    _clean(ax)
    _save(fig, "2_accuracy_vs_history.png")
    return acc


# ----------------------------------------------------------------------------- chart 3
def chart_by_h(s, approaches):
    acc = _pivot(s, "by_h", "accuracy", approaches)
    wp = _pivot(s, "by_h", "wape", approaches)
    hs = list(acc.index)
    w = 0.88 / len(approaches)
    fig, ax = plt.subplots(figsize=(16, 9))
    for j, a in enumerate(approaches):
        x = np.arange(len(hs)) + (j - (len(approaches) - 1) / 2) * w
        _bars(ax, x, acc[a].values, a, w, wapes=wp[a].values, fontsize=12.5 if w < 0.18 else 15)
    ax.set_xticks(range(len(hs)), [f"{h} month{'s' if h != 1 else ''} ahead" for h in hs])
    ax.set_ylabel(ACC_LABEL)
    ax.yaxis.set_major_formatter(PCT)
    best = {h: acc.loc[h].drop("baseline", errors="ignore").idxmax() for h in hs}
    title = (f"{_name(best[hs[0]])} is most accurate 1, 3 and 6 months ahead" if len(set(best.values())) == 1
             else "The most accurate approach depends on how far ahead we look")
    ax.set_title(title, loc="left", pad=20)
    ax.set_ylim(0, acc.max().max() * 1.2)
    ax.legend(frameon=False, ncol=len(approaches), loc="upper center", bbox_to_anchor=(0.5, -0.07), fontsize=14)
    if (wp > 1).any().any():
        ax.text(0.0, -0.17, "* 0% = error larger than total sales (accuracy floored at 0%).",
                transform=ax.transAxes, fontsize=13, color=MUTED)
    _clean(ax)
    _save(fig, "3_accuracy_by_horizon.png")
    return acc


# ----------------------------------------------------------------------------- chart 4
def chart_runtime(s, approaches):
    d = s[s.view == "runtime"].set_index("approach").runtime_s.reindex(approaches)
    fig, ax = plt.subplots(figsize=(16, 9))
    for i, a in enumerate(approaches):
        st = STYLE[a]
        ax.bar(i, d[a], width=0.64, color=st["color"], hatch=st["hatch"], edgecolor="white", linewidth=0)
        ax.text(i, d[a], "<1 s" if d[a] < 1 else f"{d[a]:.0f} s", ha="center", va="bottom", fontsize=20,
                color=TEXT, fontweight="bold")
    ax.set_xticks(range(len(approaches)), [_name(a).replace(" (", "\n(") for a in approaches])
    ax.set_ylabel("Total run time, all products and folds (seconds)\nlower is cheaper")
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
    for old in FIG.glob("*.png"):
        old.unlink()
    s = summarise(res, runtime)
    s.to_csv(RES / "summary.csv", index=False)
    approaches = [a for a in ORDER if a in res.approach.unique()]
    out = {"overall": chart_overall(s, approaches), "by_k": chart_by_k(s, approaches),
           "by_h": chart_by_h(s, approaches), "runtime": chart_runtime(s, approaches)}
    return s, out
