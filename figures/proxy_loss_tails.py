import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, ticker
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import DATA

PROPOSED = "DR-CVaR"
BASELINES = ["SO-Expectation", "SO-CVaR", "DR-Expectation"]
METHODS = [*BASELINES, PROPOSED]
BUDGETS = [50, 60, 70, 75, 80, 85, 90, 100]
COLORS = {
    "SO-Expectation": "#A9ADB2",
    "SO-CVaR": "#537B9C",
    "DR-Expectation": "#666B72",
    PROPOSED: "#B44F42",
}
LINES = {
    "SO-Expectation": (0, (1.25, 1.7)),
    "SO-CVaR": (0, (5.3, 2.1)),
    "DR-Expectation": (0, (4.2, 1.6, 1.1, 1.6)),
    PROPOSED: "-",
}
WIDTHS = {"SO-Expectation": 1.24, "SO-CVaR": 1.02, "DR-Expectation": 1.02, PROPOSED: 1.42}
INK = "#24292C"
W, H = 190.0, 88.0


def load_inputs():
    upper = pd.read_csv(DATA / "upper_order_statistics.csv", float_precision="round_trip")
    stats = pd.read_csv(DATA / "budget_risk.csv")
    published = stats.pivot(
        index="budget_pct", columns="method", values="seed_averaged_daily_loss_tail_cvar95"
    )
    assert upper.shape == (36, 4) and upper.apply(lambda s: s.is_monotonic_increasing).all()
    assert published.shape == (8, 4) and stats.n_paired_days.eq(354).all()
    mass = 0.05 * 354
    k = int(mass)
    tail = (upper.iloc[-k:].sum() + (mass - k) * upper.iloc[-k - 1]) / mass
    np.testing.assert_allclose(tail, published.loc[100, upper.columns], rtol=1e-11, atol=1e-7)
    reduction = (
        published[BASELINES].sub(published[PROPOSED], axis="index").div(published[BASELINES]) * 100
    )
    return upper, reduction


def setup(zh):
    family = "DejaVu Sans"
    if zh:
        path = os.environ.get("FIG_CJK_FONT")
        if path:
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
        else:
            family = next(
                name
                for name in ["Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC"]
                if name in font_manager.fontManager.get_font_names()
            )
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 7.4,
            "axes.titlesize": 8.5,
            "axes.labelsize": 7.3,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": "#51595C",
            "axes.linewidth": 0.57,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "xtick.major.size": 2.3,
            "ytick.major.size": 2.3,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "hatch.linewidth": 0.42,
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
        }
    )


def build(language):
    zh = language == "ZH"
    upper, reduction = load_inputs()
    setup(zh)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])

    def label(x, y, s, size, **kw):
        return fig.text(x / W, 1 - y / H, s, va="center", fontsize=size, **kw)

    label(1.8, 5.2, "a", 11, weight="bold")
    label(
        6.5,
        5.2,
        "日代理损失的上尾分位数" if zh else "Upper quantiles of daily proxy loss",
        8.7,
        weight="bold",
    )
    label(91.3, 5.2, "b", 11, weight="bold")
    label(
        96.1,
        5.2,
        "不同日电量上限下的尾部损失降幅" if zh else "Tail-loss reduction across daily energy caps",
        8.7,
        weight="bold",
    )
    ax = axes(14, 20, 68, 53)
    ax.axvspan(95, 100, facecolor="#808080", alpha=0.075, edgecolor="none", zorder=0)
    ax.axvline(95, color="#919191", ls=(0, (3, 2.7)), lw=0.57)
    for method in METHODS:
        edges = np.r_[90, np.arange(319, 355, dtype=float) * 100 / 354]
        levels = upper[method].to_numpy() / 1000
        assert len(levels) == len(edges) - 1 and levels.min() > 45 and levels.max() < 3000
        ax.stairs(
            levels,
            edges,
            baseline=None,
            color=COLORS[method],
            ls=LINES[method],
            lw=WIDTHS[method],
            zorder=3 if method == PROPOSED else 2,
        )
    ax.set_yscale("log")
    ax.set(
        xlim=(90, 100.08),
        ylim=(45, 3000),
        xticks=[90, 92, 94, 95, 96, 98, 100],
        yticks=[50, 100, 200, 500, 1000, 2000],
        xlabel="分位水平（%）" if zh else "Percentile level (%)",
        ylabel="日代理损失（10³ 分/日）" if zh else "Daily proxy loss (10³ model points/day)",
    )
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(ticker.NullLocator())
    ax.grid(axis="y", lw=0.32, color="#E6E6E6")
    ax.set_axisbelow(True)
    lines = [Line2D([], [], color=COLORS[m], ls=LINES[m], lw=WIDTHS[m], label=m) for m in METHODS]
    fig.legend(
        handles=lines,
        loc="center left",
        bbox_to_anchor=(0.010, 1 - 13.2 / H),
        fontsize=7.0,
        ncol=4,
        frameon=False,
        borderaxespad=0,
        handlelength=2.15,
        columnspacing=0.56,
        handletextpad=0.32,
    )
    bar = axes(102, 20, 85.2, 53)
    x = np.arange(len(BUDGETS))
    for j, method in enumerate(BASELINES):
        bar.bar(
            x + (j - 1) * 0.242,
            reduction[method].reindex(BUDGETS).values,
            width=0.22,
            color=COLORS[method],
            edgecolor="#F4F5F5" if method == "SO-CVaR" else "none",
            hatch="///" if method == "SO-CVaR" else None,
            linewidth=0,
            zorder=2,
        )
    bar.set(
        xlim=(-0.55, 7.55),
        ylim=(0, 20),
        xticks=x,
        xticklabels=BUDGETS,
        yticks=[0, 5, 10, 15, 20],
        xlabel="日电量上限（%）" if zh else "Daily energy cap (%)",
        ylabel="尾部平均损失降幅（%）" if zh else "Reduction in mean tail loss (%)",
    )
    bar.grid(axis="y", lw=0.32, color="#E6E6E6")
    bar.set_axisbelow(True)
    handles = [
        Patch(
            facecolor=COLORS[m],
            label=m,
            edgecolor="#F4F5F5" if m == "SO-CVaR" else "none",
            hatch="///" if m == "SO-CVaR" else None,
            linewidth=0,
        )
        for m in BASELINES
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.508, 1 - 13.2 / H),
        fontsize=7.0,
        ncol=3,
        frameon=False,
        borderaxespad=0,
        handlelength=1.05,
        handletextpad=0.44,
        columnspacing=1.0,
    )
    return fig
