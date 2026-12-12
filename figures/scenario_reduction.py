from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from . import DATA
from .calendar_panel import BASE, FAST, draw_calendar

ORDER = [FAST, *BASE]

COL = dict(zip(ORDER, ["#B44F42", "#537B9C", "#777F86", "#BA935D"]))
MARK = dict(zip(ORDER, ["D", "o", "^", "s"]))
STYLE = dict(zip(ORDER, ["solid", (0, (4, 2)), (0, (1, 1.6)), (0, (4, 1.6, 1, 1.6))]))
INK = "#272C2E"
AUX = "#4D5457"
W, H = 190.0, 149.0


def setup():
    import os

    candidate = Path(
        os.environ.get("FIG_CJK_FONT", Path(os.environ.get("WINDIR", "")) / "Fonts" / "msyh.ttc")
    )
    if candidate.is_file():
        fm.fontManager.addfont(str(candidate))
        font = fm.FontProperties(fname=str(candidate)).get_name()
    else:
        font = fm.FontProperties(
            fname=fm.findfont("Noto Sans CJK SC", fallback_to_default=False)
        ).get_name()
    plt.rcParams.update(
        {
            "font.family": [font, "DejaVu Sans"],
            "font.size": 7.3,
            "axes.labelsize": 7.7,
            "axes.unicode_minus": False,
            "axes.linewidth": 0.60,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def axes(fig, x, y, w, h):
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def label(fig, x, y, text, size=7.2, **kw):
    return fig.text(x / W, 1 - y / H, text, fontsize=size, va="center", **kw)


def title(fig, x, y, panel, name):
    label(fig, x, y, panel, 11.2, weight="bold")
    label(fig, x + 5, y, name, 9.6, weight="bold")


def mixwhite(col, amount):
    return np.asarray(to_rgb(col)) * (1 - amount) + amount


def full_coverage_curve(frame):
    """Use all 354 days as the denominator at every error threshold."""
    saturated = np.isclose(frame.identical_tail_coverage_pct.to_numpy(), 100, atol=1e-8, rtol=0)
    errors = frame.proxy_gap_pct.to_numpy()
    events, counts = np.unique(errors[saturated], return_counts=True)
    rate = 100 * np.cumsum(counts) / len(frame)
    for t in [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 70]:
        index = np.searchsorted(events, t, side="right")
        expected = 100 * np.count_nonzero(saturated & (errors <= t)) / len(frame)
        assert np.isclose(rate[index - 1] if index else 0, expected)
    return events, rate


def joint(fig, df, eng):
    ax = axes(fig, 14, 20, 77, 49)
    right = 45
    ax.set(
        xlim=(0, right),
        ylim=(-1, 101),
        xticks=np.arange(0, right + 1, 5),
        yticks=[0, 25, 50, 75, 100],
        xlabel="Proxy commitment error threshold (%)" if eng else "代理承诺误差阈值（%）",
        ylabel="Share of all evaluation days (%)" if eng else "占全部评价日的比例（%）",
    )
    for i in (1, 3, 2, 0):
        method = ORDER[i]
        events, rate = full_coverage_curve(df[df.method == method])
        assert events[-1] <= right
        xx = np.r_[0, events, right]
        yy = np.r_[0, rate, rate[-1]]
        ax.step(
            xx,
            yy,
            where="post",
            c=COL[method],
            ls=STYLE[method],
            lw=1.28 if i == 0 else 1.10,
            zorder=2 + i * 0.01,
        )
        # Stagger markers without interpolating between steps.
        marks = np.arange(5.0 + 1.7 * i, right - 0.5, 9)
        values = yy[np.searchsorted(xx, marks, side="right") - 1]
        ax.scatter(
            marks,
            values,
            s=12 if i == 0 else 10,
            marker=MARK[method],
            c=COL[method],
            edgecolors="white",
            linewidth=0.32,
            zorder=4,
        )
    return ax


def paired(fig, df, eng):
    ax = axes(fig, 108, 20, 65.5, 49)
    lo, hi = (-15, 20)
    ax.set(
        xlim=(lo, hi),
        ylim=(0.48, 3.60),
        yticks=[3, 2, 1],
        yticklabels=["B1", "B2", "B3"],
        xticks=np.arange(-15, 21, 5),
        xlabel="Paired reduction in proxy commitment error (pp)"
        if eng
        else "配对代理承诺误差降幅（百分点）",
    )
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color="#414749", ls=(0, (3, 1.65)), lw=0.9, zorder=1)
    transform = ax.get_yaxis_transform()
    ax.text(
        1.10,
        3.47,
        "Median (pp)" if eng else "中位数（百分点）",
        transform=transform,
        ha="center",
        fontsize=7,
    )
    for i, m in enumerate(BASE):
        v = df.loc[df.method == m, "baseline_minus_proposed_pp"].to_numpy()
        y = 3 - i
        jitter = (((3 * np.arange(len(v))) % 17) - 8) / 8
        ax.scatter(
            v,
            y + 0.15 + 0.075 * jitter,
            s=2,
            marker=MARK[m],
            color=COL[m],
            alpha=0.40,
            edgecolors="none",
            zorder=2,
        )
        q05, q25, med, q75, q95 = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95])
        half = 0.083
        ax.hlines(y, q05, q95, color=INK, lw=0.69, zorder=3)
        ax.vlines([q05, q95], y - half * 0.75, y + half * 0.75, color=INK, lw=0.69, zorder=3)
        ax.add_patch(
            Rectangle(
                (q25, y - half),
                q75 - q25,
                2 * half,
                edgecolor=COL[m],
                facecolor=mixwhite(COL[m], 0.75),
                lw=0.88,
                zorder=4,
            )
        )
        ax.vlines(med, y - half, y + half, color=INK, lw=1.05, zorder=5)
        ax.text(
            1.10,
            y,
            f"{med:+.2f}",
            transform=transform,
            va="center",
            ha="center",
            fontsize=7.7,
            clip_on=False,
        )
    return ax


def build(language):
    setup()
    path = DATA / "annual_354_four_methods.csv"
    df = pd.read_csv(path)
    eng = language == "EN"
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=150)
    names = (
        [
            "Decision-loss-guided scenario reduction",
            "B1  Path-distance k-medoids",
            "B2  Random-start path k-medoids",
            "B3  Sinkhorn-SR",
        ]
        if eng
        else [
            "决策损失引导的情景缩减",
            "B1  轨迹距离 k-medoids",
            "B2  随机初始化轨迹 k-medoids",
            "B3  Sinkhorn-SR",
        ]
    )
    handles = [
        Line2D(
            [],
            [],
            color=COL[m],
            ls=STYLE[m],
            lw=0.95,
            marker=MARK[m],
            ms=4.2,
            markeredgewidth=0.55,
            markeredgecolor="white",
            label=name,
        )
        for m, name in zip(ORDER, names)
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 1 + 1.1 / H),
        frameon=False,
        ncol=2,
        handlelength=1.85,
        columnspacing=2.4,
        handletextpad=0.45,
        labelspacing=0.15,
        fontsize=7.5,
    )
    title(fig, 2.3, 14.1, "a", "Proxy commitment fidelity" if eng else "代理承诺保真度")
    title(fig, 100.3, 14.1, "b", "Paired error improvement" if eng else "配对误差改善")
    label(
        fig,
        14,
        17.9,
        "Full coverage of high-loss trajectories" if eng else "条件：高损失轨迹全部覆盖",
        7.0,
        color=AUX,
    )
    joint(fig, df, eng)
    paired(fig, df, eng)
    draw_calendar(fig, axes, label, (W, H), title, eng, path)
    return fig
