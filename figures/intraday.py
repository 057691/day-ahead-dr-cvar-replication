import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.annual.figure_metrics import BUDGETS, METHODS, intraday

from . import DATA

COLORS = ("#7F7F7F", "#2F75A6", "#D98C2B", "#C94B55")
STYLES = (":", "--", "-.", "-")
HOURS = np.arange(24)


def checked(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in fig.findobj(matplotlib.text.Text):
        if not artist.get_visible() or not artist.get_text().strip():
            continue
        box = artist.get_window_extent(renderer)
        if box.width and box.height and not fig.bbox.padded(1).contains(*box.min):
            raise ValueError(f"Label extends outside the page: {artist.get_text()}")
        if box.width and box.height and not fig.bbox.padded(1).contains(*box.max):
            raise ValueError(f"Label extends outside the page: {artist.get_text()}")
    return fig


def build(number, language):
    zh = language == "ZH"
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei" if zh else "Arial",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.linewidth": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    profiles, cube, _ = intraday()
    return plot_profiles(profiles, zh) if number == 6 else plot_day_counts(cube, zh)


def plot_profiles(profiles, zh):
    def L(en, cn):
        return cn if zh else en

    inputs = pd.read_csv(DATA / "reference_profiles.csv").sort_values("hb")
    assert np.array_equal(inputs.hb, HOURS) and np.isfinite(profiles.to_numpy()).all()

    fig = plt.figure(figsize=(190 / 25.4, 194 / 25.4))
    grid = fig.add_gridspec(
        5,
        4,
        left=0.129,
        right=0.983,
        bottom=0.101,
        top=0.923,
        height_ratios=(1.2, 1, 1, 1, 1),
        wspace=0.18,
        hspace=0.48,
    )
    ax = fig.add_subplot(grid[0, :])
    measures = (
        (
            "nominal_capacity_mw_normalized",
            L("Estimated response capacity", "估计响应容量"),
            "#2A9D8F",
        ),
        ("nominal_price_usd_mwh_normalized", L("Positive price spread", "正价差"), "#2F89A8"),
        ("nominal_stress_normalized", L("System operating stress", "系统运行压力"), "#7B61A3"),
    )
    for column, label, color in measures:
        y = inputs[column].to_numpy()
        assert np.isfinite(y).all() and np.isclose(y.min(), 0) and np.isclose(y.max(), 1)
        ax.plot(HOURS, y, label=label, color=color, lw=1.25)
    ax.set(
        xlim=(0, 23),
        ylim=(0, 1.05),
        xticks=(0, 4, 8, 12, 16, 20, 23),
        yticks=(0, 0.5, 1),
        ylabel=L("Normalised indicator", "归一化指标"),
    )
    fig.text(0.022, 0.974, "a", weight="bold", fontsize=10)
    fig.text(
        0.121,
        0.974,
        L(
            "Mean hourly operating conditions on the reference high-loss days",
            "参考高损失日的逐时平均运行条件",
        ),
        weight="bold",
        fontsize=10,
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.018),
        frameon=False,
        ncol=3,
        fontsize=7.6,
        borderaxespad=0,
        columnspacing=1.7,
    )
    for pos, budget in enumerate(BUDGETS):
        group, col = divmod(pos, 4)
        frame = profiles.loc[budget]
        for diff in (False, True):
            ax = fig.add_subplot(grid[1 + 2 * group + int(diff), col])
            ax.axvspan(16, 21, color="#EBEDF0", lw=0)
            if diff:
                ax.axhline(0, color="#70777B", lw=0.72, zorder=0)
            for method, color, style in zip(METHODS, COLORS, STYLES):
                series = frame.loc[method]
                if diff:
                    if method == "DR-CVaR":
                        continue
                    y = (
                        frame.loc["DR-CVaR", "mean_simulated_delivery_mw"]
                        - series.mean_simulated_delivery_mw
                    )
                else:
                    y = series.mean_commitment_mw
                ax.plot(HOURS, y, color=color, ls=style, lw=1.2)
            if not diff:
                ax.set_title(
                    (f"{budget}% 日电量上限" if zh else f"{budget}% daily energy cap"),
                    fontsize=8.3,
                    pad=3,
                )
            ax.set(
                xlim=(0, 23),
                xticks=(0, 6, 12, 18, 23),
                ylim=(-300, 300) if diff else (0, 1100),
                yticks=(-300, 0, 300) if diff else (0, 500, 1000),
            )
            ax.tick_params(length=2, labelsize=7.55, labelleft=col == 0, labelbottom=diff)
            if col == 0:
                ax.set_ylabel(
                    L("Simulated delivery\ngap (MW)", "模拟交付功率差\n（MW）")
                    if diff
                    else L("Day-ahead response\ncommitment (MW)", "日前响应承诺功率\n（MW）"),
                    fontsize=8,
                )
                fig.text(
                    0.012,
                    ax.get_position().y1,
                    ("c" if diff else "b") + str(group + 1),
                    fontsize=10,
                    weight="bold",
                )
    fig.text(0.552, 0.060, L("Hour of day (h)", "日内时刻（h）"), ha="center", fontsize=8)
    handles = [Line2D([], [], color=c, ls=s, lw=1.5) for c, s in zip(COLORS, STYLES)]
    fig.legend(
        handles,
        METHODS,
        loc="center",
        bbox_to_anchor=(0.552, 0.026),
        ncol=4,
        frameon=False,
        fontsize=7.7,
    )
    return checked(fig)


def plot_day_counts(cube, zh):
    def L(en, cn):
        return cn if zh else en

    assert cube.shape == (3, 3, 18, 24)
    budgets = (50, 75, 100)
    methods = METHODS[:3]
    assert np.isfinite(cube).all()
    rounded = np.rint(cube)
    more = (rounded > 0).sum(axis=2)
    less = (rounded < 0).sum(axis=2)
    tied = (rounded == 0).sum(axis=2)
    assert np.all(more + less + tied == 18)
    proposed, comparator, baseline = "#B44F42", "#929496", "#69747C"
    fig, axes = plt.subplots(3, 3, figsize=(190 / 25.4, 87 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.098, right=0.991, top=0.845, bottom=0.141, wspace=0.106, hspace=0.17)
    center = (fig.subplotpars.left + fig.subplotpars.right) / 2
    legend = [
        Patch(
            facecolor=proposed,
            label=L("Higher simulated delivery under DR-CVaR", "DR-CVaR 模拟交付功率较高"),
        ),
        Patch(
            facecolor=comparator,
            label=L("Higher simulated delivery under the comparator", "对照策略模拟交付功率较高"),
        ),
    ]
    fig.legend(
        handles=legend,
        loc="center right",
        bbox_to_anchor=(0.994, 0.968),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handlelength=0.84,
        handletextpad=0.45,
        columnspacing=1.8,
    )
    ticks = (0, 4, 8, 12, 16, 20, 23)
    for j, method in enumerate(methods):
        row = axes[j, 0].get_position()
        fig.text(
            0.014,
            (row.y0 + row.y1) / 2,
            method,
            ha="center",
            va="center",
            rotation=90,
            fontsize=7.3,
        )
        for i, budget in enumerate(budgets):
            ax = axes[j, i]
            if j == 0:
                ax.set_title(
                    (f"{budget}% 日电量上限" if zh else f"{budget}% daily energy cap"),
                    fontsize=7.8,
                    pad=3,
                )
            ax.bar(HOURS, more[i, j], width=0.77, color=proposed, linewidth=0, zorder=2)
            ax.bar(HOURS, -less[i, j], width=0.77, color=comparator, linewidth=0, zorder=2)
            ax.axhline(0, color=baseline, lw=0.67, zorder=3)
            ax.set(
                xlim=(-0.65, 23.65), ylim=(-18.55, 18.55), xticks=ticks, yticks=(-18, -9, 0, 9, 18)
            )
            ax.set_xticklabels([f"{h:02d}" for h in ticks])
            ax.set_xticks([h for h in HOURS if h not in ticks], minor=True)
            ax.set_yticklabels(("18", "9", "0", "9", "18"))
            ax.tick_params(
                axis="y",
                left=i == 0,
                labelleft=i == 0,
                length=2,
                width=0.45,
                pad=1.8,
                color=baseline,
                labelsize=7.5,
            )
            ax.tick_params(
                axis="x",
                which="major",
                bottom=j == 2,
                labelbottom=j == 2,
                length=2.5,
                width=0.45,
                pad=1.8,
                color=baseline,
                labelsize=7.5,
            )
            ax.tick_params(
                axis="x", which="minor", bottom=j == 2, length=1.5, width=0.45, color=baseline
            )
            for spine in ax.spines.values():
                spine.set_visible(False)
            if j == 2:
                ax.spines["bottom"].set(visible=True, color=baseline, linewidth=0.45)
    fig.text(
        0.044,
        (fig.subplotpars.bottom + fig.subplotpars.top) / 2,
        L("Number of reference high-loss days", "参考高损失日数"),
        ha="center",
        va="center",
        rotation=90,
        fontsize=7.4,
    )
    fig.text(
        center, 0.008, L("Hour of day (h)", "日内时刻（h）"), ha="center", va="bottom", fontsize=7.6
    )
    return checked(fig)
