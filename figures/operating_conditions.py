import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from . import DATA

GRID = "#DDE4E8"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
            "font.size": 8.4,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "axes.linewidth": 0.85,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 7.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def build(language, background=None):
    zh = language == "ZH"
    apply_style()
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei" if zh else "Arial", "DejaVu Sans"],
            "path.simplify": False,
        }
    )
    if background is None:
        daily = pd.read_csv(
            DATA / "daily_levels.csv", parse_dates=["day"], float_precision="round_trip"
        )
    else:
        from src.annual.figure_metrics import background_levels

        daily = background_levels(background).reset_index()
        daily["day"] = pd.to_datetime(daily["day"])
    if len(daily) != 362 or not daily.day.is_unique or not daily.day.dt.year.eq(2025).all():
        raise ValueError("Invalid background calendar")
    fig, ax = plt.subplots(figsize=(7.25, 3.05), constrained_layout=True)
    labels = (
        ("气温", "系统运行压力", "价格暴露")
        if zh
        else ("Temperature", "System operating stress", "Price exposure")
    )
    for label, key, color in zip(
        labels, ["temperature", "stress", "spread"], ["#E77C5A", "#8064A2", "#2E86AB"]
    ):
        values = daily[key]
        assert values.between(0, 1).all() and np.isclose(values.max(), 1) and values.min() == 0
        ax.fill_between(daily.day, 0, values, color=color, alpha=0.11, linewidth=0)
        spread = key == "spread"
        ax.plot(
            daily.day, values, color=color, linewidth=1.15, zorder=4 if spread else 2, label=label
        )
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("日期（纽约当地时间）" if zh else "Date (New York local time)")
    ax.set_ylabel("归一化日均值" if zh else "Normalised daily mean")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))

    def tick(x, pos):
        d = mdates.num2date(x)
        if d.year != 2025:
            return "2026年1月" if zh else "Jan 2026"
        return f"{d.month}月" if zh else d.strftime("%b")

    ax.xaxis.set_major_formatter(FuncFormatter(tick))
    ax.grid(axis="y", color=GRID, linewidth=0.65, alpha=0.9)
    ax.set_axisbelow(True)
    ax.legend(
        ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.17), columnspacing=1.55, handlelength=2
    )
    ax.lines[-1].set_linewidth(1.35)
    fig.canvas.draw()
    return fig
