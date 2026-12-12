import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

from src.annual.figure_metrics import peak_decomposition

SEASONS = {"春": 89, "夏": 92, "秋": 90, "冬": 83}
BUDGETS = np.array([50, 60, 70, 75, 80, 85, 90, 100])
METHODS = ["SO-Expectation", "SO-CVaR", "DR-Expectation"]
FIELDS = ["difference", "volume", "timing"]
TITLES = ["峰时段交付电量差", "全天交付量效应", "峰时段分配效应"]
COLORS = ["#906634", "#48769A", "#286D60"]
STYLES = [((0, (3.6, 1.8)), "s", 4.15), ("-", "o", 1.85), ((0, (4.2, 1.6, 0.9, 1.6)), "^", 3.35)]
STROKE_WIDTH = 0.88
EDGE_WIDTH = 0.62

LIMITS = [(-185, 1250), (-990, 1720), (-495, 1800)]
TICKS_SYMLOG = [[-100, 0, 100, 1000], [-600, -100, 0, 100, 1000], [-300, -100, 0, 100, 1000]]


def legend(fig, axes, anchor):
    handles = []
    for stroke, points in axes:
        key = Line2D([], [])
        key.update_from(stroke)
        key.set_marker(points.get_marker())
        key.set_markersize(points.get_markersize())
        key.set_markeredgewidth(points.get_markeredgewidth())
        key.set_markeredgecolor(points.get_markeredgecolor())
        key.set_markerfacecolor(points.get_markerfacecolor())
        handles.append(key)
    return fig.legend(
        handles,
        METHODS,
        loc="center right",
        bbox_to_anchor=anchor,
        ncol=3,
        frameon=False,
        fontsize=7.8,
        columnspacing=1.3,
        handlelength=2.7,
        handletextpad=0.5,
        borderpad=0,
        borderaxespad=0,
    )


def configure_scale(ax, scale, row):
    ax.set_yscale("symlog", base=10, linthresh=100, linscale=0.70)
    ticks = TICKS_SYMLOG[row]
    ax.set_ylim(LIMITS[row])
    ax.set_yticks(ticks, [str(t).replace("-", "−") for t in ticks])
    ax.minorticks_off()
    for t in ticks:
        ax.axhline(
            t,
            color="#778387" if t == 0 else "#DFE4E6",
            lw=0.74 if t == 0 else 0.39,
            ls="-" if t == 0 else (0, (1.8, 2.4)),
            zorder=0,
        )


def build(language):
    frame = peak_decomposition()
    frame = frame.rename(
        index={"MAM": "春", "JJA": "夏", "SON": "秋", "DJF": "冬"}, level="season"
    ).sort_index()
    scale = "symlog"
    font = findfont(FontProperties(family=["Microsoft YaHei", "Noto Sans CJK SC", "SimHei"]))
    plt.rcParams.update(
        {
            "font.family": FontProperties(fname=font).get_name(),
            "font.size": 7.8,
            "text.color": "#293135",
            "xtick.color": "#475154",
            "ytick.color": "#475154",
            "pdf.fonttype": 42,
            "axes.unicode_minus": True,
            "lines.dash_capstyle": "round",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(3, 4, figsize=(190 / 25.4, 127 / 25.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.085, right=0.991, bottom=0.085, top=0.855, hspace=0.24, wspace=0.075)
    series = []
    keys = []
    for i, field in enumerate(FIELDS):
        for j, (season, days) in enumerate(SEASONS.items()):
            ax = axes[i, j]
            configure_scale(ax, scale, i)
            ax.set_xlim(47.6, 102.4)
            ax.set_xticks(BUDGETS)
            ax.tick_params(
                axis="x",
                labelbottom=i == 2,
                length=2.0 if i == 2 else 0,
                pad=2.4,
                width=0.46,
                labelsize=7.5,
            )
            ax.tick_params(
                axis="y",
                labelleft=j == 0,
                length=2 if j == 0 else 0,
                pad=2.0,
                width=0.46,
                labelsize=7.5,
            )
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color("#747F82")
                spine.set_linewidth(0.52)
            for k, (method, (ls, marker, size), color) in enumerate(zip(METHODS, STYLES, COLORS)):
                y = frame.loc[(season, method), field].reindex(BUDGETS).to_numpy()
                (stroke,) = ax.plot(
                    BUDGETS, y, ls=ls, color=color, lw=STROKE_WIDTH, zorder=[2.3, 2.0, 2.15][k]
                )
                (pts,) = ax.plot(
                    BUDGETS,
                    y,
                    ls="none",
                    marker=marker,
                    ms=size,
                    mec=color,
                    mew=EDGE_WIDTH,
                    mfc=color if marker == "o" else "none",
                    zorder=[3.0, 3.2, 3.1][k],
                )
                for artist in (stroke, pts):
                    np.testing.assert_array_equal(artist.get_xdata(), BUDGETS)
                    np.testing.assert_array_equal(artist.get_ydata(), y)
                if i == 0 and j == 0:
                    keys.append((stroke, pts))
                series.append((i, ax, pts))
            if i == 0:
                names = ["Spring", "Summer", "Autumn", "Winter"]
                heading = (
                    f"{season}季（{days}日）" if language == "ZH" else f"{names[j]} ({days} days)"
                )
                ax.set_title(heading, fontsize=8.8, pad=2.7)
        top = axes[i, 0].get_position().y1
        y = top + (0.051 if i == 0 else 0.004)
        fig.text(0.041, y, "abc"[i], fontsize=8.4, fontweight="bold", va="bottom")
        en_titles = [
            "Peak-window delivery gap",
            "Total daily delivery effect",
            "Peak-window allocation effect",
        ]
        title = fig.text(
            0.061, y, TITLES[i] if language == "ZH" else en_titles[i], fontsize=9, va="bottom"
        )
        if i == 0:
            first_heading = title
    fig.canvas.draw()
    header = first_heading.get_window_extent(fig.canvas.get_renderer())
    header_mid = (header.y0 + header.y1) / 2
    anchor = (
        axes[0, -1].get_position().x1,
        fig.transFigure.inverted().transform((0, header_mid))[1],
    )
    key_box = legend(fig, keys, anchor)
    y_label = (
        "日均电量差及其贡献（MWh/日）"
        if language == "ZH"
        else "Mean delivery gap and its components (MWh/day)"
    )
    x_label = "日电量上限（%）" if language == "ZH" else "Daily energy cap (%)"
    fig.text(0.014, 0.485, y_label, rotation=90, va="center", ha="center", fontsize=7.8)
    fig.text(0.538, 0.009, x_label, ha="center", fontsize=8.0)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legend_bounds = key_box.get_window_extent(renderer)
    assert abs((legend_bounds.y0 + legend_bounds.y1) / 2 - header_mid) * 72 / fig.dpi < 0.1
    assert abs(legend_bounds.x1 - axes[0, -1].get_window_extent().x1) * 72 / fig.dpi < 0.1
    assert all(not legend_bounds.overlaps(t.get_window_extent(renderer)) for t in fig.texts)
    assert all(not legend_bounds.overlaps(ax.title.get_window_extent(renderer)) for ax in axes[0])
    for i, axis_row in enumerate(axes):
        for ax in axis_row:
            assert ax.get_yscale() == scale and tuple(ax.get_ylim()) == LIMITS[i]
            np.testing.assert_array_equal(ax.get_yticks(), axis_row[0].get_yticks())

            for labs in (ax.get_xticklabels(), ax.get_yticklabels()):
                bounds = [
                    label.get_window_extent(renderer) for label in labs if label.get_visible()
                ]
                assert not any(b.overlaps(c) for k, b in enumerate(bounds) for c in bounds[k + 1 :])
    bottom_ticks = [
        t.get_window_extent(renderer)
        for ax in axes[-1]
        for t in ax.get_xticklabels()
        if t.get_visible()
    ]
    assert not any(
        t.overlaps(other) for n, t in enumerate(bottom_ticks) for other in bottom_ticks[n + 1 :]
    )
    width, height = fig.get_size_inches()
    crop = Bbox.from_bounds(0, 0, width, first_heading.get_position()[1] * height + 13.8 / 72)
    crop_px = crop.transformed(fig.dpi_scale_trans)
    assert crop_px.contains(legend_bounds.x0, legend_bounds.y0)
    assert crop_px.contains(legend_bounds.x1, legend_bounds.y1)
    for heading in [first_heading, *(ax.title for ax in axes[0])]:
        assert heading.get_window_extent(renderer).y1 < crop_px.y1
    return fig, crop
