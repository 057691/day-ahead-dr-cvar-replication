from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

TAIL_THRESHOLD = 0.95

COLORS = {
    "hero": "#C94F5D",
    "hero_dark": "#A53646",
    "navy": "#284B63",
    "blue": "#64839A",
    "blue_mid": "#8199AA",
    "blue_soft": "#A8B7C1",
    "grey": "#BCC4CA",
    "text": "#374151",
    "pale": "#F2F4F5",
    "pale_red": "#FAECEE",
    "grid": "#E2E6E9",
}

METHOD_COLORS = {
    "gumbel": COLORS["hero"],
    "student_t": "#58778F",
    "gaussian": "#7892A5",
    "clayton": "#9AAAB4",
    "independence": "#B6BEC4",
    "empirical": COLORS["text"],
}

LABELS = {
    "gumbel": "Gumbel",
    "student_t": "Student-t",
    "gaussian": "Gaussian",
    "clayton": "Clayton",
    "independence": "Independence",
    "empirical": "Empirical",
}

DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "tail_density",
    ["#F5F7F8", "#DDE6EC", "#AFC2CF", "#6F91A8", "#284B63"],
)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.1,
            "axes.labelsize": 7.3,
            "axes.titlesize": 7.8,
            "xtick.labelsize": 6.2,
            "ytick.labelsize": 6.2,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def smooth_2d(values: np.ndarray, passes: int = 2) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    for _ in range(passes):
        padded_x = np.pad(result, ((2, 2), (0, 0)), mode="edge")
        result = sum(kernel[i] * padded_x[i : i + result.shape[0], :] for i in range(5))
        padded_y = np.pad(result, ((0, 0), (2, 2)), mode="edge")
        result = sum(kernel[i] * padded_y[:, i : i + result.shape[1]] for i in range(5))
    return result


def gumbel_density_grid(
    theta: float,
    lower: float,
    upper: float,
    size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = np.linspace(lower, upper, size)
    uu, vv = np.meshgrid(grid, grid)
    alpha = 1.0 / theta
    a = -np.log(uu)
    b = -np.log(vv)
    t = np.power(a, theta) + np.power(b, theta)
    log_phi_u = np.log(theta) + (theta - 1.0) * np.log(a) - np.log(uu)
    log_phi_v = np.log(theta) + (theta - 1.0) * np.log(b) - np.log(vv)
    log_psi_second = (
        np.log(alpha)
        - np.power(t, alpha)
        + (alpha - 2.0) * np.log(t)
        + np.log((1.0 - alpha) + alpha * np.power(t, alpha))
    )
    density = np.exp(log_psi_second + log_phi_u + log_phi_v)
    return grid, grid, density


def draw_historical_density_panel(
    fig: plt.Figure,
    slot,
    historical_u: np.ndarray,
    gumbel_theta: float,
) -> None:
    ax = fig.add_subplot(slot)
    hist, xedges, yedges = np.histogram2d(
        historical_u[:, 0],
        historical_u[:, 1],
        bins=24,
        range=[[0, 1], [0, 1]],
    )
    hist = smooth_2d(hist, passes=2)
    density_view = np.log1p(hist.T)
    lower = float(np.quantile(density_view, 0.03))
    upper = float(np.quantile(density_view, 0.97))
    ax.imshow(
        density_view,
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap=DENSITY_CMAP,
        vmin=lower,
        vmax=upper,
        interpolation="bilinear",
        aspect="equal",
    )

    grid_x, grid_y, density = gumbel_density_grid(
        gumbel_theta,
        0.01,
        0.99,
        180,
    )
    ax.contour(
        grid_x,
        grid_y,
        density,
        levels=[1.02, 1.08, 1.16],
        colors=COLORS["hero"],
        linewidths=[0.7, 0.9, 1.15],
        alpha=0.9,
    )
    ax.axvline(
        TAIL_THRESHOLD,
        color=COLORS["hero_dark"],
        linewidth=0.8,
        linestyle=(0, (2.5, 2)),
    )
    ax.axhline(
        TAIL_THRESHOLD,
        color=COLORS["hero_dark"],
        linewidth=0.8,
        linestyle=(0, (2.5, 2)),
    )
    ax.add_patch(
        Rectangle(
            (TAIL_THRESHOLD, TAIL_THRESHOLD),
            1 - TAIL_THRESHOLD,
            1 - TAIL_THRESHOLD,
            fill=False,
            edgecolor=COLORS["hero"],
            linewidth=1.2,
        )
    )

    tail_min = 0.70
    inset = ax.inset_axes([0.045, 0.045, 0.54, 0.54])
    tail_hist, tx, ty = np.histogram2d(
        historical_u[:, 0],
        historical_u[:, 1],
        bins=22,
        range=[[tail_min, 1], [tail_min, 1]],
    )
    tail_hist = smooth_2d(tail_hist, passes=1)
    tail_view = np.log1p(tail_hist.T)
    inset.imshow(
        tail_view,
        origin="lower",
        extent=[tail_min, 1, tail_min, 1],
        cmap=DENSITY_CMAP,
        vmin=float(np.quantile(tail_view, 0.03)),
        vmax=float(np.quantile(tail_view, 0.97)),
        interpolation="bilinear",
        aspect="equal",
    )
    tcx, tcy, tail_density = gumbel_density_grid(
        gumbel_theta,
        tail_min,
        0.999,
        140,
    )
    levels = np.quantile(
        tail_density[np.isfinite(tail_density)],
        [0.42, 0.66, 0.84],
    )
    inset.contour(
        tcx,
        tcy,
        tail_density,
        levels=levels,
        colors=COLORS["hero"],
        linewidths=[0.65, 0.8, 1.0],
    )
    inset.axvline(
        TAIL_THRESHOLD,
        color=COLORS["hero_dark"],
        linewidth=0.6,
        linestyle="--",
    )
    inset.axhline(
        TAIL_THRESHOLD,
        color=COLORS["hero_dark"],
        linewidth=0.6,
        linestyle="--",
    )
    inset.set_xlim(tail_min, 1.0)
    inset.set_ylim(tail_min, 1.0)
    inset.set_xticks([0.70, 0.80, 0.90, 1.00])
    inset.set_yticks([0.70, 0.80, 0.90, 1.00])
    inset.tick_params(labelsize=5.0, length=1.7, pad=1.0)
    inset.set_title(
        "Upper-tail detail",
        fontsize=5.5,
        loc="left",
        pad=2,
        color=COLORS["text"],
    )

    ax.text(
        0.025,
        0.975,
        f"Historical density ($n={len(historical_u):,}$)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=COLORS["navy"],
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.86,
        },
    )
    ax.text(
        0.64,
        0.57,
        "Gumbel fit",
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=5.5,
        color=COLORS["hero_dark"],
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.18",
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.84,
        },
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Price-exposure rank")
    ax.set_ylabel("Power-system-stress rank")
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_title(
        "Historical joint states and fitted tail geometry",
        fontsize=7.8,
        fontweight="bold",
        loc="center",
        pad=7,
    )
    ax.text(
        -0.14,
        1.035,
        "a",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def draw_upper_tail_validation_curve(
    ax: plt.Axes,
    valid_u: np.ndarray,
    summary: dict,
) -> None:
    curves = summary["curves"]
    q = curves["threshold"].to_numpy()
    validation = 100.0 * curves["validation"].to_numpy()
    gumbel = 100.0 * curves["gumbel"].to_numpy()

    ax.axvspan(
        0.9485,
        0.9515,
        color=COLORS["pale_red"],
        zorder=0,
    )
    ax.fill_between(
        q,
        validation,
        gumbel,
        where=q >= 0.94,
        color=COLORS["hero"],
        alpha=0.10,
        zorder=1,
    )
    ax.step(
        q,
        validation,
        where="post",
        color=COLORS["navy"],
        linewidth=1.7,
        label="Validation data",
        zorder=4,
    )

    styles = {
        "gumbel": ("-", 2.2),
        "student_t": ((0, (5, 2)), 1.05),
        "gaussian": ((0, (3, 2)), 1.05),
        "clayton": ((0, (1.2, 1.8)), 1.05),
        "independence": ((0, (6, 2, 1.2, 2)), 1.05),
    }
    for method in [
        "gumbel",
        "student_t",
        "gaussian",
        "clayton",
        "independence",
    ]:
        linestyle, linewidth = styles[method]
        ax.plot(
            q,
            100.0 * curves[method].to_numpy(),
            color=METHOD_COLORS[method],
            linewidth=linewidth,
            linestyle=linestyle,
            label=LABELS[method],
            zorder=3 if method == "gumbel" else 2,
        )

    selected_index = int(np.argmin(np.abs(q - TAIL_THRESHOLD)))
    ax.scatter(
        [TAIL_THRESHOLD, TAIL_THRESHOLD],
        [validation[selected_index], gumbel[selected_index]],
        s=[27, 34],
        color=[COLORS["navy"], COLORS["hero"]],
        edgecolor="white",
        linewidth=0.6,
        zorder=5,
    )
    ax.axvline(
        TAIL_THRESHOLD,
        color=COLORS["hero_dark"],
        linestyle=(0, (2.5, 2.5)),
        linewidth=0.75,
        zorder=1,
    )
    ax.text(
        TAIL_THRESHOLD + 0.0008,
        0.04,
        "$q=0.95$",
        color=COLORS["hero_dark"],
        fontsize=5.5,
        ha="left",
        va="bottom",
    )

    ax.set_xlim(0.920, 0.968)
    ax.set_ylim(0.0, 1.30)
    ax.set_xticks([0.92, 0.93, 0.94, 0.95, 0.96])
    ax.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2])
    ax.set_xlabel("Upper-tail threshold, $q$")
    ax.set_ylabel("Joint exceedance probability (%)")
    ax.set_title(
        "Copula upper-tail validation",
        fontsize=7.8,
        fontweight="bold",
        loc="center",
        pad=7,
    )
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=2.5, width=0.65)
    legend = ax.legend(
        loc="upper right",
        ncol=2,
        fontsize=5.15,
        handlelength=2.0,
        columnspacing=0.75,
        labelspacing=0.35,
        borderpad=0.35,
        frameon=True,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("none")
    legend.get_frame().set_alpha(0.88)
    ax.text(
        -0.14,
        1.035,
        "b",
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def draw_tail_density_row(
    fig: plt.Figure,
    slot,
    draws: dict[str, np.ndarray],
    diagnostics: pd.DataFrame,
    fit: pd.DataFrame,
) -> None:
    sub = slot.subgridspec(
        1,
        5,
        width_ratios=[1, 1, 1, 1, 0.055],
        wspace=0.17,
    )
    methods = ["independence", "gaussian", "gumbel", "empirical"]
    axes = [fig.add_subplot(sub[0, i]) for i in range(4)]
    cax = fig.add_subplot(sub[0, 4])
    tail_min = 0.75
    bins = 27
    histograms = {}
    for method in methods:
        hist, xedges, yedges = np.histogram2d(
            draws[method][:, 0],
            draws[method][:, 1],
            bins=bins,
            range=[[tail_min, 1.0], [tail_min, 1.0]],
        )
        histograms[method] = hist
    max_log = max(float(np.log1p(hist).max()) for hist in histograms.values())

    image = None
    for index, (ax, method) in enumerate(zip(axes, methods)):
        hist = histograms[method]
        image = ax.imshow(
            np.log1p(hist.T),
            origin="lower",
            extent=[tail_min, 1.0, tail_min, 1.0],
            cmap=DENSITY_CMAP,
            vmin=0.0,
            vmax=max_log,
            interpolation="nearest",
            aspect="equal",
        )
        ax.axvline(
            TAIL_THRESHOLD,
            color=COLORS["hero_dark"],
            linewidth=0.65,
            linestyle=(0, (2.5, 2)),
        )
        ax.axhline(
            TAIL_THRESHOLD,
            color=COLORS["hero_dark"],
            linewidth=0.65,
            linestyle=(0, (2.5, 2)),
        )
        ax.add_patch(
            Rectangle(
                (TAIL_THRESHOLD, TAIL_THRESHOLD),
                1 - TAIL_THRESHOLD,
                1 - TAIL_THRESHOLD,
                fill=False,
                edgecolor=COLORS["hero"],
                linewidth=1.0,
            )
        )
        title_color = COLORS["hero_dark"] if method == "gumbel" else COLORS["text"]
        ax.set_title(
            LABELS[method],
            fontsize=6.7,
            color=title_color,
            fontweight="bold" if method == "gumbel" else "normal",
            pad=4,
        )
        ax.set_xlim(tail_min, 1.0)
        ax.set_ylim(tail_min, 1.0)
        ax.set_xticks([0.75, 0.85, 0.95, 1.0])
        ax.set_yticks([0.75, 0.85, 0.95, 1.0])
        ax.tick_params(labelsize=5.3, length=2.0, pad=1.5)
        if index > 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Power-system-stress rank", fontsize=6.2)
        ax.set_xlabel("Price-exposure rank", fontsize=6.0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.25 if method == "gumbel" else 0.65)
            spine.set_color(COLORS["hero"] if method == "gumbel" else "#AEB7BE")

    if image is not None:
        colorbar = fig.colorbar(image, cax=cax)
        colorbar.set_ticks([0, max_log])
        colorbar.set_ticklabels(["low", "high"])
        colorbar.ax.tick_params(labelsize=5.1, length=1.8)
        colorbar.set_label("Draw density", fontsize=5.8)
        colorbar.outline.set_linewidth(0.55)

    row_box = slot.get_position(fig)
    fig.text(
        row_box.x0 - 0.018,
        row_box.y1 + 0.035,
        "c",
        fontsize=8.5,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    fig.text(
        0.5 * (row_box.x0 + row_box.x1),
        row_box.y1 + 0.035,
        "Joint upper-tail structure in 36,000 test-scenario draws",
        fontsize=7.8,
        fontweight="bold",
        ha="center",
        va="bottom",
    )
