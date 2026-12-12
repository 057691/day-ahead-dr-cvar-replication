import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_hex
from matplotlib.text import Text

from . import DATA
from . import joint_panels as source

BASE_HEIGHT = 5.7
EXTRA_HEIGHT = 0.0
HEIGHT = BASE_HEIGHT + EXTRA_HEIGHT


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validation_curves(valid_u, summary):
    assert valid_u.shape == (355, 2)
    fit = read(DATA / "fit_parameters.json")
    assert summary["selection_results"] == fit["fits"]
    curves = pd.read_csv(DATA / "upper_tail_curves.csv", float_precision="round_trip")
    empirical = np.asarray([(np.min(valid_u, axis=1) > q).mean() for q in curves.threshold])
    assert np.array_equal(curves.validation.to_numpy(), empirical)
    return curves.copy()


def localize(fig, language):
    translations = {
        "Price-exposure rank": "电价暴露秩",
        "Power-system-stress rank": "系统压力秩",
        "Historical joint states and fitted tail geometry": "历史联合分布与上尾拟合",
        "Upper-tail detail": "上尾局部",
        "Gumbel fit": "Gumbel 拟合",
        "Copula upper-tail validation": "Copula 上尾验证",
        "Validation data": "验证数据",
        "Joint exceedance probability (%)": "联合超越概率（%）",
        "Upper-tail threshold, $q$": "上尾阈值 $q$",
        "Draw density": "抽样密度",
        "low": "低",
        "high": "高",
    }
    for artist in fig.findobj(match=Text):
        value = artist.get_text()
        if language == "ZH" and value in translations:
            artist.set_text(translations[value])
        elif value == "Historical density ($n=1,799$)":
            artist.set_text(
                "训练数据（1,799 日）" if language == "ZH" else "Training data (1,799 days)"
            )
        elif value == "Joint upper-tail structure in 36,000 test-scenario draws":
            artist.set_text(
                "四种抽样方法的联合上尾分布"
                if language == "ZH"
                else "Joint upper-tail distributions by sampling method"
            )


def build(language):
    source.apply_style()
    palette_evidence = {
        "colors": {
            "hero": "#D7191C",
            "hero_dark": "#B2182B",
            "navy": "#1F4EAD",
            "text": "#333333",
            "pale_red": "#FDEBEC",
            "grid": "#E8E8E8",
            "nonhero_frame": "#888888",
        },
        "method_colors": {
            "gumbel": "#D7191C",
            "student_t": "#4E70BD",
            "gaussian": "#7892CD",
            "clayton": "#A2B2DC",
            "independence": "#CAD2E8",
            "empirical": "#333333",
        },
    }
    source.COLORS.update(
        {k: v for k, v in palette_evidence["colors"].items() if k != "nonhero_frame"}
    )
    source.METHOD_COLORS.update(palette_evidence["method_colors"])
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "Arial", "DejaVu Sans"]
            if language == "ZH"
            else ["Arial", "Microsoft YaHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "stixsans",
            "pdf.fonttype": 42,
        }
    )
    train = pd.read_csv(DATA / "training_daily.csv", float_precision="round_trip")
    valid = pd.read_csv(DATA / "validation_daily.csv", float_precision="round_trip")
    fit = read(DATA / "fit_parameters.json")
    summary = {"selection_results": fit["fits"]}

    summary["curves"] = validation_curves(valid[["u_price", "u_stress"]].to_numpy(), summary)
    with np.load(DATA / "joint_draws.npz", allow_pickle=False) as frozen:
        draws = {k: frozen[k] for k in ("independence", "gaussian", "gumbel", "empirical")}
    for method, values in draws.items():
        assert values.shape == (36_000, 2), method
        assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all(), method

    fig = plt.figure(figsize=(190 / 25.4, HEIGHT))
    outer = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.12, 0.90],
        width_ratios=[1, 1],
        left=0.075,
        right=0.939,
        top=(EXTRA_HEIGHT + 0.925 * BASE_HEIGHT) / HEIGHT,
        bottom=(EXTRA_HEIGHT + 0.085 * BASE_HEIGHT) / HEIGHT,
        hspace=0.44,
        wspace=0.33,
    )
    source.draw_historical_density_panel(
        fig,
        outer[0, 0],
        train[["u_price", "u_stress"]].to_numpy(),
        fit["fits"]["gumbel"]["params"]["theta"],
    )
    axb = fig.add_subplot(outer[0, 1])
    source.draw_upper_tail_validation_curve(axb, valid[["u_price", "u_stress"]].to_numpy(), summary)
    for legend_text in axb.get_legend().get_texts():
        legend_text.set_fontsize(7.0)
    threshold = next(t for t in axb.texts if t.get_text() == "$q=0.95$")
    threshold.set_position((0.921, 0.04))
    threshold.set_fontsize(7.0)
    axb.set_ylim(0, 1.6)
    axb.set_yticks([0, 0.4, 0.8, 1.2, 1.6])
    axb.set_title(
        "Copula 上尾验证（355 日）"
        if language == "ZH"
        else "Copula upper-tail validation (355 days)",
        fontsize=7.8,
        weight="bold",
        pad=7,
    )
    before_c = len(fig.axes)
    source.draw_tail_density_row(fig, outer[1, :], draws, pd.DataFrame(), pd.DataFrame())
    c_axes = fig.axes[before_c:]
    for ax in c_axes[:4]:
        ax.xaxis.label.set_fontsize(7.0)
        ax.yaxis.label.set_fontsize(7.0)
        ax.title.set_fontsize(7.0)
    c_axes[-1].yaxis.label.set_fontsize(7.0)
    for ax in c_axes:
        for spine in ax.spines.values():
            if to_hex(spine.get_edgecolor()).lower() == "#aeb7be":
                spine.set_color(palette_evidence["colors"]["nonhero_frame"])
    localize(fig, language)
    if language == "ZH":
        c_axes[-1].set_yticklabels(["低", "高"])

        for ax, name in zip(c_axes[:4], ("独立抽样", "Gaussian", "Gumbel", "经验配对重抽")):
            ax.set_title(name, fontsize=7.0, pad=4)
    zh = language == "ZH"

    def words(en, cn):
        return cn if zh else en

    a = fig.axes[0]
    a.set_title(
        words("Historical dependence and Gumbel copula fit", "历史相依结构与 Gumbel Copula 拟合"),
        fontsize=8.6,
        pad=7,
        weight="bold",
    )
    a.set_xlabel(words("Normalised rank of price exposure", "价格暴露的归一化秩"), fontsize=8)
    a.set_ylabel(
        words("Normalised rank of system operating stress", "系统运行压力的归一化秩"), fontsize=8
    )
    a.tick_params(labelsize=7.5)
    inset = a.child_axes[0]
    from matplotlib.transforms import Bbox, TransformedBbox

    inset.set_axes_locator(
        lambda axes, renderer: TransformedBbox(
            Bbox.from_bounds(0.082, 0.098, 0.52, 0.52), a.transAxes - fig.transFigure
        )
    )
    inset.set_xticks([0.70, 0.85, 1.0])
    inset.set_yticks([0.70, 0.85, 1.0], ["", "0.85", "1.00"])
    inset.tick_params(labelsize=7, pad=0.8)
    inset.set_title(words("Upper-tail region", "上尾区域"), fontsize=7, loc="left", pad=1)
    for t in a.texts:
        if t.get_text() in ("Gumbel fit", "Gumbel 拟合") or "1,799" in t.get_text():
            t.set_fontsize(7.2)
        if t.get_text() == "a":
            t.set_position((-0.17, 1.025))
            t.set_fontsize(10)
    for t in axb.texts:
        if t.get_text() == "b":
            t.set_position((-0.13, 1.025))
            t.set_fontsize(10)
    axb.set_title(
        words("Upper-tail validation in 2024 (355 days)", "2024 年上尾验证（355 日）"),
        fontsize=8.6,
        weight="bold",
        pad=7,
    )
    axb.tick_params(labelsize=7.5)
    for t in axb.get_legend().get_texts():
        if t.get_text() in ("Validation data", "验证数据"):
            t.set_text(words("Validation sample", "验证样本"))
        t.set_fontsize(7.1)
    count = int((valid.min(axis=1) > 0.95).sum())
    n = len(valid)
    threshold.set_text(
        words(
            f"q = 0.95: {count}/{n} ({count / n:.3%})", f"q = 0.95：{count}/{n}（{count / n:.3%}）"
        )
    )
    for t in fig.texts:
        if "36,000" in t.get_text() or t.get_text() in (
            "Joint upper-tail distributions by sampling method",
            "四种抽样方法的联合上尾分布",
        ):
            t.set_text(
                words(
                    "Upper-tail draws from four sampling methods", "四种抽样方法生成的联合上尾样本"
                )
            )
            t.set_fontsize(8.8)
        elif t.get_text() == "c":
            t.set_fontsize(10)
    for ax, title in zip(
        c_axes[:4],
        (
            ("独立抽样", "Gaussian", "Gumbel", "经验配对重抽")
            if zh
            else ("Independent", "Gaussian", "Gumbel", "Empirical resampling")
        ),
    ):
        ax.set_xlabel("")
        ax.tick_params(labelsize=7.1)
        ax.set_xticks([0.75, 0.85, 1.0], ["0.75", "0.85", "1.00" if ax is c_axes[3] else ""])
        ax.set_title(title, fontsize=7.6, pad=4)
        ax.yaxis.label.set_size(7.6)
    c_axes[0].set_ylabel(words("Normalised stress rank", "系统运行压力的归一化秩"))
    fig.canvas.draw()
    pb = c_axes[0].get_position()
    fig.text(
        (pb.x0 + c_axes[3].get_position().x1) / 2,
        pb.y0 - 0.049,
        words("Normalised rank of price exposure", "价格暴露的归一化秩"),
        ha="center",
        va="top",
        fontsize=8,
    )
    cb = c_axes[-1]
    max_count = int(round(np.expm1(c_axes[0].images[0].get_clim()[1])))
    values = [v for v in [0, 5, 25, 100] if v < max_count * 0.65] + [max_count]
    cb.set_yticks(np.log1p(values), [str(v) for v in values])
    cb.tick_params(labelsize=7.0)
    cb.set_ylabel(words("Draws per bin", "每格抽样次数"), fontsize=7.6, labelpad=2)
    fig.canvas.draw()
    curves = pd.read_csv(DATA / "upper_tail_curves.csv", float_precision="round_trip")
    for i, k in enumerate(
        ("validation", "gumbel", "student_t", "gaussian", "clayton", "independence")
    ):
        assert np.array_equal(axb.lines[i].get_ydata(), 100 * curves[k].to_numpy()), k
    assert (
        axb.lines[0].get_drawstyle() == "steps-post"
        and to_hex(axb.lines[1].get_color()).upper() == "#D7191C"
    )
    for ax, v in zip(c_axes[:4], draws.values()):
        h = np.histogram2d(v[:, 0], v[:, 1], bins=27, range=[[0.75, 1], [0.75, 1]])[0]
        assert np.array_equal(ax.images[0].get_array(), np.log1p(h.T))
    assert len({tuple(ax.images[0].get_clim()) for ax in c_axes[:4]}) == 1
    return fig
