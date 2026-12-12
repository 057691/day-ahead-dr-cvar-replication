from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from scipy.signal import lfilter


def _hourly_split_label(timestamps):
    years = pd.to_datetime(timestamps).dt.year.to_numpy()
    labels = np.select(
        [(years >= 2019) & (years <= 2023), years == 2024, years == 2025],
        ["train", "valid", "test"],
        default="unused",
    )
    return pd.Series(labels, index=timestamps.index, name="split")


def _ar1_noise(n, std, rho, seed):
    rng = np.random.default_rng(seed)
    innovation_sd = std * np.sqrt(max(1.0 - rho**2, 0.0))
    return lfilter([1.0], [1.0, -rho], rng.normal(0.0, innovation_sd, n))


def _split_label_5min(index):
    years = pd.DatetimeIndex(index).tz_convert("America/New_York").year
    return pd.Series(np.where((years >= 2019) & (years <= 2023), "train", "unused"), index=index)


BASE_FLEXIBILITY = 0.05


COOLING_CENTER = 26.0


HEATING_CENTER = 8.0


TRANSITION_LOW = 12.0


TRANSITION_HIGH = 22.0


SIGMOID_K = 0.6


AR1_RHO = 0.3


NOISE_STD = 0.004


MIN_RATIO = 0.05


MAX_RATIO = 0.30


DYNAMIC_BASELINE_WINDOW_STEPS = 288  # 24h at 5-min resolution


DYNAMIC_BASELINE_QUANTILE = 0.20


HUMIDITY_COOLING_BONUS_MAX = 0.30


SOLAR_COOLING_BONUS_MAX = 0.20


PEAK_SCHEDULE_BONUS_MAX = 0.12


WEEKEND_SCHEDULE_PENALTY_MAX = 0.08


EPS = 1e-9


@dataclass(frozen=True)
class HourlyStressModel:
    feature_names_load: tuple[str, ...]
    feature_names_dmax: tuple[str, ...]
    coef_load: np.ndarray
    sigma_by_hour: np.ndarray
    coef_dmax: np.ndarray
    blend_weight: float
    dmax_cap: float
    train_obs_load: int
    train_obs_dmax: int


def _fit_dmax_calibration_stats_train_only(
    df: pd.DataFrame,
    requested_cap_mw: float | None,
) -> dict[str, Any]:
    split = _split_label_5min(df.index)
    train_mask = split == "train"
    if not bool(train_mask.any()):
        raise RuntimeError("D_max calibration requires non-empty 5-min train rows (2019–2023).")

    train = df.loc[train_mask].copy()
    load = np.maximum(pd.to_numeric(train["RT_Load"], errors="coerce").to_numpy(dtype=float), 1e-6)
    baseline = (
        pd.Series(load, index=train.index)
        .rolling(DYNAMIC_BASELINE_WINDOW_STEPS, min_periods=24)
        .quantile(DYNAMIC_BASELINE_QUANTILE)
        .ffill()
        .to_numpy(dtype=float)
    )
    responsive_headroom = np.maximum(load - baseline, 0.0)
    responsive_share = np.clip(responsive_headroom / load, 0.0, 1.0)
    t_eff = pd.to_numeric(train["T_eff"], errors="coerce").to_numpy(dtype=float)
    alpha = np.clip((t_eff - TRANSITION_LOW) / (TRANSITION_HIGH - TRANSITION_LOW), 0.0, 1.0)
    cool = _sigmoid(t_eff, COOLING_CENTER, SIGMOID_K)
    heat = _rev_sigmoid(t_eff, HEATING_CENTER, SIGMOID_K)

    humid_q05, humid_q95 = 0.0, 1.0
    humid = np.zeros_like(load)
    if "HumidIndex" in train.columns:
        humid_raw = pd.to_numeric(train["HumidIndex"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(humid_raw).any():
            humid_q05, humid_q95 = [float(x) for x in np.nanquantile(humid_raw, [0.05, 0.95])]
            humid = np.clip((humid_raw - humid_q05) / max(humid_q95 - humid_q05, 1e-6), 0.0, 1.0)

    solar_q05, solar_q95 = 0.0, 1.0
    solar = np.zeros_like(load)
    if "Solar_Proxy" in train.columns:
        solar_raw = pd.to_numeric(train["Solar_Proxy"], errors="coerce").to_numpy(dtype=float)
        if np.isfinite(solar_raw).any():
            solar_q05, solar_q95 = [float(x) for x in np.nanquantile(solar_raw, [0.05, 0.95])]
            solar = np.clip((solar_raw - solar_q05) / max(solar_q95 - solar_q05, 1e-6), 0.0, 1.0)

    cooling_mask = alpha >= 0.5
    humid_bonus = np.clip(
        max(_safe_corr(responsive_share, humid, cooling_mask), 0.0),
        0.0,
        HUMIDITY_COOLING_BONUS_MAX,
    )
    solar_bonus = np.clip(
        max(_safe_corr(responsive_share, solar, cooling_mask), 0.0),
        0.0,
        SOLAR_COOLING_BONUS_MAX,
    )

    if "Is_Peak_Hour" in train.columns:
        peak_flag = (
            pd.to_numeric(train["Is_Peak_Hour"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
    else:
        peak_flag = np.zeros_like(load)
    if "Is_Weekend" in train.columns:
        weekend_flag = (
            pd.to_numeric(train["Is_Weekend"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
    else:
        weekend_flag = np.zeros_like(load)

    peak_bonus = np.clip(
        max(
            np.nanmedian(responsive_share[peak_flag > 0.5])
            - np.nanmedian(responsive_share[peak_flag <= 0.5]),
            0.0,
        )
        if np.any(peak_flag > 0.5) and np.any(peak_flag <= 0.5)
        else 0.0,
        0.0,
        PEAK_SCHEDULE_BONUS_MAX,
    )
    weekend_penalty = np.clip(
        max(
            np.nanmedian(responsive_share[weekend_flag <= 0.5])
            - np.nanmedian(responsive_share[weekend_flag > 0.5]),
            0.0,
        )
        if np.any(weekend_flag > 0.5) and np.any(weekend_flag <= 0.5)
        else 0.0,
        0.0,
        WEEKEND_SCHEDULE_PENALTY_MAX,
    )
    schedule_factor = np.clip(
        1.0 + peak_bonus * peak_flag - weekend_penalty * weekend_flag,
        0.85,
        1.15,
    )
    cool_context = cool * (1.0 + humid_bonus * humid + solar_bonus * solar)
    thermal = np.clip(alpha * cool_context + (1.0 - alpha) * heat, 0.0, None)
    raw_score = responsive_share * thermal * schedule_factor
    raw_score_q05, raw_score_q95 = [float(x) for x in np.nanquantile(raw_score, [0.05, 0.95])]
    load_q95 = float(np.nanquantile(load, 0.95))
    cap_empirical = float(np.nanquantile(responsive_headroom, 0.995))
    cap_floor = float(np.nanquantile(load, 0.90) * MIN_RATIO)
    cap_source = (
        "external / cli"
        if (requested_cap_mw is not None and np.isfinite(requested_cap_mw) and requested_cap_mw > 0)
        else "train-only auto fallback"
    )
    resolved_cap_mw = (
        float(requested_cap_mw)
        if cap_source == "external / cli"
        else max(cap_empirical, cap_floor, 1.0)
    )

    return {
        "split_rule": "2019–2023 train / 2024 valid / 2025 test",
        "train_obs": int(train_mask.sum()),
        "cap_source": cap_source,
        "resolved_cap_mw": float(resolved_cap_mw),
        "cap_empirical_q995": float(cap_empirical),
        "cap_floor_from_load_q90": float(cap_floor),
        "humid_q05": float(humid_q05),
        "humid_q95": float(humid_q95),
        "solar_q05": float(solar_q05),
        "solar_q95": float(solar_q95),
        "humid_bonus": float(humid_bonus),
        "solar_bonus": float(solar_bonus),
        "peak_bonus": float(peak_bonus),
        "weekend_penalty": float(weekend_penalty),
        "raw_score_q05": float(raw_score_q05),
        "raw_score_q95": float(raw_score_q95),
        "load_q95": float(load_q95),
    }


def _hourly_load_design(out: pd.DataFrame) -> pd.DataFrame:
    design = pd.DataFrame(index=out.index)
    design["intercept"] = 1.0
    design["T_eff"] = pd.to_numeric(out["T_eff_hourly"], errors="coerce")
    design["T_eff_sq"] = design["T_eff"] ** 2
    design["Temperature"] = pd.to_numeric(out["Temperature_hourly"], errors="coerce")
    design["Temperature_sq"] = design["Temperature"] ** 2
    design["Is_Peak_Hour"] = pd.to_numeric(out["Is_Peak_Hour"], errors="coerce").fillna(0.0)
    design["Is_Weekend"] = pd.to_numeric(out["Is_Weekend"], errors="coerce").fillna(0.0)
    design["Hour_Sin"] = pd.to_numeric(out["Hour_Sin"], errors="coerce")
    design["Hour_Cos"] = pd.to_numeric(out["Hour_Cos"], errors="coerce")
    design["Month_Sin"] = pd.to_numeric(out["Month_Sin"], errors="coerce")
    design["Month_Cos"] = pd.to_numeric(out["Month_Cos"], errors="coerce")
    for col in ("Solar_Proxy_hourly", "HumidIndex_hourly"):
        if col in out.columns:
            design[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0)
    return design


def _hourly_dmax_design(out: pd.DataFrame, load_design: pd.DataFrame) -> pd.DataFrame:
    design_dmax = pd.DataFrame(index=out.index)
    design_dmax["intercept"] = 1.0
    design_dmax["stress_hourly"] = pd.to_numeric(out["stress_hourly"], errors="coerce")
    design_dmax["T_eff"] = load_design["T_eff"]
    design_dmax["T_eff_sq"] = load_design["T_eff_sq"]
    design_dmax["Is_Peak_Hour"] = load_design["Is_Peak_Hour"]
    design_dmax["Is_Weekend"] = load_design["Is_Weekend"]
    if "Solar_Proxy_hourly" in load_design.columns:
        design_dmax["Solar_Proxy_hourly"] = load_design["Solar_Proxy_hourly"]
    if "HumidIndex_hourly" in load_design.columns:
        design_dmax["HumidIndex_hourly"] = load_design["HumidIndex_hourly"]
    return design_dmax


def fit_hourly_stress_model(hourly_df: pd.DataFrame, split_col: str = "split") -> HourlyStressModel:
    out = hourly_df.copy()
    if split_col not in out.columns:
        out[split_col] = _hourly_split_label(out["operating_timestamp"])
    train_mask = out[split_col] == "train"
    if not train_mask.any():
        raise RuntimeError("Hourly stress model requires a non-empty train split.")

    load_design = _hourly_load_design(out)
    y_load = pd.to_numeric(out["RT_Load_hourly"], errors="coerce")
    reg_load = pd.concat([y_load.rename("y"), load_design], axis=1).loc[train_mask].dropna()
    if reg_load.empty:
        raise RuntimeError("Hourly stress model has no valid train rows for load baseline fitting.")
    coef_load, *_ = np.linalg.lstsq(
        reg_load.drop(columns="y").to_numpy(dtype=float),
        reg_load["y"].to_numpy(dtype=float),
        rcond=None,
    )

    load_rows = out.loc[reg_load.index, ["operating_timestamp"]].copy()
    load_rows["resid"] = (
        reg_load["y"].to_numpy(dtype=float)
        - reg_load.drop(columns="y").to_numpy(dtype=float) @ coef_load
    )
    load_rows["hour_local"] = pd.to_datetime(load_rows["operating_timestamp"]).dt.hour
    sigma_global = float(np.nan_to_num(load_rows["resid"].std(ddof=0), nan=1.0))
    sigma_global = max(sigma_global, 1.0)
    sigma_by_hour = np.full(24, sigma_global, dtype=float)
    for hour, chunk in load_rows.groupby("hour_local"):
        hour_sigma = float(np.nan_to_num(chunk["resid"].std(ddof=0), nan=sigma_global))
        sigma_by_hour[int(hour)] = max(hour_sigma, 1.0)

    full_baseline = load_design.to_numpy(dtype=float) @ coef_load
    out["load_baseline_hourly"] = full_baseline
    out["load_resid_hourly"] = (
        pd.to_numeric(out["RT_Load_hourly"], errors="coerce") - out["load_baseline_hourly"]
    )
    local_hours = pd.to_datetime(out["operating_timestamp"]).dt.hour.to_numpy(dtype=int)
    out["z_load_tightness_hourly"] = (
        out["load_resid_hourly"] / sigma_by_hour[np.clip(local_hours, 0, 23)]
    )
    out["stress_hourly"] = np.maximum(
        pd.to_numeric(out["z_load_tightness_hourly"], errors="coerce"), 0.0
    )

    dmax_design = _hourly_dmax_design(out, load_design)
    y_dmax = pd.to_numeric(out["D_max_hourly_raw_q10"], errors="coerce")
    reg_dmax = pd.concat([y_dmax.rename("y"), dmax_design], axis=1).loc[train_mask].dropna()
    if reg_dmax.empty:
        raise RuntimeError("Hourly stress model has no valid train rows for D_max smoothing.")
    coef_dmax, *_ = np.linalg.lstsq(
        reg_dmax.drop(columns="y").to_numpy(dtype=float),
        reg_dmax["y"].to_numpy(dtype=float),
        rcond=None,
    )
    raw_anchor_train = reg_dmax["y"].to_numpy(dtype=float)
    dmax_fitted_train = reg_dmax.drop(columns="y").to_numpy(dtype=float) @ coef_dmax
    raw_std = float(np.std(raw_anchor_train))
    fit_std = float(np.std(dmax_fitted_train))
    if raw_std > EPS and fit_std > EPS:
        corr = float(np.corrcoef(raw_anchor_train, dmax_fitted_train)[0, 1])
        blend_weight = float(np.clip(corr * corr, 0.35, 0.65))
    else:
        blend_weight = 0.50
    dmax_cap = float(np.nanquantile(raw_anchor_train, 0.995))

    return HourlyStressModel(
        feature_names_load=tuple(load_design.columns.tolist()),
        feature_names_dmax=tuple(dmax_design.columns.tolist()),
        coef_load=np.asarray(coef_load, dtype=float),
        sigma_by_hour=np.asarray(sigma_by_hour, dtype=float),
        coef_dmax=np.asarray(coef_dmax, dtype=float),
        blend_weight=blend_weight,
        dmax_cap=max(dmax_cap, 0.0),
        train_obs_load=int(len(reg_load)),
        train_obs_dmax=int(len(reg_dmax)),
    )


def apply_hourly_stress_model(hourly_df: pd.DataFrame, model: HourlyStressModel) -> pd.DataFrame:
    out = hourly_df.copy()
    load_design = _hourly_load_design(out).loc[:, list(model.feature_names_load)]
    out["load_baseline_hourly"] = load_design.to_numpy(dtype=float) @ model.coef_load
    out["load_resid_hourly"] = (
        pd.to_numeric(out["RT_Load_hourly"], errors="coerce") - out["load_baseline_hourly"]
    )
    local_hours = pd.to_datetime(out["operating_timestamp"]).dt.hour.to_numpy(dtype=int)
    hour_sigma = model.sigma_by_hour[np.clip(local_hours, 0, 23)]
    out["z_load_tightness_hourly"] = out["load_resid_hourly"] / np.maximum(hour_sigma, 1.0)
    out["stress_hourly"] = np.maximum(
        pd.to_numeric(out["z_load_tightness_hourly"], errors="coerce"), 0.0
    )
    out["stress_pit_ready_raw"] = out["z_load_tightness_hourly"]

    dmax_design = _hourly_dmax_design(out, load_design).loc[:, list(model.feature_names_dmax)]
    dmax_fitted = dmax_design.to_numpy(dtype=float) @ model.coef_dmax
    raw_anchor = pd.to_numeric(out["D_max_hourly_raw_q10"], errors="coerce").to_numpy(dtype=float)
    out["D_max_hourly_blend_weight"] = model.blend_weight
    out["D_max_hourly_mainline"] = np.clip(
        (1.0 - model.blend_weight) * raw_anchor + model.blend_weight * dmax_fitted,
        0.0,
        max(model.dmax_cap, 0.0),
    )
    out["D_max_hourly"] = out["D_max_hourly_mainline"]
    return out


def _sigmoid(x, c, k):
    return 1.0 / (1.0 + np.exp(-k * (x - c)))


def _rev_sigmoid(x, c, k):
    return 1.0 / (1.0 + np.exp(k * (x - c)))


def _safe_corr(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is None:
        mask = np.ones(len(x), dtype=bool)
    mask = mask & np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 24:
        return 0.0
    x_m = x[mask]
    y_m = y[mask]
    if np.nanstd(x_m) < 1e-8 or np.nanstd(y_m) < 1e-8:
        return 0.0
    return float(np.corrcoef(x_m, y_m)[0, 1])


def _compute_dmax_single(
    df: pd.DataFrame, max_enrolled_mw: float, seed: int, calibration_stats: dict[str, Any]
) -> pd.Series:
    """Five-minute response capacity in MW."""
    load = np.maximum(pd.to_numeric(df["RT_Load"], errors="coerce").to_numpy(dtype=float), 1e-6)
    t_eff = pd.to_numeric(df["T_eff"], errors="coerce").to_numpy(dtype=float)

    # The lower quantile estimates inflexible load.
    baseline = (
        pd.Series(load, index=df.index)
        .rolling(DYNAMIC_BASELINE_WINDOW_STEPS, min_periods=24)
        .quantile(DYNAMIC_BASELINE_QUANTILE)
        .ffill()
        .to_numpy(dtype=float)
    )
    responsive_headroom = np.maximum(load - baseline, 0.0)
    responsive_share = np.clip(responsive_headroom / load, 0.0, 1.0)

    alpha = np.clip((t_eff - TRANSITION_LOW) / (TRANSITION_HIGH - TRANSITION_LOW), 0.0, 1.0)
    cool = _sigmoid(t_eff, COOLING_CENTER, SIGMOID_K)
    heat = _rev_sigmoid(t_eff, HEATING_CENTER, SIGMOID_K)

    humid = np.zeros_like(load)
    if "HumidIndex" in df.columns:
        h = pd.to_numeric(df["HumidIndex"], errors="coerce").to_numpy(dtype=float)
        h_q05 = float(calibration_stats.get("humid_q05", 0.0))
        h_q95 = float(calibration_stats.get("humid_q95", 1.0))
        humid = np.clip((h - h_q05) / max(h_q95 - h_q05, 1e-6), 0.0, 1.0)

    solar = np.zeros_like(load)
    if "Solar_Proxy" in df.columns:
        s = pd.to_numeric(df["Solar_Proxy"], errors="coerce").to_numpy(dtype=float)
        s_q05 = float(calibration_stats.get("solar_q05", 0.0))
        s_q95 = float(calibration_stats.get("solar_q95", 1.0))
        solar = np.clip((s - s_q05) / max(s_q95 - s_q05, 1e-6), 0.0, 1.0)

    humid_bonus = np.clip(
        float(calibration_stats.get("humid_bonus", 0.0)), 0.0, HUMIDITY_COOLING_BONUS_MAX
    )
    solar_bonus = np.clip(
        float(calibration_stats.get("solar_bonus", 0.0)), 0.0, SOLAR_COOLING_BONUS_MAX
    )
    cool_context = cool * (1.0 + humid_bonus * humid + solar_bonus * solar)
    thermal = np.clip(alpha * cool_context + (1.0 - alpha) * heat, 0.0, None)

    if "Is_Peak_Hour" in df.columns:
        peak_flag = (
            pd.to_numeric(df["Is_Peak_Hour"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
    else:
        peak_flag = np.zeros_like(load)
    if "Is_Weekend" in df.columns:
        weekend_flag = (
            pd.to_numeric(df["Is_Weekend"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        )
    else:
        weekend_flag = np.zeros_like(load)
    peak_bonus = np.clip(
        float(calibration_stats.get("peak_bonus", 0.0)), 0.0, PEAK_SCHEDULE_BONUS_MAX
    )
    weekend_penalty = np.clip(
        float(calibration_stats.get("weekend_penalty", 0.0)), 0.0, WEEKEND_SCHEDULE_PENALTY_MAX
    )
    schedule_factor = np.clip(
        1.0 + peak_bonus * peak_flag - weekend_penalty * weekend_flag,
        0.85,
        1.15,
    )

    raw_score = responsive_share * thermal * schedule_factor
    score_q05 = float(calibration_stats.get("raw_score_q05", 0.0))
    score_q95 = float(calibration_stats.get("raw_score_q95", 1.0))
    score_scaled = np.clip((raw_score - score_q05) / max(score_q95 - score_q05, 1e-6), 0.0, 1.0)

    load_q95 = float(calibration_stats.get("load_q95", np.nan))
    if not np.isfinite(load_q95) or load_q95 <= 0:
        raise RuntimeError("Train-only D_max calibration missing valid load_q95.")
    cap_ratio_ref = np.clip(max_enrolled_mw / max(load_q95, 1e-6), MIN_RATIO, MAX_RATIO)
    base_ratio_eff = np.clip(min(BASE_FLEXIBILITY, 0.5 * cap_ratio_ref), MIN_RATIO, cap_ratio_ref)
    thermal_amp_eff = np.clip(cap_ratio_ref - base_ratio_eff, 0.03, MAX_RATIO - base_ratio_eff)

    ratio = np.clip(
        base_ratio_eff
        + thermal_amp_eff * score_scaled
        + _ar1_noise(len(load), NOISE_STD, AR1_RHO, seed=seed),
        MIN_RATIO,
        MAX_RATIO,
    )
    dmax = np.minimum(ratio * load, max_enrolled_mw)
    return pd.Series(dmax, index=df.index, name=f"D_max_seed{seed}")
