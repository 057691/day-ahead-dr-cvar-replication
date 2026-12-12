from __future__ import annotations

import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from types import FunctionType
from . import calendar as dc
from . import capacity

ORIGINAL_DATE = Path(capacity.__file__)
# Model ID stored in the original experiment metadata.
ORIGINAL_DATE_SHA = "0b9b1be4d3a8da10256576f2bab1b75a259cec192e8905d45c954668594582a6"
GRID_START = pd.Timestamp("2019-01-01T00:00Z")
GRID_END = pd.Timestamp("2026-01-01T05:00Z")
OBS_FIELDS = ["RT_Load", "RT_LMP", "DA_LMP", "Temperature", "RelHumidity"]
PROXY_VERSION = "train-only-public-proxy-v1"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(values):
    a = np.ascontiguousarray(values, dtype="<f8")
    return hashlib.sha256(a.tobytes()).hexdigest()


def frame_hash(frame):
    return hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    ).hexdigest()


def stable_seed(payload):
    import json

    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def proxy_world(zone="N.Y.C."):
    grid = pd.date_range(GRID_START, GRID_END, freq="5min", inclusive="left")
    payload = {"namespace": "proxy-world-v1|zone", "base_seed": 20261101, "zone": zone}
    rng = np.random.Generator(np.random.PCG64(stable_seed(payload)))
    innovations = rng.normal(0.0, 0.004 * np.sqrt(1 - 0.3**2), len(grid))
    noise = lfilter([1.0], [1.0, -0.3], innovations)
    return {
        "index": grid,
        "innovations": innovations,
        "noise": noise,
        "metadata": {
            **payload,
            "derived_seed": stable_seed(payload),
            "rng": "PCG64",
            "numpy_version": np.__version__,
            "grid_start": GRID_START.isoformat(),
            "grid_end_exclusive": GRID_END.isoformat(),
            "initial_state": 0.0,
            "rho": 0.3,
            "stationary_std": 0.004,
            "innovations_hash": array_hash(innovations),
            "noise_hash": array_hash(noise),
        },
    }


def _local_train(index):
    years = index.tz_convert(dc.TIMEZONE).year
    return (years >= 2019) & (years <= 2023)


def _source_functions(path=ORIGINAL_DATE):
    """Isolate coefficients for each model variant."""
    if Path(path).resolve() != ORIGINAL_DATE.resolve():
        raise ValueError("expected the packaged capacity model")
    namespace = dict(vars(capacity))
    for name, value in vars(capacity).items():
        if isinstance(value, FunctionType) and value.__module__ == capacity.__name__:
            bound = FunctionType(
                value.__code__, namespace, name, value.__defaults__, value.__closure__
            )
            bound.__kwdefaults__ = value.__kwdefaults__
            namespace[name] = bound
    return namespace


def load_observations(path):
    frame = pd.read_csv(path, usecols=["Timestamp_UTC", *OBS_FIELDS])
    stamps = pd.to_datetime(frame.pop("Timestamp_UTC"), utc=True, errors="raise")
    frame.index = pd.DatetimeIndex(stamps, name="Timestamp_UTC")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError("observation timestamps must be unique and sorted")
    if np.any((frame.index.as_unit("ns").asi8 - GRID_START.value) % pd.Timedelta(minutes=5).value):
        raise ValueError("observations must lie on the UTC five-minute grid")
    return frame.astype(float)


def features(observed):
    if observed.empty or observed.index.tz is None:
        raise ValueError("timezone-aware nonempty observations required")
    grid = pd.date_range(observed.index.min(), observed.index.max(), freq="5min")
    out = observed.reindex(grid).copy()
    local = out.index.tz_convert(dc.TIMEZONE)
    hour, month = local.hour.to_numpy(), local.month.to_numpy()
    out["Is_Weekend"] = (local.weekday >= 5).astype(int)
    out["Is_Peak_Hour"] = np.where(
        (month >= 5) & (month <= 10), (hour >= 13) & (hour <= 20), (hour >= 16) & (hour <= 21)
    ).astype(int)
    out["Solar_Proxy"] = np.maximum(-np.cos(2 * np.pi * hour / 24), 0.0)
    T = out["Temperature"]
    out["Temp_RollMean_4h"] = T.rolling(48, min_periods=1).mean()
    out["T_eff"] = 0.7 * T + 0.3 * out["Temp_RollMean_4h"]
    H = out["RelHumidity"].clip(0, 100) / 100
    out["HumidIndex"] = T + 0.5555 * (H * 6.105 * np.exp(17.27 * T / (237.7 + T)) - 10)
    return out


def _raw_proxy(feature_frame, calibration, world, ns):
    indices = world["index"].get_indexer(feature_frame.index)
    if np.any(indices < 0):
        raise ValueError("proxy observations outside frozen world grid")
    noise = world["noise"][indices]
    ns["_ar1_noise"] = (
        lambda n, std, rho, seed: noise.copy()
        if n == len(noise)
        else (_ for _ in ()).throw(ValueError("noise index mismatch"))
    )
    raw = ns["_compute_dmax_single"](
        feature_frame, calibration["resolved_cap_mw"], 20261101, calibration
    )
    # Mask invalid loads even when the numerical floor yields a finite value.
    valid = np.isfinite(feature_frame[OBS_FIELDS]).all(axis=1) & (feature_frame["RT_Load"] > 0)
    return raw.where(valid)


def hourly_from_features(frame, raw):
    h = pd.DataFrame(index=frame.resample("h").size().index)
    spread = frame["RT_LMP"] - frame["DA_LMP"]
    h["spread_hourly"] = spread.resample("h").mean()
    h["spread_pos_hourly"] = spread.clip(lower=0).resample("h").mean()
    h["valid_5min_points"] = spread.resample("h").count()
    h["proxy_valid_5min_points"] = raw.resample("h").count()
    for source in ("RT_Load", "Temperature", "T_eff", "Solar_Proxy", "HumidIndex"):
        h[source + "_hourly"] = frame[source].resample("h").mean()
    h["D_max_hourly_raw_q10"] = raw.resample("h").quantile(0.1)
    local = h.index.tz_convert(dc.TIMEZONE)
    h["operating_timestamp"] = local
    h["day"] = local.strftime("%Y-%m-%d")
    h["HB"] = local.hour
    h["hour_in_day"] = local.hour + 1
    h["Is_Peak_Hour"] = frame["Is_Peak_Hour"].resample("h").max()
    h["Is_Weekend"] = (local.weekday >= 5).astype(int)
    h["Hour_Sin"], h["Hour_Cos"] = np.sin(2 * np.pi * local.hour / 24), np.cos(
        2 * np.pi * local.hour / 24
    )
    h["Month_Sin"], h["Month_Cos"] = np.sin(2 * np.pi * (local.month - 1) / 12), np.cos(
        2 * np.pi * (local.month - 1) / 12
    )
    h["split"] = np.where(
        _local_train(h.index), "train", np.where(local.year == 2024, "valid", "test")
    )
    # A valid hour requires all 12 readings.
    h.loc[h["proxy_valid_5min_points"] < 12, "D_max_hourly_raw_q10"] = np.nan
    h.index.name = "Timestamp_UTC"
    return h


def _ols_diagnostics(X, y, coef):
    X, y = np.asarray(X, float), np.asarray(y, float)
    valid = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[valid], y[valid]
    scales = X.std(axis=0)
    nonconstant = scales > 0
    normalized = (X[:, nonconstant] - X[:, nonconstant].mean(axis=0)) / scales[nonconstant]
    matrix = np.column_stack([np.ones(len(X)), normalized])
    singular = np.linalg.svd(matrix, compute_uv=False)
    threshold = singular.max() * max(matrix.shape) * np.finfo(float).eps
    positive = singular[singular > threshold]
    errors = y - X @ coef
    correlation = np.corrcoef(normalized.T) if normalized.shape[1] > 1 else np.zeros((1, 1))
    pairs = np.argwhere(np.triu(np.abs(correlation) >= 0.95, k=1)).tolist()
    return {
        "n": len(y),
        "rank": int(np.linalg.matrix_rank(matrix)),
        "columns": matrix.shape[1],
        "scaled_nonzero_condition_number": float(positive.max() / positive.min()),
        "zero_variance_columns": np.flatnonzero(~nonconstant).tolist(),
        "high_correlation_pairs_in_nonconstant_columns": pairs,
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "residual_lag1": float(np.corrcoef(errors[:-1], errors[1:])[0, 1]),
    }


def _model_dict(model):
    return {
        name: value.tolist()
        if isinstance(value, np.ndarray)
        else list(value)
        if isinstance(value, tuple)
        else value
        for name, value in vars(model).items()
    }


def fit_training_pipeline(
    observed, world, *, original_code=ORIGINAL_DATE, fit_allowance_seconds=3600
):
    started = time.perf_counter()
    if not np.isfinite(fit_allowance_seconds) or fit_allowance_seconds <= 0:
        raise ValueError("fit_allowance_seconds must be positive")
    training = observed.loc[_local_train(observed.index), OBS_FIELDS].copy()
    if training.empty:
        raise ValueError("no local-calendar training observations")
    ns = _source_functions(original_code)
    feats = features(training)
    calibration = ns["_fit_dmax_calibration_stats_train_only"](feats, None)
    raw = _raw_proxy(feats, calibration, world, ns)
    hourly = hourly_from_features(feats, raw)
    fit_rows = hourly.loc[
        (hourly["valid_5min_points"] == 12) & (hourly["proxy_valid_5min_points"] == 12)
    ].copy()
    needed = [
        "RT_Load_hourly",
        "Temperature_hourly",
        "T_eff_hourly",
        "D_max_hourly_raw_q10",
        "Solar_Proxy_hourly",
        "HumidIndex_hourly",
    ]
    fit_rows = fit_rows.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    model = ns["fit_hourly_stress_model"](fit_rows)
    hourly = ns["apply_hourly_stress_model"](hourly, model)
    frame = hourly.reset_index()
    quality, accepted = [], []
    groups = dict(tuple(frame.groupby("day", sort=True)))
    for day in pd.date_range("2019-01-01", "2023-12-31", freq="D").strftime("%Y-%m-%d"):
        chunk = groups.get(day, frame.iloc[:0])
        check = dc.validate_hourly_day(chunk, day)
        quality.append(check)
        if check["accepted"]:
            accepted.append(chunk)
    if not accepted:
        raise ValueError("no complete training donor days")
    library = pd.concat(accepted, ignore_index=True)
    stamps = pd.DatetimeIndex(library["Timestamp_UTC"]).tz_convert(dc.TIMEZONE)
    library["season"] = [dc.season_of(m) for m in stamps.month]
    library["daytype"] = np.where(stamps.weekday >= 5, "weekend", "weekday")
    spread = library["spread_hourly"].to_numpy(float)
    median = float(np.median(spread))
    scales = {
        field: {"mean": float(library[field].mean()), "std": float(library[field].std(ddof=0))}
        for field in ("spread_pos_hourly", "stress_hourly", "D_max_hourly")
    }
    ready = dc.artifact_ready(training.index.max() + pd.Timedelta(minutes=5), fit_allowance_seconds)
    metadata = {
        "schema": "reconstructed_training_pipeline_v1",
        "proxy_version": PROXY_VERSION,
        "sample_kind": "reconstructed_train_only_proxy",
        "purpose": "replication",
        "source_function_sha256": ORIGINAL_DATE_SHA,
        "training_observation_hash": frame_hash(training),
        "training_content_hash": frame_hash(library[list(dc.CORE_FIELDS)]),
        "training_days": int(library["day"].nunique()),
        "training_rows": len(library),
        "training_ready_at": ready.isoformat(),
        "fit_compute_allowance_seconds": fit_allowance_seconds,
        "availability_basis": "model_assumption",
        "published_at_utc": None,
        "train_interval_end_utc": (training.index.max() + pd.Timedelta(minutes=5)).isoformat(),
        "calibration": calibration,
        "hourly_model": _model_dict(model),
        "energy_score_scales": scales,
        "spread_median": median,
        "spread_raw_MAD": float(np.median(np.abs(spread - median))),
        "world": world["metadata"],
        "new_fill": "none",
        "upstream_filled_counts": "unknown",
        "solar_proxy": "positive_part_of_negative_hourly_cosine",
    }
    metadata["artifact_id"] = dc.hash_payload(metadata)
    fitted = ns["apply_hourly_stress_model"](fit_rows, model)
    load_design = ns["_hourly_load_design"](fitted)
    dmax_design = ns["_hourly_dmax_design"](fitted, load_design)
    diagnostics = {
        "load": _ols_diagnostics(load_design, fitted["RT_Load_hourly"], model.coef_load),
        "proxy_smoothing_internal": _ols_diagnostics(
            dmax_design, fitted["D_max_hourly_raw_q10"], model.coef_dmax
        ),
    }
    elapsed = time.perf_counter() - started
    if elapsed > fit_allowance_seconds:
        raise RuntimeError("Fitting exceeded fit_allowance_seconds")
    return {
        "metadata": metadata,
        "library": library,
        "quality_checks": quality,
        "model": model,
        "diagnostics": diagnostics,
        "elapsed_seconds": elapsed,
    }


def common_resource(snapshot, target_day, **kwargs):
    result = dc.resource_for_day(snapshot, target_day, **kwargs)
    result.update(U_mw=result["U"], E_mwh=result["E"], peak_flag=result["b"], delta_t_h=[1.0] * 24)
    result["resource_hash"] = dc.hash_payload(
        {k: v for k, v in result.items() if k != "resource_hash"}
    )
    return result


def evaluation_for_day(observed, snapshot, world, target_day, *, original_code=ORIGINAL_DATE):
    """Operating-day data for replay only."""
    hours = dc.day_hours(target_day)
    if len(hours) != 24:
        raise ValueError("non_24h_local_day")
    end = hours[-1] + pd.Timedelta(hours=1)
    history = observed.loc[
        (observed.index < end) & (observed.index >= hours[0] - pd.Timedelta(days=2))
    ]
    ns = _source_functions(original_code)
    feats = features(history)
    raw = _raw_proxy(feats, snapshot["metadata"]["calibration"], world, ns)
    hourly = ns["apply_hourly_stress_model"](hourly_from_features(feats, raw), snapshot["model"])
    selected = hourly.reindex(hours).reset_index(names="Timestamp_UTC")
    quality = dc.validate_hourly_day(selected, target_day)
    return {
        "frame": selected,
        "quality": quality,
        "evaluation_only": True,
        "proxy_version": PROXY_VERSION,
        "world_hash": world["metadata"]["noise_hash"],
    }
