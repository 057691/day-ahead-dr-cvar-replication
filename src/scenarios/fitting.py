from __future__ import annotations
from dataclasses import replace
from pathlib import Path
from types import FunctionType
import numpy as np
import pandas as pd
from . import calendar as dc, training as dp, generation as sp


def _clone(function, **bindings):
    namespace = {**function.__globals__, **bindings}
    result = FunctionType(
        function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__
    )
    result.__kwdefaults__ = dict(function.__kwdefaults__ or {})
    return result


def proxy_spec(
    *,
    baseline_quantile=0.20,
    ratio_scale=1.0,
    blend_weight=None,
    ols_variant=None,
    load_model_spec=None,
    response_smoother_spec=None,
    cap_quantile=0.995,
):
    """ols_variant sets both OLS designs."""
    if ols_variant not in (None, "full", "simplified"):
        raise ValueError("ols_variant must be full or simplified")
    designs = (load_model_spec, response_smoother_spec)
    if any(v not in (None, "full", "simplified") for v in designs):
        raise ValueError("invalid independent OLS design")
    if ols_variant is not None and any(v is not None and v != ols_variant for v in designs):
        raise ValueError("ols_variant conflicts with the load or response model")
    load_model_spec = load_model_spec or ols_variant or "full"
    response_smoother_spec = response_smoother_spec or ols_variant or "full"
    if (
        not np.isfinite(baseline_quantile)
        or not 0 < baseline_quantile < 1
        or not np.isfinite(ratio_scale)
        or ratio_scale <= 0
        or 0.30 * ratio_scale > 1
        or (
            blend_weight is not None
            and (not np.isfinite(blend_weight) or not 0 <= blend_weight <= 1)
        )
        or not np.isfinite(cap_quantile)
        or not 0 < cap_quantile <= 1
    ):
        raise ValueError("invalid proxy parameters")
    spec = {
        "baseline_quantile": float(baseline_quantile),
        "ratio_scale": float(ratio_scale),
        "blend_weight": None if blend_weight is None else float(blend_weight),
        "ols_variant": load_model_spec if load_model_spec == response_smoother_spec else None,
        "load_model_spec": load_model_spec,
        "response_smoother_spec": response_smoother_spec,
    }
    if cap_quantile != 0.995:
        spec["cap_quantile"] = float(cap_quantile)
    return spec


def _variant_loader(spec, fit_evidence=None):
    spec = proxy_spec(**spec)

    def load(path):
        ns = dp._source_functions(path)
        ns["DYNAMIC_BASELINE_QUANTILE"] = spec["baseline_quantile"]
        ns["MIN_RATIO"], ns["MAX_RATIO"] = 0.05 * spec["ratio_scale"], 0.30 * spec["ratio_scale"]
        if spec["load_model_spec"] == "simplified":
            original_load = ns["_hourly_load_design"]
            ns["_hourly_load_design"] = lambda frame: original_load(frame).drop(
                columns=["Temperature", "Temperature_sq"]
            )
        if spec["response_smoother_spec"] == "simplified":
            original_dmax = ns["_hourly_dmax_design"]
            ns["_hourly_dmax_design"] = lambda frame, load: original_dmax(frame, load).drop(
                columns=["T_eff_sq"]
            )
        original_fit = ns["fit_hourly_stress_model"]

        def fit(frame):
            model = original_fit(frame)
            if spec["blend_weight"] is not None:
                model = replace(model, blend_weight=spec["blend_weight"])
            if "cap_quantile" in spec:
                fitted = ns["apply_hourly_stress_model"](frame, model)
                load = ns["_hourly_load_design"](fitted)
                design = ns["_hourly_dmax_design"](fitted, load)
                reg = pd.concat([frame["D_max_hourly_raw_q10"].rename("y"), design], axis=1)
                rows = reg.loc[frame["split"] == "train"].dropna()
                if len(rows) != model.train_obs_dmax:
                    raise ValueError(
                        "cap calibration rows differ from the fitted smoother population"
                    )
                model = replace(
                    model, dmax_cap=max(0.0, float(np.quantile(rows["y"], spec["cap_quantile"])))
                )
            return model

        def recorded_fit(frame):
            model = fit(frame)
            if fit_evidence is not None:
                fitted = ns["apply_hourly_stress_model"](frame, model)
                load = ns["_hourly_load_design"](fitted)
                smoother = ns["_hourly_dmax_design"](fitted, load)
                records = {}
                rows = fitted.reset_index()
                for name, matrix, target, coef, n in (
                    ("load", load, "RT_Load_hourly", model.coef_load, model.train_obs_load),
                    (
                        "proxy_smoothing_internal",
                        smoother,
                        "D_max_hourly_raw_q10",
                        model.coef_dmax,
                        model.train_obs_dmax,
                    ),
                ):
                    reg = (
                        pd.concat([fitted[target].rename("y"), matrix], axis=1)
                        .loc[fitted["split"] == "train"]
                        .dropna()
                    )
                    if len(reg) != n or not np.isfinite(reg.to_numpy(float)).all():
                        raise ValueError(
                            "recorded OLS population differs from the actual finite fit rows"
                        )
                    mask = fitted.index.isin(reg.index)
                    rows["fit_" + name] = mask
                    records[name] = {
                        "n": len(reg),
                        "columns": list(matrix.columns),
                        "dtypes": {c: str(matrix[c].dtype) for c in matrix},
                        "timestamps_sha256": dc.hash_payload([t.isoformat() for t in reg.index]),
                        "X_sha256": dp.array_hash(reg.drop(columns="y").to_numpy(float)),
                        "y_sha256": dp.array_hash(reg["y"].to_numpy(float)),
                        "coef_sha256": dp.array_hash(coef),
                    }
                fit_evidence.update(
                    rows=rows,
                    manifest={
                        "schema": "ols-fit-population-v1",
                        "population": "actual_pre_donor_filter_OLS_fit_rows",
                        "models": records,
                        "blend_zero_removes_output_contribution_not_fit": spec["blend_weight"] == 0,
                    },
                )
            return model

        ns["fit_hourly_stress_model"] = recorded_fit
        return ns

    return load


def fit_proxy_variant(
    observed,
    world,
    *,
    spec,
    original_date_code=dp.ORIGINAL_DATE,
    original_copula_code=sp.ORIGINAL_COPULA,
    fit_allowance_seconds=3600,
):
    spec = proxy_spec(**spec)
    evidence = {}
    fit = _clone(dp.fit_training_pipeline, _source_functions=_variant_loader(spec, evidence))
    snapshot = fit(
        observed,
        world,
        original_code=original_date_code,
        fit_allowance_seconds=fit_allowance_seconds,
    )
    snapshot["fit_rows"] = evidence["rows"]
    snapshot["metadata"]["ols_fit_population"] = evidence["manifest"]
    snapshot["metadata"]["proxy_configuration"] = spec
    snapshot["metadata"]["proxy_world_id"] = dc.hash_payload(
        {
            "proxy_configuration": spec,
            "world_noise_hash": world["metadata"]["noise_hash"],
            "source": dp.ORIGINAL_DATE_SHA,
        }
    )
    snapshot["metadata"]["artifact_id"] = dc.hash_payload(
        {k: v for k, v in snapshot["metadata"].items() if k != "artifact_id"}
    )
    scenario = sp.fit_scenario_model(snapshot, original_code=original_copula_code)
    return {
        "snapshot": snapshot,
        "scenario": scenario,
        "world": world,
        "proxy_spec": spec,
        "original_date_code": Path(original_date_code),
        "original_copula_code": Path(original_copula_code),
    }
