from __future__ import annotations

import copy
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from . import calendar as dc
from . import copula
from .training import array_hash, stable_seed

ORIGINAL_COPULA = Path(copula.__file__)
ORIGINAL_COPULA_SHA = "23d3f0656dffc7e6a814431e8553a8ed4e54b5785486d2478cc87c2075fc6e63"
FAMILIES = ("independence", "gaussian", "student_t", "clayton", "gumbel")


def _functions(path=ORIGINAL_COPULA):
    if Path(path).resolve() != ORIGINAL_COPULA.resolve():
        raise ValueError("expected the packaged copula functions")
    return vars(copula)


def fit_scenario_model(snapshot, *, original_code=ORIGINAL_COPULA):
    lib = snapshot["library"]
    if not lib["split"].eq("train").all():
        raise ValueError("copula fitting only accepts training library")
    daily = lib.groupby("day", sort=True)[["spread_pos_hourly", "stress_hourly"]].mean()
    raw = daily.to_numpy(float)
    u = np.empty_like(raw)
    for j in range(2):
        sorted_values = np.sort(raw[:, j])
        left = np.searchsorted(sorted_values, raw[:, j], side="left")
        right = np.searchsorted(sorted_values, raw[:, j], side="right")
        u[:, j] = np.clip(0.5 * (left + right) / len(raw), 1e-6, 1 - 1e-6)
    tau = float(stats.kendalltau(u[:, 0], u[:, 1]).statistic)
    tau = 0.0 if not np.isfinite(tau) else float(np.clip(tau, -0.999, 0.999))
    rho = float(np.clip(np.sin(np.pi * tau / 2), -0.999, 0.999))
    funcs = _functions(original_code)
    fits = {"independence": {"status": "ok", "params": {}, "train_mean_log_density": 0.0}}
    for family in FAMILIES[1:]:
        if family in ("clayton", "gumbel") and tau <= 0:
            fits[family] = {"status": "ineligible_nonpositive_dependence", "params": None}
            continue
        if family == "gaussian":
            params = {"rho": rho}
        elif family == "student_t":
            objective = lambda nu: -float(np.mean(funcs["_student_t_logpdf"](u, rho, nu)))
            result = optimize.minimize_scalar(objective, bounds=(2.05, 50.0), method="bounded")
            if not result.success or not np.isfinite(result.fun):
                fits[family] = {"status": "fit_failed", "params": None}
                continue
            params = {"rho": rho, "nu": float(result.x)}
        elif family == "clayton":
            params = {"theta": max(2 * tau / (1 - tau), 1e-6)}
        else:
            params = {"theta": max(1 / (1 - tau), 1 + 1e-6)}
        density = funcs["_" + family + "_logpdf"](u, **params)
        fits[family] = {
            "status": "ok" if np.isfinite(density).all() else "fit_failed",
            "params": params,
            "train_mean_log_density": float(np.mean(density)),
        }
    metadata = {
        "schema": "train_calendar_copula_v1",
        "train_artifact_id": snapshot["metadata"]["artifact_id"],
        "train_daily_rank_hash": array_hash(u),
        "train_tau": tau,
        "fits": fits,
        "source_function_sha256": ORIGINAL_COPULA_SHA,
    }
    metadata["model_hash"] = dc.hash_payload(metadata)
    return {"metadata": metadata, "daily": daily, "uniforms": u}


@dataclass
class PreparedCandidateLibrary:

    snapshot: dict
    model: dict
    original_code: Path
    functions: dict
    positions: dict
    paths: dict
    artifact_id: str
    model_hash: str
    pools: dict = dataclass_field(default_factory=dict)


def prepare_candidate_library(snapshot, scenario_model, original_code=ORIGINAL_COPULA):
    paths = {}
    for day, block in snapshot["library"].groupby("day", sort=True):
        values = block.sort_values("HB")[
            ["D_max_hourly", "spread_pos_hourly", "stress_hourly"]
        ].to_numpy(float)
        values.setflags(write=False)
        paths[day] = values
    return PreparedCandidateLibrary(
        snapshot,
        scenario_model,
        Path(original_code).resolve(),
        _functions(original_code),
        {day: i for i, day in enumerate(scenario_model["daily"].index)},
        paths,
        snapshot["metadata"]["artifact_id"],
        scenario_model["metadata"]["model_hash"],
    )


def generate_candidates(
    snapshot,
    scenario_model,
    target_day,
    *,
    family="gaussian",
    window=15,
    N=100,
    base_seed=20260326,
    matching_k=5,
    selection_ready=None,
    original_code=ORIGINAL_COPULA,
    prepared=None,
):
    if not isinstance(N, int) or N <= 0 or not isinstance(matching_k, int) or matching_k <= 0:
        raise ValueError("N and matching_k must be positive integers")
    if family not in (*FAMILIES, "direct_historical"):
        raise ValueError("unknown scenario family")
    if scenario_model["metadata"]["train_artifact_id"] != snapshot["metadata"]["artifact_id"]:
        raise ValueError("scenario model and training library identity mismatch")
    context = dc.decision_context(
        target_day,
        snapshot["metadata"]["training_ready_at"],
        selection_ready,
        artifact_id=snapshot["metadata"]["artifact_id"],
    )
    if prepared is None:
        prepared = prepare_candidate_library(snapshot, scenario_model, original_code)
    elif (
        prepared.snapshot is not snapshot
        or prepared.model is not scenario_model
        or prepared.original_code != Path(original_code).resolve()
        or prepared.artifact_id != snapshot["metadata"]["artifact_id"]
        or prepared.model_hash != scenario_model["metadata"]["model_hash"]
    ):
        raise ValueError("prepared donor paths belong to another training context")
    pool_key = (target_day, window, selection_ready)
    if pool_key not in prepared.pools:
        prepared.pools[pool_key] = dc.calendar_pool(
            snapshot, target_day, window, selection_ready=selection_ready
        )
    pool = prepared.pools[pool_key]
    if family != "direct_historical":
        fit = scenario_model["metadata"]["fits"][family]
        if fit["status"] != "ok":
            raise ValueError("requested copula family is not fitted")
    payload = {
        "protocol_rng_version": "p1-stage-seed-v1",
        "base_seed": base_seed,
        "split": context["split"],
        "day": target_day,
        "scenario_variant": {"family": family, "window": window, "matching_k": matching_k},
    }
    rng = np.random.Generator(np.random.PCG64(stable_seed(payload)))
    funcs = prepared.functions
    pool_days = pool["donor_days"]
    coordinates = scenario_model["uniforms"][[prepared.positions[d] for d in pool_days]]
    selected, draws, distances, ranks = [], [], [], []
    for _ in range(N):
        # Per-candidate draws keep the first N samples stable as the bank grows.
        if family == "direct_historical":
            chosen = int(rng.integers(len(pool_days)))
            draw, distance, rank = [None, None], None, None
        else:
            draw = funcs["_sample_family"](family, 1, fit["params"], rng)[0]
            delta = np.linalg.norm(coordinates - draw, axis=1)
            nearest = np.argsort(delta, kind="stable")[: min(matching_k, len(pool_days))]
            weights = 1 / np.maximum(delta[nearest], 1e-6)
            position = int(rng.choice(len(nearest), p=weights / weights.sum()))
            chosen, distance, rank = (
                int(nearest[position]),
                float(delta[nearest[position]]),
                position + 1,
            )
            draw = draw.tolist()
        selected.append(pool_days[chosen])
        draws.append(draw)
        distances.append(distance)
        ranks.append(rank)
    A, w, stress = (
        np.column_stack([prepared.paths[d][:, column] for d in selected]) for column in range(3)
    )
    metadata = {
        "schema": "calendar_train_candidate_v1",
        "target_day": target_day,
        "scenario_reference_not_selected": True,
        "family": family,
        "window": window,
        "N": N,
        "seed_payload": payload,
        "stage_seed": stable_seed(payload),
        "train_artifact_id": snapshot["metadata"]["artifact_id"],
        "scenario_model_hash": scenario_model["metadata"]["model_hash"],
        "context_hash": context["context_hash"],
        "pool": copy.deepcopy(pool),
        "matched_historical_days": selected,
        "uniform_draws": draws,
        "matched_distances": distances,
        "matched_ranks": ranks,
        "A_hash": array_hash(A),
        "w_hash": array_hash(w),
        "stress_hash": array_hash(stress),
        "purpose": "replication",
        "N_stream_rule": "candidatewise_common_first_N",
    }
    metadata["scenario_hash"] = dc.hash_payload(metadata)
    return {
        "A": A,
        "w": w,
        "stress": stress,
        "p": np.full(N, 1 / N),
        "b": np.asarray(context["b"], float),
        "delta_t_h": np.ones(24),
        "metadata": metadata,
    }
