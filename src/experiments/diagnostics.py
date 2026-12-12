import json

import numpy as np
import pandas as pd

from scenarios import calendar, fitting, training

SEED = 20260326
SEEDS = tuple(range(SEED, SEED + 5))
CUT = 0.95


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def register(root):
    eligibility = pd.read_csv(root / "data/sources/eligibility.csv")
    dates = {}
    for stage, status, count in (
        ("training_library", "included", 1799),
        ("validation", "accepted", 355),
        ("evaluation", "prepared", 354),
    ):
        days = eligibility.loc[(eligibility.stage == stage) & (eligibility.status == status), "day"]
        if len(days) != count or not days.is_unique:
            raise ValueError(f"incomplete or duplicate {stage} dates")
        dates[stage] = sorted(days)
    return dates


def choose_days(allowed, requested):
    if requested is None:
        return sorted(allowed)
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(allowed):
        raise ValueError("use distinct dates within this experiment's eligible cohort")
    return sorted(requested)


def fit(root, observations, dates):
    study = read_json(root / "config/study.json")
    observed = training.load_observations(observations)
    context = fitting.fit_proxy_variant(
        observed, training.proxy_world(), spec=study["proxy_configuration"]
    )
    if list(context["scenario"]["daily"].index) != dates["training_library"]:
        raise ValueError("eligible training dates differ from the study calendar")
    context["design"] = study["selected_scenario_model"]
    context["observed"] = observed
    return context


def evaluation(context, day):
    hours = calendar.day_hours(day)
    # Trailing features need two days of history.
    start = hours[0] - pd.Timedelta(days=2)
    stop = hours[-1] + pd.Timedelta(hours=1)
    outcome = training.evaluation_for_day(
        context["observed"].loc[start:stop], context["snapshot"], context["world"], day
    )
    if not outcome["quality"]["accepted"]:
        raise ValueError(f"observations do not meet the registered hourly QC for {day}")
    return outcome["frame"].sort_values("HB")


def anchored_ranks(training_daily, daily):
    """Midranks relative to the training sample, clipped at the endpoints."""
    values = np.asarray(daily, dtype=float)
    base = np.asarray(training_daily, dtype=float)
    if (
        values.ndim != 2
        or base.ndim != 2
        or values.shape[1] != 2
        or base.shape[1] != 2
        or not len(base)
        or not np.isfinite(values).all()
        or not np.isfinite(base).all()
    ):
        raise ValueError("expected finite daily pairs and nonempty training ranks")
    lower, upper = 1e-6, 1 - 1e-6
    result = []
    for col, current in zip(base.T, values.T):
        ordered = np.sort(col)
        left = np.searchsorted(ordered, current, side="left")
        right = np.searchsorted(ordered, current, side="right")
        result.append(np.clip((left + right) / (2 * len(ordered)), lower, upper))
    return np.column_stack(result)


def save_frame(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, float_format="%.17g", lineterminator="\n")
