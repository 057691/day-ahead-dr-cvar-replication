from pathlib import Path

import numpy as np
import pandas as pd

from .inputs import month_numbers, peak_window, read_market, read_npz

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BUDGETS = (50, 60, 70, 75, 80, 85, 90, 100)
METHODS = ("SO-Expectation", "SO-CVaR", "DR-Expectation", "DR-CVaR")
SEASONS = {"MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11), "DJF": (12, 1, 2)}


def background_levels(path):
    fields = ["Temperature_hourly", "stress_hourly", "spread_pos_hourly"]
    data = pd.read_csv(path, usecols=["operating_day_id", "hour_in_day", *fields])
    data = data.loc[data.operating_day_id.str.startswith("2025-")]
    hourly = data.groupby("operating_day_id")
    counts = hourly.hour_in_day.agg(["size", "nunique"])
    if (
        len(counts) != 362
        or not counts.eq(24).all().all()
        or not data.hour_in_day.isin(range(1, 25)).all()
        or not np.isfinite(data[fields]).all().all()
    ):
        raise ValueError("Invalid hours or dates in the Figure 2 calendar")
    daily = hourly[fields].mean()
    levels = (daily - daily.min()) / (daily.max() - daily.min() + 1e-12)
    levels.columns = ["temperature", "stress", "spread"]
    return levels.rename_axis("day")


def arrays():
    schedules = read_npz(DATA / "annual/schedules.npz")
    cap = read_npz(DATA / "annual/capacity.npz")["proxy_capacity_mw"]
    tracks = [schedules["tracks"].tolist().index(f"K24_{b}") for b in BUDGETS]
    idx = [schedules["methods"].tolist().index(m) for m in METHODS]
    plans = schedules["plans_mw"][tracks][:, :, :, idx, :]
    if plans.shape != (8, 354, 5, 4, 24) or cap.shape != (354, 24):
        raise ValueError("Annual schedule axes differ from the registered cohort")
    delivery = np.minimum(plans, cap[None, :, None, None, :])
    return schedules["days"], plans, delivery, cap


def intraday():
    """Average paired differences over seeds within each of the 18 highest-loss days."""
    dates, plans, served, _ = arrays()
    ref = pd.read_csv(DATA / "figures/reference_loss.csv", float_precision="round_trip")
    if len(ref) != 354 or set(ref.day) != set(dates) or not ref.reference_loss.notna().all():
        raise ValueError("Reference losses must cover the 354 registered days")
    selected = ref.nlargest(18, "reference_loss")
    days = selected.sort_values("reference_loss").day.tolist()
    idx = [dates.tolist().index(day) for day in days]
    mean_commitment = plans[:, idx].mean(axis=2).mean(axis=1)
    mean_delivery = served[:, idx].mean(axis=2).mean(axis=1)
    index = pd.MultiIndex.from_product(
        [BUDGETS, METHODS, range(24)], names=["budget_pct", "method", "hour"]
    )
    profile = pd.DataFrame(
        {
            "mean_commitment_mw": mean_commitment.ravel(),
            "mean_simulated_delivery_mw": mean_delivery.ravel(),
        },
        index=index,
    )
    chosen = served[[BUDGETS.index(b) for b in (50, 75, 100)]][:, idx]
    paired = (chosen[:, :, :, 3:4] - chosen[:, :, :, :3]).mean(axis=2).transpose(0, 2, 1, 3)
    return profile, paired, days


def seasonal_load():
    dates, _, served, _ = arrays()
    month = month_numbers(dates)
    baseline = pd.read_csv(DATA / "figures/seasonal_profiles.csv", float_precision="round_trip")
    result = []
    for season, months in SEASONS.items():
        selected = np.isin(month, months)
        daily = baseline.loc[baseline.season.eq(season)].sort_values("hour_beginning_ny")
        if (
            not np.array_equal(daily.hour_beginning_ny, range(24))
            or not daily.n_days.eq(selected.sum()).all()
        ):
            raise ValueError(f"Seasonal profile mismatch for {season}")
        observed = daily.observed_baseline_mw.to_numpy()
        result.append(
            [observed]
            + [
                observed - served[BUDGETS.index(b), selected, :, 3].mean(axis=1).mean(axis=0)
                for b in (50, 75, 100)
            ]
        )
    return np.asarray(result)


def peak_decomposition():
    """Decompose each date and seed before averaging."""
    dates, _, served, _ = arrays()
    months = month_numbers(dates)
    energy = served.sum(axis=-1)
    peak = (served * peak_window(dates)[None, :, None, None, :]).sum(axis=-1)
    if np.any(energy <= 0):
        raise ValueError("Peak allocation shares require positive daily delivery")
    share = peak / energy
    delta = peak[:, :, :, 3:4] - peak[:, :, :, :3]
    volume = (
        (share[:, :, :, 3:4] + share[:, :, :, :3])
        * (energy[:, :, :, 3:4] - energy[:, :, :, :3])
        / 2
    )
    timing = (
        (energy[:, :, :, 3:4] + energy[:, :, :, :3])
        * (share[:, :, :, 3:4] - share[:, :, :, :3])
        / 2
    )
    if np.max(np.abs(volume + timing - delta)) >= 2e-9:
        raise ValueError("Paired peak effects do not sum to the observed change")
    rows = []
    for season, nums in SEASONS.items():
        idx = np.isin(months, nums)
        means = [v[:, idx].mean(axis=2).mean(axis=1) for v in (delta, volume, timing)]
        for j, method in enumerate(METHODS[:3]):
            for i, budget in enumerate(BUDGETS):
                rows.append((season, method, budget, *(a[i, j] for a in means)))
    return (
        pd.DataFrame(
            rows, columns=["season", "method", "budget_pct", "difference", "volume", "timing"]
        )
        .set_index(["season", "method", "budget_pct"])
        .sort_index()
    )


def replay_tail(market):
    dates, plans, delivered, cap = arrays()
    _, spread = read_market(market, dates)
    shortage = plans - delivered
    idle = cap[None, :, None, None, :] - delivered
    penalty = 0.5 * peak_window(dates)[None, :, None, None, :] * shortage
    losses = (
        (spread[None, :, None, None, :] * (shortage + 0.25 * idle) + penalty)
        .sum(axis=-1)
        .mean(axis=2)
    )
    ordered = np.sort(losses, axis=1)
    mass = len(dates) * 0.05
    k = int(mass)
    tails = (ordered[:, -k:].sum(axis=1) + (mass - k) * ordered[:, -k - 1]) / mass
    return ordered[-1, int(0.9 * len(dates)) :], tails
