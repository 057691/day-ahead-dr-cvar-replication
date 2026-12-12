"""Check figure inputs against market and scenario data."""

import argparse
import hashlib
import json
import sys
from math import fsum
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from annual import figure_metrics as metrics
from annual.inputs import read_npz

DATA = ROOT / "data/figures"
TOL = json.loads((ROOT / "config/annual.json").read_text())["tolerance"]


def check(actual, expected):
    np.testing.assert_allclose(
        actual, expected, atol=TOL["absolute"], rtol=TOL["relative"], equal_nan=False
    )
    return float(np.abs(np.asarray(actual) - np.asarray(expected)).max())


def check_background(path):
    scaled = metrics.background_levels(path)
    reference = pd.read_csv(
        DATA / "daily_levels.csv", index_col="day", float_precision="round_trip"
    )
    np.testing.assert_array_equal(scaled.index, reference.index)
    return check(scaled, reference)


def check_banks(banks):
    from experiments.reduction import proxy_losses, proxy_policy

    schedules = read_npz(ROOT / "data/annual/schedules.npz")
    seeds = schedules["seeds"]
    scores = {}
    profiles = {}
    for day in schedules["days"]:
        points = []
        hourly = []
        for seed in seeds:
            folder = banks / day / str(seed) / "decision"
            record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            path = folder / "candidates.npz"
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["files_sha256"][path.name]:
                raise ValueError(f"Local input changed: {day}/{seed}")
            bank = read_npz(path)
            cap, spread, stress = (bank[k].T for k in ("A", "w", "stress"))
            p = bank["p"] / bank["p"].sum()
            peak = bank["b"]
            if cap.shape != (100, 24) or not np.all(bank["delta_t_h"] == 1):
                raise ValueError("Expected 100 trajectories of 24 hourly intervals")
            # Duplicate draws count toward the quantiles.
            q = proxy_policy(spread, cap, peak, p)
            points.append(float(p @ proxy_losses(spread, cap, peak, q).sum(axis=1)))
            hourly.append(np.column_stack([p @ a for a in (cap, spread, stress)]))
        profiles[day] = np.mean(hourly, axis=0)
        scores[day] = fsum(points) / len(seeds)
    ordered = pd.Series(scores).sort_values(ascending=False, kind="stable")
    ref = pd.read_csv(DATA / "reference_loss.csv", float_precision="round_trip")
    np.testing.assert_array_equal(ordered.index, ref.day)
    error = check(ordered, ref.reference_loss)
    avg = np.mean([profiles[d] for d in ordered.index[:18]], axis=0)
    normalized = (avg - avg.min(axis=0)) / np.ptp(avg, axis=0)
    daily = pd.read_csv(
        DATA / "reference_profiles.csv", index_col="hb", float_precision="round_trip"
    )
    np.testing.assert_array_equal(daily.index, range(24))
    return {
        "groups": len(scores) * len(seeds),
        "reference_loss": error,
        "profiles": check(normalized, daily),
    }


def check_market(path):
    upper, tails = metrics.replay_tail(path)
    order = pd.read_csv(DATA / "upper_order_statistics.csv", float_precision="round_trip")
    stats = pd.read_csv(
        ROOT / "data/figures/budget_risk.csv", float_precision="round_trip"
    )
    expected = stats.pivot(
        index="budget_pct", columns="method", values="seed_averaged_daily_loss_tail_cvar95"
    )
    return {
        "order_statistics": check(upper, order[list(metrics.METHODS)]),
        "tail_means": check(tails, expected.loc[list(metrics.BUDGETS), list(metrics.METHODS)]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background", type=Path, help="Study hourly background calendar")
    parser.add_argument(
        "--market-hourly", type=Path, help="Hourly operating-day data from prepare_market.py"
    )
    parser.add_argument("--banks", type=Path, help="Decision banks from run_annual.py prepare")
    args = parser.parse_args()
    differences = {}
    if args.background:
        differences["background"] = check_background(args.background)
    if args.market_hourly:
        differences["losses"] = check_market(args.market_hourly)
    if args.banks:
        differences["banks"] = check_banks(args.banks)
    if not differences:
        parser.error("provide at least one local input")
    print(json.dumps(differences, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
