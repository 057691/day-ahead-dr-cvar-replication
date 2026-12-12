from __future__ import annotations

import numpy as np
import pandas as pd
from .nyiso import TIMEZONE

MARKET = ["RT_Load", "RT_LMP", "DA_LMP"]


def align_market(series, grid):
    frame = pd.DataFrame(index=grid)
    for name in MARKET:
        values = series[name].sort_index(kind="stable")
        values = values.loc[~values.index.duplicated(keep="last")]
        if name == "DA_LMP":
            aligned = values.reindex(grid, method="ffill", tolerance=pd.Timedelta(minutes=55))
        else:
            aligned = values.resample("5min", label="left", closed="left").mean().ffill(limit=2)
        frame[name] = aligned.reindex(grid)
    return frame.rename_axis("Timestamp_UTC")


def load_observations(path, fields=MARKET):
    data = pd.read_csv(path, usecols=["Timestamp_UTC", *fields])
    times = pd.to_datetime(data.pop("Timestamp_UTC"), utc=True, errors="raise")
    data.index = pd.DatetimeIndex(times, name="Timestamp_UTC")
    if data.index.has_duplicates or not data.index.is_monotonic_increasing:
        raise ValueError("expected unique UTC timestamps in chronological order")
    if not (data.index == data.index.floor("5min")).all():
        raise ValueError("timestamps must fall on the five-minute grid")
    return data


def hourly_market(observations):
    spread = observations["RT_LMP"] - observations["DA_LMP"]
    hourly = pd.DataFrame(
        {
            "load_mw": observations["RT_Load"].resample("h").mean(),
            "positive_spread": spread.clip(lower=0.0).resample("h").mean(),
            "valid_price_points": spread.resample("h").count(),
            "valid_load_points": observations["RT_Load"].resample("h").count(),
        }
    )
    hourly = hourly.loc[hourly.index.isin(observations.index.floor("h").unique())].copy()
    local = hourly.index.tz_convert(TIMEZONE)
    hourly.insert(0, "day", local.strftime("%Y-%m-%d"))
    hourly.insert(1, "hour", local.hour)
    return hourly.reset_index(drop=True)


def case_spread(hourly, donors):
    subset = hourly.loc[hourly.day.isin(set(donors))]
    if subset.duplicated(["day", "hour"]).any():
        raise ValueError("ambiguous local hour in donor library")
    if "valid_price_points" in subset and not subset.valid_price_points.eq(12).all():
        raise ValueError("incomplete five-minute donor prices")
    grid = pd.MultiIndex.from_product([sorted(set(donors)), range(24)], names=["day", "hour"])
    series = subset.set_index(["day", "hour"]).positive_spread.reindex(grid)
    if not np.isfinite(series).all():
        raise ValueError("missing or nonfinite donor prices")
    return np.ascontiguousarray(series.unstack("hour").loc[list(donors)].to_numpy(dtype=float).T)
