"""Build the hourly inputs for Figure 2 from five-minute observations."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scenarios import capacity, training

START = pd.Timestamp("2019-01-01", tz="UTC")
END = pd.Timestamp("2026-01-01", tz="UTC")
FIRST_DAY = pd.Timestamp("2019-01-01", tz="America/New_York")
FIELDS = ["Temperature_hourly", "stress_hourly", "spread_pos_hourly"]


def four_decimals(values):
    # Match the four-decimal CSV round trip between preprocessing stages.
    return values.map("{:.4f}".format).astype(float)


def observations(path, station):
    data = training.load_observations(path)
    if data.index.min() > FIRST_DAY or data.index.max() < END - pd.Timedelta(minutes=5):
        raise ValueError("Expected five-minute observations for 2019–2025")
    data = data.reindex(pd.date_range(START, END, inclusive="left", freq="5min"))
    early = data.index < FIRST_DAY
    if data.loc[early, "Temperature"].isna().all():
        if station is None:
            raise ValueError("Supply --station for the first four-hour temperature average")
        from market.weather import merge_weather, read_weather

        lead = merge_weather(data.loc[early], read_weather(station))
        for column in ("Temperature", "RelHumidity"):
            data.loc[early, column] = four_decimals(lead[column])
        if data.loc[early, "Temperature"].tail(48).isna().any():
            raise ValueError("Incomplete temperature history before local midnight")
    # The first NYISO file starts with the interval ending at 00:05 local time.
    data.loc[early, ["RT_Load", "DA_LMP"]] = np.nan
    data.loc[:FIRST_DAY, "RT_LMP"] = np.nan
    return data


def hourly_features(data):
    from pvlib.location import Location

    frame = training.features(data)
    site = Location(40.7851, -73.9683, tz="UTC")
    elevation = site.get_solarposition(frame.index)["apparent_elevation"]
    frame["Solar_Proxy"] = four_decimals(np.sin(np.radians(elevation)).clip(lower=0))
    fields = ["RT_Load", "RT_LMP", "DA_LMP", "Temperature", "HumidIndex"]
    frame[fields] = frame[fields].ffill(limit=72)
    frame = frame.dropna(subset=["RT_Load", "RT_LMP", "Temperature"]).copy()
    frame["HumidIndex"] = four_decimals(frame["HumidIndex"])
    rolling = four_decimals(frame["Temp_RollMean_4h"]).ffill(limit=72)
    frame["T_eff"] = four_decimals(0.7 * frame["Temperature"] + 0.3 * rolling)

    spread = frame["RT_LMP"] - frame["DA_LMP"]
    means = ["RT_Load", "Temperature", "T_eff", "Solar_Proxy", "HumidIndex"]
    hourly = frame[means].resample("h").mean().add_suffix("_hourly")
    hourly["spread_pos_hourly"] = spread.clip(lower=0).resample("h").mean()
    flags = ["Is_Peak_Hour", "Is_Weekend"]
    hourly[flags] = frame[flags].resample("h").max()
    hourly = hourly.loc[spread.resample("h").count() >= 10].dropna(
        subset=["Temperature_hourly", "RT_Load_hourly", "T_eff_hourly"]
    )
    local = hourly.index.tz_convert(FIRST_DAY.tz)
    hourly["operating_day_id"] = local.strftime("%Y-%m-%d")
    hourly["hour_in_day"] = local.hour + 1
    for name, angle in (("Hour", local.hour / 24), ("Month", (local.month - 1) / 12)):
        hourly[f"{name}_Sin"] = np.sin(2 * np.pi * angle)
        hourly[f"{name}_Cos"] = np.cos(2 * np.pi * angle)
    hours = hourly.groupby("operating_day_id")["hour_in_day"]
    return hourly[(hours.transform("size") == 24) & (hours.transform("nunique") == 24)].copy()


def background(hourly):
    X = capacity._hourly_load_design(hourly).to_numpy()
    train = hourly.index.tz_convert(FIRST_DAY.tz).year <= 2023
    load = hourly["RT_Load_hourly"].to_numpy()
    coef = np.linalg.lstsq(X[train], load[train], rcond=None)[0]
    residual = pd.Series(load - X @ coef, index=hourly.index)
    hours = hourly["hour_in_day"]
    sigma = residual[train].groupby(hours[train]).std(ddof=0).clip(lower=1)
    hourly["stress_hourly"] = (residual / hours.map(sigma)).clip(lower=0)
    result = hourly.loc[
        hourly["operating_day_id"].str.startswith("2025-"),
        ["operating_day_id", "hour_in_day", *FIELDS],
    ]
    if len(result) != 362 * 24 or not np.isfinite(result[FIELDS]).all().all():
        raise ValueError("Incomplete Figure 2 calendar. Check the market and weather inputs.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--station", type=Path, help="Central Park weather before local midnight")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {p.resolve() for p in (args.observations, args.station) if p}:
        parser.error("use a separate output file")
    data = observations(args.observations, args.station)
    result = background(hourly_features(data))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, float_format="%.4f")
    print(f"{len(result)} hours written to {args.output}")


if __name__ == "__main__":
    main()
