import csv
from pathlib import Path

import numpy as np


def read_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def read_market(path, days):
    """Read local New York civil-hour observations for every registered date."""
    lookup = {day: i for i, day in enumerate(days)}
    load, spread = (np.full((len(days), 24), np.nan) for _ in range(2))
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        fields = {"day", "hour", "load_mw", "positive_spread"}
        if not fields.issubset(rows.fieldnames or ()):
            raise ValueError(f"Market CSV requires {sorted(fields)}")
        for row in rows:
            if row["day"] not in lookup:
                continue
            d, h = lookup[row["day"]], int(row["hour"])
            if not 0 <= h < 24 or np.isfinite(load[d, h]):
                raise ValueError(f"Invalid or repeated registered hour: {row['day']} {h}")
            load[d, h], spread[d, h] = float(row["load_mw"]), float(row["positive_spread"])
            if (
                not np.isfinite([load[d, h], spread[d, h]]).all()
                or load[d, h] <= 0
                or spread[d, h] < 0
            ):
                raise ValueError(f"Invalid registered market observation: {row['day']} {h}")
    if not np.isfinite(load).all():
        d, h = np.argwhere(~np.isfinite(load))[0]
        raise ValueError(f"Missing market observation: {days[d]} {h}")
    return load, spread


def month_numbers(days):
    return np.array([int(day[5:7]) for day in days])


def peak_window(days):
    month = month_numbers(days)
    warm = ((month >= 5) & (month <= 10))[:, None]
    hour = np.arange(24)
    return np.where(warm, (hour >= 13) & (hour <= 20), (hour >= 16) & (hour <= 21))
