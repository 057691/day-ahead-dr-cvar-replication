"""Convert NYISO data to five-minute and hourly observations."""
import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from market.nyiso import MarketArchive, PRODUCTS, TIMEZONE
from market.observations import align_market, hourly_market, load_observations
from market.weather import merge_weather, read_weather


def assemble(archives, start=None, end=None, *, online=False, allow_missing=False, case_days=None):
    if case_days is None:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        if end < start:
            raise ValueError("end date must be on or after start date")
        dates = pd.date_range(start, end, freq="D")
        end_exclusive = (end + pd.Timedelta(days=1)).tz_localize(TIMEZONE)
        grid = pd.date_range(
            start.tz_localize(TIMEZONE), end_exclusive, inclusive="left", freq="5min"
        ).tz_convert("UTC")
    else:
        dates = pd.DatetimeIndex(sorted(set(case_days)))
        grids = [
            pd.date_range(
                d.tz_localize(TIMEZONE),
                (d + pd.Timedelta(days=1)).tz_localize(TIMEZONE),
                inclusive="left",
                freq="5min",
            ).tz_convert("UTC")
            for d in dates
        ]
        grid = grids[0].append(grids[1:])
    parts = {name: [] for name in PRODUCTS}
    missing = []
    with MarketArchive(archives, online=online) as archive:
        for day in dates.date:
            for name in PRODUCTS:
                try:
                    parts[name].append(archive.read(day, name))
                except ValueError as exc:
                    if not allow_missing:
                        raise
                    missing.append({"day": str(day), "product": name, "reason": str(exc)})
        # For interval-end timestamps, midnight belongs to the previous file.
        available = set()
        for series in parts["RT_LMP"]:
            local_index = series.index.tz_convert(TIMEZONE)
            available.update(series.index[local_index == local_index.normalize()])
        for day in dates.date:
            midnight = pd.Timestamp(day).tz_localize(TIMEZONE).tz_convert("UTC")
            # The study starts with the interval ending at 00:05 on 1 January 2019.
            if midnight in available or day == date(2019, 1, 1):
                continue
            try:
                previous = archive.read(day - timedelta(days=1), "RT_LMP")
                boundary = previous.loc[previous.index == midnight]
                if boundary.empty:
                    raise ValueError(f"{day}: missing midnight interval-end price")
                parts["RT_LMP"].append(boundary)
            except ValueError as exc:
                if not allow_missing:
                    raise
                missing.append({"day": str(day), "product": "RT_LMP", "reason": str(exc)})
    if any(not rows for rows in parts.values()):
        raise ValueError("no usable observations for at least one required product")
    frame = align_market({name: pd.concat(rows) for name, rows in parts.items()}, grid)
    # Use the same decimal conversion for hourly means and the five-minute CSV.
    return frame.map("{:.4f}".format).astype(float), missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--observations", type=Path, help="Processed UTC CSV with RT_Load, RT_LMP and DA_LMP"
    )
    group.add_argument("--archives", type=Path, help="Directory holding official product folders")
    parser.add_argument("--start", help="First operating date to request")
    parser.add_argument("--end", help="Last operating date to request")
    parser.add_argument(
        "--case-days",
        action="store_true",
        help="Request just the case's donor dates and operating date",
    )
    parser.add_argument(
        "--online", action="store_true", help="Fetch missing monthly archives from NYISO"
    )
    parser.add_argument(
        "--allow-missing", action="store_true", help="Log unavailable product dates beside output"
    )
    parser.add_argument("--station", type=Path, help="Central Park UTC weather file")
    parser.add_argument("--supplement", type=Path, help="Supplementary UTC weather file")
    parser.add_argument(
        "--five-minute", type=Path, help="Save local five-minute input, with weather if supplied"
    )
    parser.add_argument("--output", type=Path, required=True, help="Hourly market CSV")
    args = parser.parse_args()
    if args.case_days and (not args.archives or args.start or args.end):
        parser.error("--case-days requires --archives and supplies its own dates")
    if args.archives and not args.case_days and not (args.start and args.end):
        parser.error("--archives requires --case-days or --start and --end")
    if args.supplement and not args.station:
        parser.error("--supplement requires --station")
    missing = []
    if args.observations:
        market = load_observations(args.observations)
    else:
        days = None
        if args.case_days:
            config = json.loads((ROOT / "config/study.json").read_text(encoding="utf-8"))
            days = [*pd.read_csv(ROOT / "data/case/draws.csv").donor_day, config["case"]["day"]]
        market, missing = assemble(
            args.archives,
            args.start,
            args.end,
            online=args.online,
            allow_missing=args.allow_missing,
            case_days=days,
        )
    if args.station:
        secondary = read_weather(args.supplement) if args.supplement else None
        market = merge_weather(market, read_weather(args.station), secondary)
    if args.five_minute:
        args.five_minute.parent.mkdir(parents=True, exist_ok=True)
        market.to_csv(args.five_minute, float_format="%.4f", index_label="Timestamp_UTC")
    result = hourly_market(market)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    if args.archives:
        args.output.with_suffix(".missing.json").write_text(
            json.dumps(missing, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{len(result)} local hours; {len(missing)} unavailable product days; {args.output}")


if __name__ == "__main__":
    main()
