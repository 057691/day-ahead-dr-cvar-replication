"""Build the case from hourly NYISO prices and historical scenarios."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from market.observations import case_spread, hourly_market, load_observations


def prepare(hourly, case_dir, expected):
    draws = pd.read_csv(case_dir / "draws.csv").sort_values("draw_index")
    if list(draws.draw_index) != list(range(100)):
        raise ValueError("expected draw indices 0 through 99")
    donors = draws.donor_day.to_list()
    proxies = pd.read_csv(case_dir / "donor_proxies.csv", float_precision="round_trip")
    if proxies.duplicated(["donor_day", "hour_start_ny"]).any():
        raise ValueError("duplicate donor hour")
    grid = pd.MultiIndex.from_product(
        [sorted(set(donors)), range(24)], names=["donor_day", "hour_start_ny"]
    )
    proxies = proxies.set_index(["donor_day", "hour_start_ny"]).reindex(grid)

    def bank(field):
        wide = proxies[field].unstack("hour_start_ny").loc[donors]
        return np.ascontiguousarray(wide.to_numpy(dtype="<f8").T)

    arrays = {
        "A": bank("D_max_hourly"),
        "stress": bank("stress_hourly"),
        "w": case_spread(hourly, donors),
        "p": np.full(100, 0.01),
    }
    for key, digest in expected.items():
        actual = hashlib.sha256(
            np.ascontiguousarray(arrays[key], dtype="<f8").tobytes()
        ).hexdigest()
        if actual != digest:
            raise ValueError(f"Checksum mismatch for {key}. Check market dates and precision.")
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--observations", type=Path, help="Five-minute UTC observation CSV")
    group.add_argument(
        "--market-hourly", type=Path, help="Hourly market CSV from prepare_market.py"
    )
    parser.add_argument("--output", required=True, type=Path, help="Local candidate NPZ")
    parser.add_argument(
        "--evaluation-output",
        type=Path,
        help="Optional local operating-day CSV for replay after solving",
    )
    args = parser.parse_args()
    if args.output.suffix != ".npz":
        parser.error("--output must end in .npz")
    if args.evaluation_output and args.evaluation_output.suffix.lower() != ".csv":
        parser.error("--evaluation-output must end in .csv")
    destinations = [p.resolve() for p in (args.output, args.evaluation_output) if p]
    if (args.observations or args.market_hourly).resolve() in destinations:
        parser.error("input and output must be separate files")
    hourly = (
        hourly_market(load_observations(args.observations))
        if args.observations
        else pd.read_csv(args.market_hourly, float_precision="round_trip")
    )
    config = json.loads((ROOT / "config/study.json").read_text(encoding="utf-8"))
    arrays = prepare(hourly, ROOT / "data/case", config["case"]["array_sha256"])
    if args.evaluation_output:
        day = config["case"]["day"]
        rows = hourly.loc[hourly.day == day].sort_values("hour").copy()
        if (
            rows.hour.to_list() != list(range(24))
            or not np.isfinite(rows[["load_mw", "positive_spread"]]).all().all()
        ):
            parser.error("evaluation requires all 24 unique hours of local load and price spread")
        for field in ("valid_load_points", "valid_price_points"):
            if field in rows and not rows[field].eq(12).all():
                parser.error(f"incomplete operating-day observations: {field}")
        with np.load(ROOT / "data/annual/schedules.npz", allow_pickle=False) as axis:
            index = axis["days"].tolist().index(day)
        with np.load(ROOT / "data/annual/capacity.npz", allow_pickle=False) as model:
            rows["availability_mw"] = model["proxy_capacity_mw"][index]
        args.evaluation_output.parent.mkdir(parents=True, exist_ok=True)
        rows[["day", "hour", "load_mw", "positive_spread", "availability_mw"]].to_csv(
            args.evaluation_output, index=False
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)
    print(f"{args.output}: 100 matched draws, all candidate hashes match")


if __name__ == "__main__":
    main()
