"""Prepare scenarios or solve the schedules used by the figures."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prep = stages.add_parser("prepare", help="fit on 2019–2023 and build decision banks")
    prep.add_argument("--observations", type=Path, required=True)
    prep.add_argument("--refit-only", action="store_true", help="skip binary64 precision alignment")
    run = stages.add_parser("solve", help="compare new schedules with the reference plans")
    run.add_argument("--banks", required=True, type=Path, help="output directory from prepare")
    run.add_argument("--tracks", nargs="+", help="budget settings, e.g. K24_50 K24_75 K24_100")
    run.add_argument("--allow-input-drift", action="store_true", help="compare changed inputs")
    run.add_argument("--strict", action="store_true", help="exit 2 on a comparison difference")
    for sub in (prep, run):
        sub.add_argument("--days", nargs="+", help="eligible local YYYY-MM-DD dates")
        sub.add_argument("--seeds", type=int, nargs="+", help="one or more of 20260326–20260330")
        sub.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "solve":
        if args.banks.resolve() == args.output.resolve():
            parser.error("use separate bank and solve directories")
        for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "BLIS"):
            os.environ[key + "_NUM_THREADS"] = "1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from annual import solve

    try:
        days, seeds, tracks = solve.cohort(args.days, args.seeds, getattr(args, "tracks", None))
        if args.stage == "prepare":
            result = solve.prepare(args.observations, args.output, days, seeds, args.refit_only)
        else:
            result = solve.solve(args.banks, args.output, days, seeds, tracks, args.allow_input_drift)
    except (ArithmeticError, KeyError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"run_annual: {exc}\n")
    print(json.dumps(result, indent=2))
    if args.stage == "solve" and args.strict and not result["all_match"]:
        parser.exit(2, "comparison differences reported in summary.json and comparison.csv\n")


if __name__ == "__main__":
    main()
