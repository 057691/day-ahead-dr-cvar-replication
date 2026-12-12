"""Rebuild the inputs for Figures 3 and 4."""

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from experiments import diagnostics, reduction, tail

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    joint = modes.add_parser("tail", help="fit the copulas for Figure 3")
    joint.add_argument("--observations", type=Path, required=True)
    scores = modes.add_parser("reduction", help="compare the selectors in Figure 4")
    scores.add_argument("--banks", type=Path, required=True)
    scores.add_argument("--solutions", type=Path, help="K24_50 results from run_annual.py")
    scores.add_argument("--days", nargs="+", help="operating dates in YYYY-MM-DD format")
    for cmd in (joint, scores):
        cmd.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dates = diagnostics.register(ROOT)
    if args.mode == "tail":
        context = diagnostics.fit(ROOT, args.observations, dates)
        result = tail.run(context, dates["validation"], args.output)
    else:
        days = diagnostics.choose_days(dates["evaluation"], args.days)
        result = reduction.run(ROOT, args.banks, args.solutions, days, args.output)
    path = args.output / "summary.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
