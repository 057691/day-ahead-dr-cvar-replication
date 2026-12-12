"""Download Central Park station or supplementary weather to a local file."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from market.weather import fetch_period


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("iem", "open-meteo"), required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = fetch_period(args.start, args.end, args.source, cache=args.output.parent / ".weather")
    frame.to_csv(args.output)
    print(f"{args.source}: {len(frame)} observations written to {args.output}")


if __name__ == "__main__":
    main()
