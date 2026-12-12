"""Fit the proxy and copula and draw a day-ahead library from local observations."""
import argparse
import json
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scenarios import fitting, generation, training


def write_json(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def build(observations, day, seed, output, generator="selected"):
    config = json.loads((ROOT / "config/study.json").read_text(encoding="utf-8"))
    design = config["selected_scenario_model"]
    observed = training.load_observations(observations)
    context = fitting.fit_proxy_variant(
        observed, training.proxy_world(), spec=config["proxy_configuration"]
    )
    snapshot, model = context["snapshot"], context["scenario"]
    ready = design["selection_ready_at"]
    candidate = generation.generate_candidates(
        snapshot,
        model,
        day,
        family=design["family"] if generator == "selected" else generator,
        window=design["window_days"],
        base_seed=seed,
        N=design["n_draws"],
        selection_ready=ready,
    )
    resource = training.common_resource(snapshot, day, selection_ready=ready)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "candidates.npz",
        **{k: candidate[k] for k in ("A", "w", "stress", "p", "b", "delta_t_h")},
    )
    write_json(output / "resource.json", resource)
    write_json(output / "draws.json", candidate["metadata"]["matched_historical_days"])
    hashes = {
        k: hashlib.sha256(np.ascontiguousarray(candidate[k], dtype="<f8").tobytes()).hexdigest()
        for k in ("A", "w", "stress")
    }
    summary = {
        "day": day,
        "seed": seed,
        "training_days": snapshot["metadata"]["training_days"],
        "training_rows": snapshot["metadata"]["training_rows"],
        "array_sha256": hashes,
        "training_observation_hash": snapshot["metadata"]["training_observation_hash"],
    }
    summary["generator"] = design["family"] if generator == "selected" else generator
    if generator == "selected" and day == config["case"]["day"] and seed == config["case"]["seed"]:
        case = ROOT / "data/case"
        donors = pd.read_csv(case / "draws.csv").sort_values("draw_index").donor_day.to_list()
        table = pd.read_csv(case / "donor_proxies.csv", float_precision="round_trip")
        errors = {}
        for name, field in (("A", "D_max_hourly"), ("stress", "stress_hourly")):
            archived = table.pivot(index="donor_day", columns="hour_start_ny", values=field).loc[
                donors
            ]
            errors[name] = float(np.max(np.abs(archived.to_numpy().T - candidate[name])))
        summary["matched_donor_order"] = (
            list(candidate["metadata"]["matched_historical_days"]) == donors
        )
        summary["max_absolute_proxy_differences"] = errors
        summary["byte_identical_to_frozen_case"] = hashes == config["case"]["array_sha256"]
        summary["within_case_tolerance"] = (
            summary["matched_donor_order"]
            and hashes["w"] == config["case"]["array_sha256"]["w"]
            and max(errors.values()) <= 1e-8
        )
    write_json(output / "fit_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--day", default="2025-08-20")
    parser.add_argument("--seed", default=20260329, type=int)
    parser.add_argument(
        "--generator", choices=("selected", "direct_historical"), default="selected"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.observations, args.day, args.seed, args.output, args.generator), indent=2
        )
    )


if __name__ == "__main__":
    main()
