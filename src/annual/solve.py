from collections import Counter
import csv
import json
import os
from pathlib import Path

import numpy as np

from dispatch import case, optimization, selection
from dispatch.risk import commitment_residuals
from .solve_inputs import (
    ROOT, digest, fingerprint, index, load_bank, prepare as prepare, read, scaled_bank,
)


def subset(available, values, field):
    if values is None:
        return list(available)
    if not values or len(set(values)) != len(values) or set(values) - set(available):
        raise ValueError(f"unknown or duplicate {field}: {values}")
    return [x for x in available if x in values]


def cohort(days=None, seeds=None, tracks=None):
    cfg = read(ROOT / "config/annual.json")
    with np.load(ROOT / "data/annual/schedules.npz", allow_pickle=False) as z:
        dates = z["days"].tolist()
        if not (
            len(set(dates)) == len(dates) == cfg["registered_days"] == 354
            and z["seeds"].tolist() == cfg["seeds"]
            and z["tracks"].tolist() == cfg["tracks"]
            and z["methods"].tolist() == list(optimization.METHODS)
            and z["hours"].tolist() == list(range(24))
            and z["plans_mw"].shape == (len(cfg["tracks"]), 354, 5, 4, 24)
        ):
            raise ValueError("unexpected schedule axes")
    if set(index()) != {(d, s) for d in dates for s in cfg["seeds"]}:
        raise ValueError("incomplete annual decision index")
    return (
        subset(dates, days, "day"), subset(cfg["seeds"], seeds, "seed"),
        subset(cfg["tracks"], tracks, "track"),
    )


def settings():
    annual = read(ROOT / "config/annual.json")
    cfg, model = case.read_settings(ROOT / "config/dispatch.json")
    if not (
        list(model["coefficients"]) == annual["solver"]["coefficients"]
        and all(cfg["solver"][k] == annual["solver"][k] for k in (
            "time_limit_s", "max_cuts", "gap_rel", "gap_abs"
        ))
        and cfg["selection"]["representatives"] == annual["selection"]["K"] == 24
        and cfg["selection"]["timeout_s"] == annual["selection"]["selection_limit_seconds"]
        and cfg["solver"]["threads"] == annual["selection"]["solver_threads"] == 1
        and set(annual["methods"]) == set(optimization.METHODS)
    ):
        raise ValueError("case and annual configurations disagree")
    return annual, cfg, model


def solve_group(bank, cfg, model, annual):
    solver = dict(cfg["solver"])
    chosen = selection.select(bank, cfg["selection"], model, solver)
    support = {k: chosen[k] for k in ("status", "medoids", "q", "lp_count", "elapsed_s")}
    med = chosen["medoids"]
    A, w, p = bank["A"][:, med], bank["w"][:, med], chosen["q"]
    resource = bank["resource"]
    policies = {}
    for method in optimization.METHODS:
        answer = optimization.solve_policy(
            A, w, p, resource, method, model, solver
        )
        if not answer["certified"] or not answer["feasible"]:
            raise ArithmeticError(f"{method} was not certified: {answer['native_status']}")
        if any(answer[k] != annual["methods"][method][k] for k in ("beta", "gamma", "eta")):
            raise ValueError(f"{method} risk parameters disagree with the annual study")
        policies[method] = {
            k: answer[k] for k in (
                "commitment_mw", "status", "certified", "feasible", "lower_bound",
                "upper_bound", "cut_count", "elapsed_s", "problem_sha256", "physical_certificate",
            )
        }
    return {
        "resource_hash": resource["resource_hash"], "canonical_ids": bank["canonical_ids"],
        "E_mwh": resource["E_mwh"], "selection": support,
        "policies": policies,
    }


def checksum(record):
    raw = json.dumps(
        record, sort_keys=True, separators=(",", ":"), allow_nan=False, default=case.json_default
    )
    return digest(raw.encode())


def run_key(cfg, model, annual):
    files = [Path(__file__), Path(__file__).with_name("solve_inputs.py")]
    files += sorted((ROOT / "src/dispatch").glob("*.py"))
    return checksum([cfg, model, annual, [digest(f.read_bytes()) for f in files]])


def verify(record, identity, bank):
    data = dict(record)
    claimed = data.pop("checksum")
    if checksum(data) != claimed or any(data[k] != v for k, v in identity.items()):
        raise ValueError("stale or altered checkpoint, select a new output directory")
    resource = bank["resource"]
    if (
        record["canonical_ids"] != bank["canonical_ids"]
        or record["resource_hash"] != resource["resource_hash"]
        or record["E_mwh"] != resource["E_mwh"]
        or set(record["policies"]) != set(optimization.METHODS)
    ):
        raise ValueError("inconsistent checkpoint inputs")
    mw_limit = 1e-6 * max(1.0, float(np.max(resource["U_mw"])))
    mwh_limit = 1e-6 * max(1.0, resource["E_mwh"])
    for item in record["policies"].values():
        res = commitment_residuals(
            item["commitment_mw"], resource["U_mw"], resource["E_mwh"], resource["delta_t_h"]
        )
        if not (
            item["certified"] and item["feasible"] and item["status"] == "issued"
            and item["lower_bound"] <= item["upper_bound"]
            and max(res["lower_mw"], res["upper_mw"]) <= mw_limit
            and max(res["energy_mwh"], res.get("equality_mwh", 0.0)) <= mwh_limit
        ):
            raise ArithmeticError("uncertified or infeasible checkpoint")


def compare_selection(record, ref, reps, d, s):
    if record["selection"] is None:
        return None
    if record["donor_sha256"] != ref["donor_sha256"]:
        return "different_donors"
    b = reps["budget_pct"].tolist().index(int(record["track"].split("_")[1]))
    size = int(reps["selected_count"][b, d, s])
    ids = reps["medoid_index"][b, d, s, :size]
    probs = reps["nominal_probability"][b, d, s, :size]

    def by_draw(mapping, medoids, weights):
        draws = list(map(int, mapping.split()))
        return {draws[i]: float(w) for i, w in zip(medoids, weights, strict=True)}

    expected = by_draw(ref["canonical_to_draw"], ids, probs)
    sel = record["selection"]
    actual = by_draw(record["canonical_to_draw"], sel["medoids"], sel["q"])
    if actual.keys() != expected.keys():
        return "different_support"
    return "match" if all(abs(actual[k] - expected[k]) <= 1e-12 for k in actual) else "different_mass"


def solve(banks, output, days, seeds, tracks, allow_input_drift=False):
    annual, cfg, model = settings()
    version = run_key(cfg, model, annual)
    refs = index()
    tol = annual["tolerance"]
    with np.load(ROOT / "data/annual/schedules.npz", allow_pickle=False) as z:
        dates = z["days"].tolist()
        plans = z["plans_mw"]
    with np.load(ROOT / "data/annual/representatives.npz", allow_pickle=False) as z:
        reps = {k: z[k] for k in z.files}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    selections = Counter()
    maximum = 0.0
    comparison = output / "comparison.partial.csv"
    with comparison.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "day", "seed", "track", "method", "input_match", "selection",
            "max_hourly_abs_mw", "l1_mwh", "within_tolerance",
        ))
        for day in days:
            d = dates.index(day)
            for seed in seeds:
                s = annual["seeds"].index(seed)
                ref = refs[day, seed]
                base = load_bank(banks, day, seed)
                fp = fingerprint(base)
                same = all(fp[k] == ref[k] for k in fp)
                if not same and not allow_input_drift:
                    raise ValueError(f"input drift for {day}/{seed}, see --allow-input-drift")
                counts["exact_banks"] += int(same)
                for track in tracks:
                    t = annual["tracks"].index(track)
                    budget = int(track.split("_")[1])
                    bank = scaled_bank(base, budget)
                    path = output / "groups" / day / str(seed) / (track + ".json")
                    key = dict(day=day, seed=seed, track=track, run_sha256=version, **fp)
                    if not path.exists():
                        try:
                            record = {**key, **solve_group(bank, cfg, model, annual)}
                            record["checksum"] = checksum(record)
                            verify(record, key, bank)
                            case.write_json(path, record)
                            counts["new"] += 1
                        except (ValueError, RuntimeError, ArithmeticError, TimeoutError) as exc:
                            raise RuntimeError(f"{day}/{seed}/{track}: {exc}") from exc
                    else:
                        counts["resumed"] += 1
                    record = read(path)
                    verify(record, key, bank)
                    selection_result = compare_selection(record, ref, reps, d, s)
                    if selection_result:
                        selections[selection_result] += 1
                    for m, method in enumerate(optimization.METHODS):
                        x = np.array(record["policies"][method]["commitment_mw"])
                        reference = plans[t, d, s, m]
                        error = abs(x - reference)
                        match = np.allclose(x, reference, atol=tol["absolute"], rtol=tol["relative"])
                        maximum = max(maximum, float(error.max()))
                        counts["compared"] += 1
                        counts["matched"] += int(match)
                        writer.writerow((
                            day, seed, track, method, same, selection_result,
                            error.max(), error.sum(), bool(match),
                        ))
                stream.flush()
                print(f"{day}/{seed}: {counts['compared']} schedules compared", flush=True)
    os.replace(comparison, output / "comparison.csv")
    result = {
        "days": days, "seeds": seeds, "tracks": tracks, "run_sha256": version,
        "new_groups": counts["new"], "resumed_groups": counts["resumed"],
        "exact_banks": counts["exact_banks"], "banks": len(days) * len(seeds),
        "compared": counts["compared"], "matched": counts["matched"],
        "max_hourly_abs_mw": maximum, "selection_counts": dict(selections),
        "tolerance": tol, "complete_annual_grid": counts["compared"] == plans.size // 24,
        "all_match": (
            counts["matched"] == counts["compared"] and counts["exact_banks"] == len(days)*len(seeds)
            and not set(selections) - {"match"}
        ),
    }
    case.write_json(output / "summary.json", result)
    return result
