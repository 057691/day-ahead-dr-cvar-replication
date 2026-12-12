import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dispatch import case
from dispatch.geometry import canonical_bank
from dispatch.identity import compact_json
from scenarios.calendar import hash_payload

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("A", "w", "stress", "p", "b", "delta_t_h")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def index():
    with (ROOT / "data/sources/annual_bank_fingerprints.csv").open(encoding="ascii") as stream:
        rows = list(csv.DictReader(stream))
    keys = {(r["day"], int(r["seed"])): r for r in rows}
    if len(keys) != len(rows):
        raise ValueError("duplicate annual bank fingerprint")
    return keys


def fingerprint(bank):
    """Hash the 50% bank in draw order, including duplicates."""
    resource = bank["resource"]
    mapping = bank["original_to_canonical"]
    payload = [
        bank["canonical_ids"], mapping, bank["p"].tolist(),
        resource["U_mw"].tolist(), resource["E_mwh"],
    ]
    return {
        "bank_sha256": digest(compact_json(payload)),
        "donor_sha256": digest(compact_json(bank["donor_days"])),
        "canonical_to_draw": " ".join(str(mapping.index(i)) for i in range(len(bank["p"]))),
    }


def decision_path(banks, day, seed):
    return Path(banks) / day / str(seed) / "decision"


def scaled_bank(bank, budget):
    if not 0 < budget <= 100:
        raise ValueError("expected a budget percentage in (0, 100]")
    if budget == 50:
        return bank
    resource = dict(bank["resource"])
    resource["E_mwh"] = (budget / 100.0) * (resource["E_mwh"] / 0.50)
    resource["resource_hash"] = hash_payload([resource["resource_hash"], budget])
    return dict(bank, resource=resource)


def load_bank(banks, day, seed, budget=50):
    path = decision_path(banks, day, seed)
    manifest = read(path / "manifest.json")
    for name in ("candidates.npz", "resource.json", "candidate_metadata.json"):
        if digest((path / name).read_bytes()) != manifest["files_sha256"][name]:
            raise ValueError(f"damaged decision input {path / name}")
    resource = read(path / "resource.json")
    metadata = read(path / "candidate_metadata.json")
    if not (
        manifest["target_day"] == metadata["target_day"] == resource["target_day"] == day
        and metadata["seed_payload"]["base_seed"] == seed
        and metadata["family"] == "gumbel" and metadata["window"] == 15
        and metadata["N"] == len(metadata["matched_historical_days"]) == 100
        and resource["rho"] == 0.5 and len(resource["U_mw"]) == 24
        and resource["delta_t_h"] == [1.0] * 24
        and abs(resource["E_mwh"] - 0.5 * math.fsum(resource["U_mw"])) < 1e-8
        and resource["resource_hash"] == hash_payload(
            {k: v for k, v in resource.items() if k != "resource_hash"}
        )
    ):
        raise ValueError(f"unexpected decision metadata in {path}")
    bank, hashes = case.load_bank(path / "candidates.npz", resource)
    if bank["original_N"] != 100 or any(
        hashes[key] != metadata[key + "_hash"] for key in ("A", "w", "stress")
    ):
        raise ValueError(f"inconsistent candidate arrays in {path}")
    bank["donor_days"] = metadata["matched_historical_days"]
    return scaled_bank(bank, budget)


def nearest_bits(values, low):
    """Find the nearest binary64 values with matching low bits."""
    x = np.asarray(values, dtype="<f8")
    if x.shape != low.shape or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("unexpected proxy dimensions or range")
    bits = x.view("<i8")
    delta = (low.astype(np.int64) - (bits & 0xffffffff) + 2**31) % 2**32 - 2**31
    corrected = (bits + delta).astype("<i8").view("<f8")
    error = float(np.max(np.abs(corrected - x)))
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError("proxy refit outside the absolute precision allowance")
    return corrected, error


def precision_index():
    with np.load(ROOT / "data/annual/donor_proxies.npz", allow_pickle=False) as hints:
        proxies = dict(zip(hints["donor_days"], hints["proxy_low32"], strict=True))
        limits = dict(zip(hints["days"], hints["limit_low32"], strict=True))
    return proxies, limits


def prepare(observations, output, days, seeds, refit_only=False):
    from scenarios import fitting, generation, training

    study = read(ROOT / "config/study.json")
    design = study["selected_scenario_model"]
    reference = index()
    source_sha = training.sha256_file(observations)
    original = read(ROOT / "data/sources/input_fingerprints.json")
    context = fitting.fit_proxy_variant(
        training.load_observations(observations), training.proxy_world(),
        spec=study["proxy_configuration"],
    )
    snapshot, scenario = context["snapshot"], context["scenario"]
    prepared = generation.prepare_candidate_library(snapshot, scenario)
    ready = design["selection_ready_at"]
    if not refit_only:
        proxies, limits = precision_index()
    max_error = {"A": 0.0, "stress": 0.0, "U_mw": 0.0}
    count = 0
    exact = 0
    matched = 0
    for day in days:
        resource = training.common_resource(snapshot, day, selection_ready=ready)
        if not refit_only:
            upper, error = nearest_bits(resource["U_mw"], limits[day])
            max_error["U_mw"] = max(max_error["U_mw"], error)
            resource["U"] = resource["U_mw"] = upper.tolist()
            resource["E"] = resource["E_mwh"] = 0.5 * math.fsum(resource["U_mw"])
            resource.pop("resource_hash")
            resource["resource_hash"] = hash_payload(resource)
        for seed in seeds:
            candidate = generation.generate_candidates(
                snapshot, scenario, day, family=design["family"], window=design["window_days"],
                base_seed=seed, N=design["n_draws"], selection_ready=ready, prepared=prepared,
            )
            metadata = candidate["metadata"]
            donors = metadata["matched_historical_days"]
            ref = reference[day, seed]
            same_order = digest(compact_json(donors)) == ref["donor_sha256"]
            matched += int(same_order)
            if not refit_only:
                if not same_order:
                    raise ValueError(f"donor sequence differs for {day}/{seed}, use --refit-only")
                low = np.stack([proxies[d] for d in donors], axis=-1)
                for field, target in zip(("A", "stress"), low, strict=True):
                    candidate[field], error = nearest_bits(candidate[field], target)
                    max_error[field] = max(max_error[field], error)
                    metadata[field + "_hash"] = training.array_hash(candidate[field])
                metadata.pop("scenario_hash")
                metadata["scenario_hash"] = hash_payload(metadata)
            bank = canonical_bank(
                candidate["A"], candidate["w"], candidate["stress"], candidate["p"], resource
            )
            bank["donor_days"] = donors
            fp = fingerprint(bank)
            same = fp["bank_sha256"] == ref["bank_sha256"]
            exact += int(same)
            if not refit_only and not same:
                raise ValueError(
                    f"ordered inputs differ for {day}/{seed}, check observations or use "
                    "--refit-only in a separate output directory"
                )
            path = decision_path(output, day, seed)
            manifest = {
                "target_day": day, "seed": seed, "observations_sha256": source_sha,
                "refit_only": refit_only, **fp,
            }
            if (path / "manifest.json").exists():
                old = read(path / "manifest.json")
                if any(old.get(k) != v for k, v in manifest.items()):
                    raise ValueError(f"different prepared inputs already exist at {path}")
                if fingerprint(load_bank(output, day, seed)) != fp:
                    raise ValueError(f"stale bank at {path}")
            else:
                path.mkdir(parents=True, exist_ok=True)
                case.write_json(path / "resource.json", resource)
                case.write_json(path / "candidate_metadata.json", metadata)
                np.savez_compressed(path / "candidates.npz", **{k: candidate[k] for k in FIELDS})
                manifest["files_sha256"] = {
                    k: digest((path / k).read_bytes())
                    for k in ("resource.json", "candidate_metadata.json", "candidates.npz")
                }
                case.write_json(path / "manifest.json", manifest)
            count += 1
    result = {
        "groups": count, "exact_bank_matches": exact, "donor_order_matches": matched,
        "observations_sha256": source_sha,
        "training_inputs_match": (
            snapshot["metadata"]["training_observation_hash"]
            == original["training_observation_pandas_hash"]
        ),
        "training_days": snapshot["metadata"]["training_days"],
        "precision_correction_max_abs": None if refit_only else max_error,
    }
    case.write_json(Path(output) / "preparation.json", result)
    return result
