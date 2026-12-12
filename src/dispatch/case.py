import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .geometry import canonical_bank
from .optimization import METHODS, solve_policy
from .risk import proxy_recourse
from .selection import select


def read_settings(path):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = cfg["model"]
    coefficients = raw["loss_coefficients"]
    model = {
        "beta": raw["beta"],
        "gamma": raw["gamma"],
        "eta": raw["eta"],
        "coefficients": tuple(coefficients[key] for key in ("shortfall", "idle", "peak_shortfall")),
    }
    return cfg, model


def load_bank(path, resource):
    with np.load(path, allow_pickle=False) as archive:
        missing = {"A", "w", "stress", "p"} - set(archive.files)
        if missing:
            raise ValueError(f"candidate archive is missing: {', '.join(sorted(missing))}")
        arrays = {key: np.asarray(archive[key], dtype=float) for key in ("A", "w", "stress", "p")}
        for field, key in (("b", "peak_flag"), ("delta_t_h", "delta_t_h")):
            if field in archive.files and not np.array_equal(archive[field], resource[key]):
                raise ValueError(f"candidate {field} disagrees with the common resource")
    hashes = {
        key: hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()
        for key, values in arrays.items()
    }
    return canonical_bank(**arrays, resource=resource), hashes


def read_evaluation(path, date, hours):
    required = {
        "date": ("day", "date"),
        "hour": ("HB", "hour", "hour_start_ny"),
        "load": ("RT_Load_hourly", "load_mw"),
        "capacity": ("D_max_hourly", "availability_mw"),
        "exposure": ("spread_pos_hourly", "positive_spread", "positive_spread_usd_per_mwh"),
    }
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = set(reader.fieldnames or ())
        keys = {}
        for field, choices in required.items():
            matched = [name for name in choices if name in columns]
            if len(matched) != 1:
                raise ValueError(
                    f"evaluation needs one {field} column from {choices}; found {matched}"
                )
            keys[field] = matched[0]
        rows = [row for row in reader if row[keys["date"]] == date]
    rows.sort(key=lambda row: int(row[keys["hour"]]))
    if [int(row[keys["hour"]]) for row in rows] != list(range(hours)):
        raise ValueError(
            f"evaluation must contain one row per local hour [0,{hours - 1}] for {date}"
        )
    values = {
        field: np.asarray([float(row[keys[field]]) for row in rows])
        for field in ("load", "capacity", "exposure")
    }
    if any(not np.isfinite(value).all() or (value < 0).any() for value in values.values()):
        raise ValueError(
            "evaluation load, capacity and positive spread must be finite and nonnegative"
        )
    return values


def replay(policies, data, resource, coefficients):
    result = {}
    for method, policy in policies.items():
        if not policy["certified"]:
            raise ValueError("replay requires certified, issued commitments")
        x = np.asarray(policy["commitment_mw"])
        recourse = proxy_recourse(
            x,
            data["capacity"][:, None],
            data["exposure"][:, None],
            resource["peak_flag"],
            resource["delta_t_h"],
            c_short=coefficients[0],
            c_idle=coefficients[1],
            c_peak=coefficients[2],
        )
        delivered = recourse["delivery"][:, 0]
        result[method] = {
            "committed_mwh": float(x @ resource["delta_t_h"]),
            "delivered_mwh": float(recourse["delivery_total"][0]),
            "shortfall_mwh": float(recourse["shortfall_total"][0]),
            "peak_reduction_mw": float(data["load"].max() - (data["load"] - delivered).max()),
            "loss_points": float(recourse["loss_total"][0]),
        }
    return result


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, newline="\n"
    ) as tmp:
        temp_path = Path(tmp.name)
        try:
            json.dump(value, tmp, separators=(",", ":"), allow_nan=False, default=json_default)
            tmp.write("\n")
        except BaseException:
            tmp.close()
            temp_path.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp_path, path)
    finally:
        temp_path.unlink(missing_ok=True)


def run_case(
    candidate_path,
    config_path,
    resource_path,
    output_path,
    *,
    evaluation_path=None,
    allow_input_drift=False,
):
    cfg, model = read_settings(config_path)
    resource = json.loads(Path(resource_path).read_bytes())
    if resource["date"] != cfg["date"] or resource["budget_fraction"] != cfg["budget_fraction"]:
        raise ValueError("case date or budget fraction differs between resource and configuration")
    bank, hashes = load_bank(candidate_path, resource)
    matches = hashes == cfg["input_sha256"]
    if not matches and not allow_input_drift:
        wrong = sorted(key for key in hashes if hashes[key] != cfg["input_sha256"][key])
        raise ValueError(
            f"Input checksum mismatch: {', '.join(wrong)}. Check source dates and precision."
        )
    result = {
        "schema": "day-ahead-dispatch-case-v1",
        "date": cfg["date"],
        "seed": cfg["seed"],
        "budget_fraction": cfg["budget_fraction"],
        "matches_frozen_inputs": matches,
        "units": {"commitments": "MW", "energy": "MWh", "objective": "proxy loss points"},
        "draw_count": bank["original_N"],
        "canonical_ids": bank["canonical_ids"],
        "p": bank["p"],
        "resource": dict(resource, hour_start_ny=list(range(len(resource["U_mw"])))),
        "input_sha256": hashes,
        "solver_settings": cfg["solver"],
        "selection_settings": cfg["selection"],
        "selection": None,
        "policies": {},
    }
    try:
        selected = select(bank, cfg["selection"], model, cfg["solver"])
        result["selection"] = selected
    except (ArithmeticError, RuntimeError, TimeoutError, ValueError) as exc:
        result["selection"] = {"status": "failed", "reason": str(exc), "medoids": None, "q": None}
        result["policies"] = {
            m: {"status": "not_issued", "certified": False, "commitment_mw": None} for m in METHODS
        }
        write_json(output_path, result)
        raise RuntimeError(f"scenario selection failed: {exc}") from exc

    medoids = selected["medoids"]
    A, w = bank["A"][:, medoids], bank["w"][:, medoids]
    for method in METHODS:
        try:
            result["policies"][method] = solve_policy(
                A, w, selected["q"], bank["resource"], method, model, cfg["solver"]
            )
        except (ArithmeticError, RuntimeError, TimeoutError, ValueError) as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "failed"
            result["policies"][method] = {
                "status": status,
                "reason": str(exc),
                "certified": False,
                "commitment_mw": None,
            }
    write_json(output_path, result)
    failed = {
        m: p.get("reason", p.get("native_status", p["status"]))
        for m, p in result["policies"].items()
        if not p["certified"]
    }
    if failed:
        raise RuntimeError(f"dispatch policies without issued certificates: {failed}")
    if evaluation_path is not None:
        evaluation = read_evaluation(evaluation_path, cfg["date"], len(resource["U_mw"]))
        result["replay"] = replay(
            result["policies"], evaluation, bank["resource"], model["coefficients"]
        )
        write_json(output_path, result)
    return result
