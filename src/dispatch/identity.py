import hashlib
import json

import numpy as np


def compact_json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def array_record(values):
    array = np.array(values, dtype="<f8", order="C", copy=True)
    if not np.isfinite(array).all():
        raise ValueError("nonfinite value in the dispatch inputs")
    array[array == 0.0] = 0.0
    description = {"dtype": "<f8", "shape": list(array.shape), "order": "C"}
    header = compact_json(description)
    record = len(header).to_bytes(8, "big") + header + array.tobytes(order="C")
    return {**description, "sha256": hashlib.sha256(record).hexdigest()}


def problem_identity(data, beta, gamma, eta, equal_commitment=None):
    resource = data["resource"]
    fields = {
        "A_hour_scenario": data["A"],
        "w_hour_scenario": data["w"],
        "p_scenario": data["p"],
        "U_mw": resource["U_mw"],
        "E_mwh": resource["E_mwh"],
        "delta_t_h": resource["delta_t_h"],
        "peak_flag": resource["peak_flag"],
        "loss_coefficients": data["coefficients"],
        "beta_gamma_eta": [beta, gamma, eta],
    }
    if equal_commitment is not None:
        fields["equal_commitment_mwh"] = equal_commitment
    manifest = {
        "schema": "mean-cvar-kl-ordered-f64-v1",
        "hours": data["A"].shape[0],
        "scenarios": data["A"].shape[1],
        "equal_commitment_enabled": equal_commitment is not None,
        "arrays": {key: array_record(value) for key, value in fields.items()},
    }
    return hashlib.sha256(compact_json(manifest)).hexdigest()
