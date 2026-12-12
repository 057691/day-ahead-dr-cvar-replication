import hashlib
import math

import numpy as np

from .risk import validate_probabilities, validate_resource


def canonical_bank(A, w, stress, p, resource):
    arrays = [np.asarray(x, dtype=float) for x in (A, w, stress)]
    A, w, stress = arrays
    p = validate_probabilities(p)
    if A.ndim != 2 or any(x.shape != A.shape for x in arrays) or A.shape[1] != len(p):
        raise ValueError("A/w/stress must share [hour, scenario] shape with p")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in arrays):
        raise ValueError("scenario fields must be finite and nonnegative")
    res = validate_resource(
        resource["U_mw"], resource["E_mwh"], resource["delta_t_h"], resource["peak_flag"]
    )
    if len(res["U_mw"]) != A.shape[0] or not resource.get("resource_hash"):
        raise ValueError("common resource shape/hash missing")
    res["resource_hash"] = resource["resource_hash"]
    records = {}
    raw_keys = []
    for s in range(len(p)):
        path = np.concatenate((A[:, s], w[:, s], stress[:, s], res["peak_flag"], res["delta_t_h"]))
        path[path == 0] = 0.0  # Hash signed zeros identically.
        key = A.shape[0].to_bytes(4, "little") + path.astype("<f8").tobytes()
        raw_keys.append(key)
        if p[s] > 0:
            records.setdefault(key, {"representative": s, "masses": []})["masses"].append(
                float(p[s])
            )
    keys = sorted(records, key=lambda key: (hashlib.sha256(key).hexdigest(), key))
    ids = [hashlib.sha256(key).hexdigest() for key in keys]
    if len(set(ids)) != len(ids):
        raise ArithmeticError("canonical digest collision")
    indexes = [records[key]["representative"] for key in keys]
    weights = validate_probabilities([math.fsum(records[key]["masses"]) for key in keys])
    lookup = {key: i for i, key in enumerate(keys)}
    return {
        "A": A[:, indexes].copy(),
        "w": w[:, indexes].copy(),
        "stress": stress[:, indexes].copy(),
        "p": weights,
        "resource": res,
        "canonical_ids": ids,
        "original_to_canonical": [lookup.get(key, -1) for key in raw_keys],
        "original_zero_weight_indices": np.flatnonzero(p == 0).tolist(),
        "original_N": len(p),
        "N_positive_unique": len(indexes),
    }


def _weighted_features(values, p):
    mean = p @ values
    centered = values - mean
    variance = p @ (centered * centered)
    active = np.any(values != values[0], axis=0) & (variance > 0)
    return centered[:, active] / np.sqrt(variance[active])


def _normalized_distance(distance, p):
    pair_weights = np.outer(p, p)
    positive = distance > 0
    if not positive.any():
        return np.zeros_like(distance)
    values, weights = distance[positive], pair_weights[positive]
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    index = min(
        int(np.searchsorted(cumulative, math.fsum(weights.tolist()) / 2.0, side="left")),
        len(order) - 1,
    )
    return distance / values[order[index]]


def assign(distance, medoids, p):
    medoids = np.asarray(sorted(medoids), dtype=int)
    positions = np.argmin(distance[:, medoids], axis=1)
    assignments = medoids[positions]
    assignments[medoids] = medoids  # Medoids keep their own clusters on ties.
    weights = np.array([math.fsum(p[assignments == m].tolist()) for m in medoids])
    if np.any(weights <= 0):
        raise ArithmeticError("empty representative on positive canonical support")
    return assignments, validate_probabilities(weights)


def _lag1_columns(values):
    output = []
    constant = 0
    for row in values.T:
        left, right = row[:-1] - np.mean(row[:-1]), row[1:] - np.mean(row[1:])
        norm = float(np.linalg.norm(left) * np.linalg.norm(right))
        if norm == 0:
            constant += 1
            output.append(0.0)
        else:
            output.append(float(left @ right / norm))
    return np.asarray(output), constant
