"""Tail-weighted p-median selection with swaps."""
import math
import time

import numpy as np
from scipy.spatial.distance import cdist

from . import geometry
from .models import environment, gurobi, losses, nominal_probe, nominal_risk, remaining_seconds


def active_tail(loss, p, k, beta, protect_divisor):
    remaining = 1.0 - beta
    for i in np.argsort(-loss, kind="stable"):
        if p[i] > 0:
            remaining -= min(float(p[i]), remaining)
            threshold = float(loss[i])
            if remaining <= 1e-15:
                break
    epsilon = 1e-7 * max(1.0, float(np.max(loss)))
    mask = loss >= threshold - epsilon
    flat = float(np.ptp(loss)) <= epsilon
    aligned = np.where(abs(loss - threshold) <= epsilon, threshold, loss)
    ranking = sorted(np.flatnonzero(mask), key=lambda i: (-float(aligned[i]), -float(p[i]), int(i)))
    protected = [] if flat else [int(i) for i in ranking[: k // protect_divisor]]
    return threshold, mask, flat, protected


def distances(bank, loss_profile, daily_losses, tail_threshold):
    p = bank["p"]
    path = geometry._weighted_features(
        np.concatenate(tuple(bank[key].T for key in ("w", "A", "stress")), axis=1), p
    )
    peak_exposure = (bank["resource"]["peak_flag"][:, None] * bank["w"]).T
    sensitive = geometry._weighted_features(
        np.concatenate((loss_profile.T, peak_exposure), axis=1), p
    )
    excess = np.maximum(0.0, daily_losses - tail_threshold)
    components = cdist(path, path), abs(excess[:, None] - excess), cdist(sensitive, sensitive)
    return sum(geometry._normalized_distance(d, p) for d in components)


def pmedian(distance, p, tail_mask, flat, protected, settings, solver, env, deadline):
    gp = gurobi()
    n = len(p)
    mass = p if flat else p * np.where(tail_mask, settings["tail_mass_multiplier"], 1.0)
    with gp.Model(env=env) as model:
        model.Params.Threads = solver["threads"]
        model.Params.Seed = solver["seed"]
        model.Params.MIPGap = settings["pmedian_gap"]
        model.Params.TimeLimit = min(settings["pmedian_timeout_s"], remaining_seconds(deadline))
        support = model.addVars(n, vtype=gp.GRB.BINARY)
        costs = {(i, j): float(mass[i] * distance[i, j]) for i in range(n) for j in range(n)}
        assigned = model.addVars(n, n, lb=0.0, ub=1.0, obj=costs)
        model.addConstr(support.sum() == settings["representatives"])
        model.addConstrs(assigned.sum(i, "*") == 1 for i in range(n))
        model.addConstrs(assigned[i, j] <= support[j] for i in range(n) for j in range(n))
        for i in protected:
            support[i].LB = 1.0
        model.optimize()
        if model.SolCount == 0:
            raise ArithmeticError(f"p-median has no incumbent (Gurobi code {model.Status})")
        medoids = np.array([i for i in range(n) if support[i].X > 0.5], dtype=int)
        certificate = {
            "gurobi_status": int(model.Status),
            "relative_gap": float(model.MIPGap),
            "lower_bound": float(model.ObjBound),
            "upper_bound": float(model.ObjVal),
            "solver_runtime_s": float(model.Runtime),
        }
    if (
        len(medoids) != settings["representatives"]
        or certificate["relative_gap"] > settings["pmedian_gap"]
    ):
        raise ArithmeticError("p-median missed the required support size or certified gap")
    return medoids, certificate


def select(bank, settings, model, solver, *, score_weights=None):
    weights = np.asarray(
        settings["score_weights"] if score_weights is None else score_weights, dtype=float
    )
    if weights.shape != (6,) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("six finite nonnegative selection weights are required")
    w_value, w_schedule, w_tail, w_mass, w_lag, w_distance = map(float, weights)
    p = bank["p"]
    ids = np.arange(len(p))
    k = settings["representatives"]
    if k <= 0:
        raise ValueError("representative count must be positive")
    if len(p) <= k:
        return {
            "status": "bypassed",
            "medoids": ids,
            "canonical_ids": bank["canonical_ids"],
            "q": p.copy(),
            "assignments": ids.copy(),
            "lp_count": 0,
            "elapsed_s": 0.0,
            "score_weights": weights,
            "protected": [],
            "nominal_probes": [],
            "swap_rounds": [],
        }

    start = time.perf_counter()
    deadline = start + settings["timeout_s"]
    beta, gamma = model["beta"], model["gamma"]
    probes = []
    with environment(solver["threads"]) as env:

        def probe(medoids, q):
            if len(probes) >= 2 + settings["swap_rounds"] * settings["swaps_per_round"]:
                raise ArithmeticError("nominal LP budget exhausted")
            answer = nominal_probe(bank, medoids, q, env, solver, model, deadline)
            probes.append(answer)
            return answer

        reference = probe(ids, p)
        x_reference = reference["x"]
        recourse = losses(x_reference, bank, model["coefficients"])
        loss = recourse["loss_total"]
        objective_reference, tail_reference = nominal_risk(loss, p, beta, gamma)
        threshold, mask, flat, protected = active_tail(
            loss, p, k, beta, settings["protected_fraction_denominator"]
        )
        distance = distances(bank, recourse["loss_profile"], loss, threshold)
        medoids, mip_certificate = pmedian(
            distance, p, mask, flat, protected, settings, solver, env, deadline
        )
        lag = np.stack([geometry._lag1_columns(bank[s])[0] for s in ("w", "stress", "A")])
        target_lag = lag @ p
        tail_mass = p[mask].sum()

        def geometry_score(support):
            assigned, q = geometry.assign(distance, support, p)
            lost_tail = (
                0.0 if flat else w_mass * (1.0 - p[support][mask[support]].sum() / tail_mass)
            )
            lag_error = w_lag * float(np.mean(abs(target_lag - lag[:, support] @ q)))
            distance_error = w_distance * math.log1p(float(p @ distance[ids, assigned]))
            return q, (lost_tail, lag_error, distance_error)

        def exact_score(support):
            q, fixed = geometry_score(support)
            answer = probe(support, q)
            daily_losses = losses(answer["x"], bank, model["coefficients"])["loss_total"]
            objective, tail = nominal_risk(daily_losses, p, beta, gamma)
            lower = reference["lower_bound"]
            if objective < lower - 1e-9 * max(1.0, abs(lower)):
                raise ArithmeticError("candidate objective is below the full-support lower bound")
            relative_objective = max(0.0, objective - objective_reference) / max(
                1.0, abs(objective_reference)
            )
            relative_plan = float(np.mean(abs(answer["x"] - x_reference))) / max(
                1.0, float(np.mean(abs(x_reference)))
            )
            relative_tail = abs(tail - tail_reference) / max(1.0, abs(tail_reference))
            terms = (
                w_value * relative_objective,
                w_schedule * relative_plan,
                w_tail * relative_tail,
                *fixed,
            )
            return {
                "medoids": support,
                "score": sum(terms),
                "components": terms,
                "probe": len(probes) - 1,
            }

        best = exact_score(medoids)
        initial = best
        rounds = []
        for _ in range(settings["swap_rounds"]):
            remaining_seconds(deadline)
            candidates = []
            for removed in np.setdiff1d(medoids, protected):
                retained = medoids[medoids != removed].tolist()
                for added in np.setdiff1d(ids, medoids):
                    support = np.asarray(sorted([*retained, int(added)]))
                    q, fixed = geometry_score(support)
                    objective, tail = nominal_risk(loss[support], q, beta, gamma)
                    prescore = (
                        w_value
                        * (
                            abs(objective - objective_reference)
                            / max(1.0, abs(objective_reference))
                        )
                        + w_tail * (abs(tail - tail_reference) / max(1.0, abs(tail_reference)))
                        + sum(fixed)
                    )
                    candidates.append((prescore, tuple(support.tolist())))
            shortlist = sorted(candidates)[: settings["swaps_per_round"]]
            tested = [dict(exact_score(np.asarray(m)), prescore=score) for score, m in shortlist]
            winner = (
                min(tested, key=lambda a: (a["score"], tuple(a["medoids"]))) if tested else best
            )
            accept = best["score"] - winner["score"] > settings["minimum_improvement"]
            rounds.append({"prescreened": len(candidates), "tested": tested, "accepted": accept})
            if not accept:
                break
            best, medoids = winner, winner["medoids"]
        assigned, q = geometry.assign(distance, medoids, p)
    remaining_seconds(deadline)
    if (
        len(set(medoids)) != k
        or not set(protected) <= set(medoids)
        or np.any(q <= 0)
        or abs(sum(q) - 1.0) > 1e-12
        or not np.array_equal(assigned[medoids], medoids)
    ):
        raise ArithmeticError("invalid representative set or probability assignment")
    return {
        "status": "selected",
        "medoids": medoids,
        "canonical_ids": [bank["canonical_ids"][i] for i in medoids],
        "q": q,
        "assignments": assigned,
        "protected": protected,
        "lp_count": len(probes),
        "pmedian_certificate": mip_certificate,
        "initial": initial,
        "swap_rounds": rounds,
        "score_weights": weights,
        "nominal_probes": probes,
        "elapsed_s": time.perf_counter() - start,
    }
