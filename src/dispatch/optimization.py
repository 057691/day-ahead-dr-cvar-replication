"""Nominal and KL-robust dispatch."""
import math
import time

import numpy as np
from scipy import sparse

from .identity import problem_identity
from .models import bounds_and_point, environment, feasible_policy, prepare, remaining_seconds
from .risk import commitment_residuals, kl_divergence, validate_beta, validate_gamma, worst_case_kl
from .witness import certify_master


METHODS = ("DR-CVaR", "SO-CVaR", "DR-Expectation", "SO-Expectation")


def cut_master(data, cuts, beta, gamma, equal_commitment=None):
    A = data["A"]
    hours, scenarios = A.shape
    n_flow = hours * scenarios
    first_extra = hours + 2 * n_flow
    short = np.arange(hours, hours + n_flow).reshape(hours, scenarios)
    idle = np.arange(hours + n_flow, first_extra).reshape(hours, scenarios)
    nu = first_extra if gamma > 0 else None
    theta = first_extra + (1 + scenarios if gamma > 0 else 0)
    n = theta + 1
    lower = np.zeros(n)
    upper = np.zeros(n)
    U = data["resource"]["U_mw"]
    upper[:hours] = U
    upper[short.ravel()] = np.broadcast_to(U[:, None], A.shape).ravel()
    upper[idle.ravel()] = A.ravel()
    maximum_loss = float(data["loss_bound"].max())
    if nu is not None:
        upper[nu:theta] = maximum_loss
    upper[theta] = maximum_loss * ((1 - gamma) + (gamma / (1 - beta) if nu is not None else 0))
    rows, cols, coefficients, rhs = [], [], [], []

    def add(entries, right):
        i = len(rhs)
        for column, value in entries.items():
            if value != 0:
                rows.append(i)
                cols.append(int(column))
                coefficients.append(float(value))
        rhs.append(float(right))

    for h in range(hours):
        for s in range(scenarios):
            add({h: 1, short[h, s]: -1}, A[h, s])
            add({h: -1, idle[h, s]: -1}, -A[h, s])
    add(dict(enumerate(data["resource"]["delta_t_h"])), data["resource"]["E_mwh"])
    loss_matrix = sparse.lil_matrix((scenarios, n))
    for s in range(scenarios):
        for h in range(hours):
            loss_matrix[s, short[h, s]] = data["short"][h, s]
            loss_matrix[s, idle[h, s]] = data["idle"][h, s]
    loss_matrix = loss_matrix.tocsr()
    if nu is not None:
        for s in range(scenarios):
            loss_row = loss_matrix[s]
            row = dict(zip(loss_row.indices.tolist(), loss_row.data.tolist()))
            row[nu] = -1.0
            row[nu + 1 + s] = -1.0
            add(row, 0)
    c = np.zeros(n)
    c[theta] = 1
    if nu is not None:
        c[nu] = gamma
    for q in cuts:
        expected_part = np.asarray((1 - gamma) * q @ loss_matrix).ravel()
        row = {i: value for i, value in enumerate(expected_part) if value}
        if nu is not None:
            row.update({nu + 1 + s: gamma * q[s] / (1 - beta) for s in range(scenarios) if q[s]})
        row[theta] = -1.0
        add(row, 0.0)
    matrix = sparse.csr_matrix((coefficients, (rows, cols)), shape=(len(rhs), n))
    lp = {
        "c": c,
        "lower": lower,
        "upper": upper,
        "A_ub": matrix,
        "b_ub": np.asarray(rhs),
        "shape": A.shape,
        "nu_index": nu,
        "theta_index": theta,
    }
    if equal_commitment is not None:
        if not np.isfinite(equal_commitment) or not 0 <= equal_commitment <= data["resource"]["E_mwh"]:
            raise ValueError("equal commitment must be finite and in [0,E]")
        # Keep the budget row when adding the equality.
        lp["A_eq"] = matrix[2 * n_flow : 2 * n_flow + 1]
        lp["b_eq"] = np.array([equal_commitment], dtype=float)
    return lp


def feasible_cut(q, p, eta):
    if np.any(q[p == 0] != 0):
        raise ArithmeticError("adversary adds mass outside nominal support")
    if kl_divergence(q, p) <= eta:
        return np.array(q, dtype=float, copy=True)
    for mixing in (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 0.01, 1.0):
        repaired = (1 - mixing) * q + mixing * p
        if kl_divergence(repaired, p) <= eta:
            return repaired
    raise ArithmeticError("no KL-feasible cut distribution")


def solve_policy(A, w, p, resource, method, model, solver, *, equal_commitment=None):
    if method not in METHODS:
        raise ValueError(f"unknown dispatch policy {method}")
    if not isinstance(solver["max_cuts"], int) or solver["max_cuts"] < 1:
        raise ValueError("max_cuts must be a positive integer")
    limit = solver["time_limit_s"]
    if (limit is not None and (not np.isfinite(limit) or limit <= 0)) or not all(
        np.isfinite(solver[key]) and solver[key] > 0
        for key in ("gap_abs", "lp_tolerance")
    ):
        raise ValueError("time_limit_s, gap_abs and lp_tolerance must be finite and positive")
    if not np.isfinite(solver["gap_rel"]) or solver["gap_rel"] < 0:
        raise ValueError("gap_rel must be finite and nonnegative")
    beta = validate_beta(model["beta"])
    gamma = validate_gamma(model["gamma"]) if "CVaR" in method else 0.0
    eta = float(model["eta"]) if method.startswith("DR-") else 0.0
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("the KL radius must be finite and nonnegative")
    start = time.perf_counter()
    deadline = start + limit if limit is not None else None
    data = prepare(A, w, p, resource, model["coefficients"])
    p = data["p"]
    cuts = [p.copy()]
    best_lower, best_upper = -math.inf, math.inf
    best = None
    iterations = []
    native_status = "max_cuts"
    for i in range(solver["max_cuts"]):
        remaining_seconds(deadline)
        lp = cut_master(data, cuts, beta, gamma, equal_commitment)
        with environment(solver["threads"]) as env:
            point, certificate = bounds_and_point(lp, env, solver, deadline)
        witness = certify_master(lp, point)
        certificate["primal_witness"] = witness
        x = feasible_policy(point[: A.shape[0]], data["resource"], equal_commitment)
        daily_loss = np.sum(
            data["short"] * np.maximum(x[:, None] - data["A"], 0.0)
            + data["idle"] * np.maximum(data["A"] - x[:, None], 0.0),
            axis=0,
        )
        nu = float(point[lp["nu_index"]]) if gamma > 0 else 0.0
        exposure = (
            (1 - gamma) * daily_loss + gamma * np.maximum(daily_loss - nu, 0) / (1 - beta)
            if gamma > 0
            else daily_loss
        )
        scale = abs(best_upper) if np.isfinite(best_upper) else float(np.max(daily_loss))
        allowed = max(solver["gap_abs"], solver["gap_rel"] * max(1.0, scale))
        adversary = worst_case_kl(exposure, p, eta, atol=max(1e-11, allowed / 100), rtol=1e-12)
        q = feasible_cut(adversary["q"], p, eta)
        upper = gamma * nu + adversary["dual"]
        lower = certificate["lower_bound"]
        best_lower = max(best_lower, lower)
        if upper < best_upper:
            best_upper = upper
            best = {
                "commitment_mw": x,
                "threshold": nu,
                "adversarial_weights": q,
                "best_iteration": i,
            }
        gap = best_upper - best_lower
        tolerance = max(
            solver["gap_abs"], solver["gap_rel"] * max(1.0, abs(best_lower), abs(best_upper))
        )
        master_gap = witness["objective_upper"] - lower
        remaining_seconds(deadline)
        master_ok = 0 <= master_gap <= tolerance / 10
        iterations.append(
            {
                "iteration": i,
                "master_lower": lower,
                "candidate_upper": upper,
                "best_lower": best_lower,
                "best_upper": best_upper,
                "outer_tolerance": tolerance,
                "master_gap": master_gap,
                "cut_distribution": q,
                "adversary": adversary,
                "master_certificate": certificate,
            }
        )
        guard = (
            certificate["directed_arithmetic"]["float_interval_width_upper"]
            + adversary["roundoff_guard"]
        )
        if gap < -max(1e-9, guard):
            native_status = "inverted_bounds"
            break
        if 0 <= gap <= tolerance and adversary["gap"] <= tolerance / 10 and master_ok:
            native_status = "optimal_certified"
            break
        if 0 <= gap <= tolerance and not master_ok:
            native_status = "master_certificate_too_wide"
            break
        if any(np.max(np.abs(q - earlier)) <= 1e-13 for earlier in cuts):
            native_status = "duplicate_cut_unresolved"
            break
        cuts.append(q)

    certified = native_status == "optimal_certified"
    physical = None
    feasible = False
    if certified:
        physical = commitment_residuals(
            best["commitment_mw"], resource["U_mw"], resource["E_mwh"], resource["delta_t_h"],
            equal_commitment,
        )
        mw_tolerance = 1e-6 * max(1.0, float(np.max(resource["U_mw"])))
        mwh_tolerance = 1e-6 * max(1.0, resource["E_mwh"])
        feasible = (
            max(physical["lower_mw"], physical["upper_mw"]) <= mw_tolerance
            and physical["energy_mwh"] <= mwh_tolerance
            and physical.get("equality_mwh", 0.0) <= mwh_tolerance
        )
        physical.update(mw_tolerance=mw_tolerance, mwh_tolerance=mwh_tolerance)
        if not feasible:
            native_status = "physical_certificate_failed"
            certified = False
    remaining_seconds(deadline)
    return {
        "status": "issued" if certified else "uncertified",
        "native_status": native_status,
        "certified": certified,
        "feasible": feasible,
        "commitment_mw": best["commitment_mw"] if certified else None,
        "lower_bound": best_lower,
        "upper_bound": best_upper,
        "beta": beta,
        "gamma": gamma,
        "eta": eta,
        "cut_count": len(cuts),
        "problem_sha256": problem_identity(data, beta, gamma, eta, equal_commitment),
        "physical_certificate": physical,
        "iterations": iterations,
        "elapsed_s": time.perf_counter() - start,
        "adversarial_weights": best["adversarial_weights"] if certified else None,
    }
