"""Reduced and full-library DR-CVaR decisions for the single-day case."""

import numpy as np

from dispatch.optimization import solve_policy
from dispatch.risk import proxy_recourse
from . import decision_scores


def full_library_fidelity(bank, plan, model, solver, limits):
    params = (model["beta"], model["gamma"], model["eta"])
    if params != (decision_scores.BETA, decision_scores.GAMMA, decision_scores.ETA):
        raise ValueError("The case and fixed-policy risk parameters differ")

    A, w, p, resource = (bank[k] for k in ("A", "w", "p", "resource"))
    full = solve_policy(A, w, p, resource, "DR-CVaR", model, solver)
    if not full["certified"]:
        raise RuntimeError(f"Full-library DR-CVaR solve: {full['native_status']}")

    # Evaluate the fixed commitments on all original paths.
    short, idle, peak = model["coefficients"]
    dt = np.asarray(resource["delta_t_h"])
    losses = proxy_recourse(
        plan, A, w, resource["peak_flag"], dt, c_short=short, c_idle=idle, c_peak=peak
    )["loss_total"]
    fixed = decision_scores.fixed_scores(losses[None, :], p[None, :])[0]
    lower, upper = full["lower_bound"], full["upper_bound"]
    fixed_lower, fixed_upper = fixed[1:3]
    gap = fixed_upper - lower
    width = (upper - lower) + (fixed_upper - fixed_lower)
    tolerance = (
        limits["risk_fraction"] * abs(upper) if abs(upper) >= 1 else limits["near_zero_absolute"]
    )
    if not (
        lower <= upper
        and fixed_lower <= fixed_upper
        and gap >= max(0.0, fixed_lower - upper)
        and width <= limits["width_fraction"] * tolerance
    ):
        raise ArithmeticError("Full-library regret bounds are unresolved")

    delta = np.asarray(plan) - full["commitment_mw"]
    capacity = np.asarray(resource["U_mw"])
    metrics = {
        "risk_upper": gap / max(abs(upper), 1.0),
        "hourly_error": np.abs(delta).sum() / max(capacity.sum(), 1.0),
        "energy_error": abs(delta @ dt) / max(capacity @ dt, 1.0),
    }
    return {
        "full_optimum_bounds": [lower, upper],
        "fixed_plan_bounds": [fixed_lower, fixed_upper],
        "full_library_fidelity": metrics,
        "within_thresholds": {
            "risk_upper": bool(gap <= tolerance),
            "hourly_error": bool(metrics["hourly_error"] <= limits["hourly_fraction"]),
            "energy_error": bool(metrics["energy_error"] <= limits["energy_fraction"]),
        },
    }


def compare_case(result, fidelity, reference, tolerance):
    mismatches = []

    def check(label, actual, expected):
        if actual is None:
            mismatches.append(label)
        elif isinstance(expected, dict):
            for key, value in expected.items():
                check(f"{label}.{key}", actual.get(key), value)
        elif np.asarray(expected).dtype.kind == "f":
            if np.shape(actual) != np.shape(expected) or not np.allclose(
                actual, expected, atol=tolerance["absolute"], rtol=tolerance["relative"]
            ):
                mismatches.append(label)
        elif not np.array_equal(actual, expected):
            mismatches.append(label)

    for key in ("date", "seed", "budget_fraction", "draw_count", "canonical_ids", "p", "selection"):
        check(key, result[key], reference[key])
    check("input_sha256", result["input_sha256"], reference["input_arrays_sha256"])
    if result["policies"].keys() != reference["policies"].keys():
        mismatches.append("policies")
    check("policies", result["policies"], reference["policies"])
    check("replay", result["replay"]["DR-CVaR"], reference["replay_dr_cvar"])
    check("full_library_fidelity", fidelity, reference["full_library_fidelity"])
    return mismatches
