import math

import numpy as np

PROBABILITY_ATOL = 1e-10


def _finite_vector(values, name):
    out = np.asarray(values, dtype=float)
    if out.ndim != 1 or out.size == 0 or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must be a nonempty finite vector")
    return out


def validate_probabilities(probabilities):
    p = _finite_vector(probabilities, "probabilities")
    total = math.fsum(p.tolist())
    if np.any(p < 0) or abs(total - 1.0) > PROBABILITY_ATOL:
        raise ValueError("probabilities must be nonnegative and sum to 1 within 1e-10")
    return p / total


def _loss_probability_pair(losses, probabilities):
    values = _finite_vector(losses, "losses")
    p = validate_probabilities(probabilities)
    if values.shape != p.shape:
        raise ValueError("losses and probabilities must have equal shape")
    return values, p


def validate_beta(beta):
    beta = float(beta)
    if not np.isfinite(beta) or not 0 < beta < 1:
        raise ValueError("beta must be finite and strictly between 0 and 1")
    return beta


def validate_gamma(gamma):
    gamma = float(gamma)
    if not np.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be finite and in [0, 1]")
    return gamma


def weighted_cvar(losses, probabilities, beta):
    """Use only the fraction of mass at VaR needed to fill the tail."""
    values, p = _loss_probability_pair(losses, probabilities)
    tail = 1.0 - validate_beta(beta)
    remaining = tail
    terms = []
    for index in np.argsort(values, kind="stable")[::-1]:
        mass = min(float(p[index]), remaining)
        if mass > 0:
            terms.append(mass * float(values[index]))
            remaining -= mass
        if remaining <= 0:
            break
    if remaining > PROBABILITY_ATOL:
        raise ArithmeticError("insufficient probability mass in CVaR calculation")
    return math.fsum(terms) / tail


def mean_cvar(losses, probabilities, beta, gamma):
    values, p = _loss_probability_pair(losses, probabilities)
    gamma = validate_gamma(gamma)
    validate_beta(beta)
    mean = float(np.dot(p, values))
    if gamma == 0:
        return mean
    return (1.0 - gamma) * mean + gamma * weighted_cvar(values, p, beta)


def kl_divergence(q, p):
    """KL(q || p) is infinite if q > 0 where p = 0."""
    q = validate_probabilities(q)
    p = validate_probabilities(p)
    if q.shape != p.shape:
        raise ValueError("q and p must have equal shape")
    if np.any((p == 0) & (q > 0)):
        return math.inf
    positive = q > 0
    q_pos = q[positive].astype(np.longdouble)
    p_pos = p[positive].astype(np.longdouble)
    terms = q_pos * (np.log(q_pos) - np.log(p_pos))
    result = float(np.sum(terms, dtype=np.longdouble))
    # KL can dip below zero through roundoff.
    if result < -1e-12:
        raise ArithmeticError("negative KL beyond floating point tolerance")
    return max(0.0, result)


def worst_case_kl(values, probabilities, eta, *, atol=1e-10, rtol=1e-11, max_iter=240):
    """Return a feasible distribution and dual upper bound for the KL ball."""
    values, p = _loss_probability_pair(values, probabilities)
    eta = float(eta)
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("eta must be finite and nonnegative")
    if not np.isfinite(atol) or not np.isfinite(rtol) or atol <= 0 or rtol < 0 or max_iter < 1:
        raise ValueError("invalid oracle tolerance or iteration limit")
    support = p > 0
    v = values[support]
    ps = p[support]
    maximum = float(np.max(v))
    minimum = float(np.min(v))

    def finish(q_support, dual_raw, temperature, status, iterations):
        q = np.zeros_like(p)
        q[support] = q_support
        # A second normalization can perturb q when eta is zero.
        validate_probabilities(q)
        divergence = kl_divergence(q, p)
        if divergence > eta:
            raise ArithmeticError("oracle returned an infeasible KL distribution")
        primal = float(np.dot(q, values))
        if not np.isfinite(primal) or not np.isfinite(dual_raw):
            raise ArithmeticError("nonfinite KL objective or dual")
        guard = (
            64
            * np.finfo(float).eps
            * max(1.0, abs(primal), abs(dual_raw), float(np.max(np.abs(v))))
        )
        dual = float(dual_raw + guard)
        gap = dual - primal
        if gap < 0 or gap > atol + rtol * max(1.0, abs(primal), abs(dual)):
            raise ArithmeticError(f"KL primal/dual gap not certified: {gap}")
        return {
            "q": q,
            "primal": primal,
            "dual": dual,
            "dual_raw": float(dual_raw),
            "gap": gap,
            "kl": divergence,
            "temperature": float(temperature),
            "status": status,
            "iterations": iterations,
            "support_indices": np.flatnonzero(support),
            "roundoff_guard": guard,
        }

    if eta == 0:
        return finish(ps, float(np.dot(p, values)), 0.0, "eta_zero", 0)
    if maximum == minimum:
        return finish(ps, maximum, 0.0, "constant_on_support", 0)
    maxima = v == maximum
    maximum_mass = math.fsum(ps[maxima].tolist())
    saturation_radius = -math.log(maximum_mass)
    if eta >= saturation_radius:
        qs = np.zeros_like(ps)
        qs[maxima] = ps[maxima] / maximum_mass
        # Rounding can move KL above eta.
        q_full = np.zeros_like(p)
        q_full[support] = qs
        if kl_divergence(q_full, p) <= eta:
            return finish(qs, maximum, 0.0, "saturated", 0)
    log_p = np.log(ps)
    centered = v - maximum

    def tilted(temperature):
        scores = log_p + centered / temperature
        shift = float(np.max(scores))
        mass = np.exp(scores - shift)
        qs = mass / math.fsum(mass.tolist())
        q = np.zeros_like(p)
        q[support] = qs
        divergence = kl_divergence(q, p)
        log_z = shift + math.log(math.fsum(mass.tolist()))
        dual = maximum + temperature * (eta + log_z)
        return qs, divergence, dual

    upper = max(maximum - minimum, np.finfo(float).tiny)
    expansions = 0
    qs, divergence, dual = tilted(upper)
    while divergence > eta:
        upper *= 2.0
        expansions += 1
        if not np.isfinite(upper) or expansions > 1024:
            raise ArithmeticError("cannot bracket KL temperature")
        qs, divergence, dual = tilted(upper)
    lower = 0.0
    best_q, best_dual = qs, dual
    for iteration in range(1, max_iter + 1):
        midpoint = lower + (upper - lower) / 2.0
        if midpoint == lower or midpoint == upper:
            break
        candidate, divergence, candidate_dual = tilted(midpoint)
        if divergence > eta:
            lower = midpoint
        else:
            upper = midpoint
            best_q, best_dual = candidate, candidate_dual
        primal = float(np.dot(best_q, v))
        if best_dual - primal <= 0.1 * (atol + rtol * max(1.0, abs(primal), abs(best_dual))):
            break
    return finish(best_q, best_dual, upper, "temperature_bisection", iteration + expansions)


def validate_resource(U_mw, E_mwh, delta_t_h, peak_flag):
    U = _finite_vector(U_mw, "U_mw")
    dt = _finite_vector(delta_t_h, "delta_t_h")
    peak = _finite_vector(peak_flag, "peak_flag")
    E = float(E_mwh)
    if dt.shape != U.shape or peak.shape != U.shape:
        raise ValueError("resource hourly fields must have equal shape")
    if np.any(U < 0) or np.any(dt <= 0) or not np.isfinite(E) or E < 0:
        raise ValueError("resource bounds must be finite/nonnegative, durations positive")
    if np.any((peak != 0) & (peak != 1)):
        raise ValueError("peak_flag must be binary")
    if E > float(np.dot(U, dt)) + 1e-10 * max(1.0, float(np.dot(U, dt))):
        raise ValueError("E_mwh exceeds hourly resource envelope")
    return {"U_mw": U.copy(), "E_mwh": E, "delta_t_h": dt.copy(), "peak_flag": peak.copy()}


def commitment_residuals(x_mw, U_mw, E_mwh, delta_t_h, Q_mwh=None):
    U = _finite_vector(U_mw, "U_mw")
    resource = validate_resource(U, E_mwh, delta_t_h, np.zeros_like(U))
    x = _finite_vector(x_mw, "x_mw")
    if x.shape != U.shape:
        raise ValueError("x and U must have equal shape")
    energy = float(np.dot(x, resource["delta_t_h"]))
    residuals = {
        "lower_mw": float(max(0.0, -float(np.min(x)))),
        "upper_mw": float(max(0.0, float(np.max(x - U)))),
        "energy_mwh": float(max(0.0, energy - resource["E_mwh"])),
        "commitment_mwh": energy,
    }
    if Q_mwh is not None:
        Q = float(Q_mwh)
        if not np.isfinite(Q) or Q < 0 or Q > resource["E_mwh"]:
            raise ValueError("Q_mwh must lie in [0, E_mwh]")
        residuals["equality_mwh"] = abs(energy - Q)
    return residuals


def proxy_recourse(
    x_mw, A_mw, w_usd_mwh, peak_flag, delta_t_h, *, c_short=1.0, c_idle=0.25, c_peak=0.5
):
    """Hold the day-ahead commitment fixed during replay."""
    x = _finite_vector(x_mw, "x_mw")
    dt = _finite_vector(delta_t_h, "delta_t_h")
    peak = np.asarray(peak_flag, dtype=float)
    A = np.asarray(A_mw, dtype=float)
    w = np.asarray(w_usd_mwh, dtype=float)
    if (
        A.ndim != 2
        or A.shape[0] != x.size
        or A.shape[1] == 0
        or w.shape != A.shape
        or dt.shape != x.shape
    ):
        raise ValueError("A/w must be [hour,scenario], x/dt must match hours")
    if peak.ndim == 1 and peak.shape == x.shape:
        peak = peak[:, None]
    if peak.shape not in {(x.size, 1), A.shape}:
        raise ValueError("peak_flag must be hourly or match [hour,scenario]")
    coefficients = np.array([c_short, c_idle, c_peak], dtype=float)
    if (
        not np.all(np.isfinite(A))
        or not np.all(np.isfinite(w))
        or not np.all(np.isfinite(peak))
        or not np.all(np.isfinite(coefficients))
        or np.any(A < 0)
        or np.any(w < 0)
        or np.any(x < 0)
        or np.any(dt <= 0)
        or np.any(coefficients < 0)
        or np.any((peak != 0) & (peak != 1))
    ):
        raise ValueError("recourse inputs must be finite/nonnegative and peak flags binary")
    delivery = np.minimum(x[:, None], A)
    shortfall = x[:, None] - delivery
    idle = A - delivery
    loss_profile = (c_short * w * shortfall + c_idle * w * idle + c_peak * peak * shortfall) * dt[
        :, None
    ]
    if not np.all(np.isfinite(loss_profile)):
        raise ArithmeticError("nonfinite recourse loss")
    return {
        "delivery": delivery,
        "shortfall": shortfall,
        "idle": idle,
        "loss_profile": loss_profile,
        "loss_total": np.sum(loss_profile, axis=0),
        "delivery_total": dt @ delivery,
        "shortfall_total": dt @ shortfall,
        "idle_total": dt @ idle,
    }
