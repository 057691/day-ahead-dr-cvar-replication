"""Risk scores for fixed day-ahead commitments."""

import numpy as np

BETA, GAMMA, ETA = 0.95, 0.5, 0.05
ALPHA = 1.0 - BETA


def expect(condition, detail):
    if not condition:
        raise ValueError(detail)


def kl_support(values, p):
    """Return tilted probabilities and the dual upper bound."""
    maximum = np.max(np.where(p > 0, values, -np.inf), axis=1)
    minimum = np.min(np.where(p > 0, values, np.inf), axis=1)
    v_range = maximum - minimum
    is_max = values == maximum[:, None]
    p_max = np.sum(p * is_max, axis=1)
    active = (v_range > 0) & (-np.log(p_max) > ETA - 1e-12)
    q = p * is_max / p_max[:, None]
    upper = maximum.copy()
    if not active.any():
        return q, upper

    p_active = p[active]
    centered = (values[active] - maximum[active, None]) / v_range[active, None]
    centered = np.where(p_active > 0, centered, 0.0)

    def distribution(inv_temp):
        w = p_active * np.exp(centered * inv_temp[:, None])
        z = w.sum(axis=1)
        tilted = w / z[:, None]
        log_z = np.log(z)
        divergence = inv_temp * np.sum(tilted * centered, axis=1) - log_z
        return tilted, log_z, divergence

    feasible_radius = ETA - 1e-12
    lo = np.zeros(len(p_active))
    hi = np.ones_like(lo)
    for _ in range(90):
        need_larger = distribution(hi)[2] < feasible_radius
        if not need_larger.any():
            break
        hi[need_larger] *= 2.0
    else:
        raise ArithmeticError("Did not bracket KL convex dual")
    for _ in range(44):
        middle = (hi + lo) * 0.5
        feasible = distribution(middle)[2] <= feasible_radius
        lo = np.where(feasible, middle, lo)
        hi = np.where(feasible, hi, middle)
    tilted, log_z, _ = distribution(lo)
    q[active] = tilted
    upper[active] = maximum[active] + v_range[active] * (ETA + log_z) / lo
    return q, upper


def fixed_score_chunk(losses, p):
    """Bound the optimal mean–CVaR value over tail thresholds."""
    order = np.argsort(losses, axis=1)
    losses = np.take_along_axis(losses, order, axis=1)
    p = np.take_along_axis(p, order, axis=1)
    p = p / p.sum(axis=1, keepdims=True)
    left = np.min(np.where(p > 0, losses, np.inf), axis=1)
    right = np.max(np.where(p > 0, losses, -np.inf), axis=1)
    q, upper = kl_support((1.0 - GAMMA) * losses, p)
    threshold = right.copy()
    inside = np.sum(q * (losses == right[:, None]), axis=1) < ALPHA
    if inside.any():
        xs, ps = losses[inside], p[inside]
        lower_tau, upper_tau = left[inside], right[inside]
        for _ in range(40):
            center = (lower_tau + upper_tau) * 0.5
            z = (1.0 - GAMMA) * xs + (GAMMA / ALPHA) * np.maximum(xs - center[:, None], 0.0)
            q_at_center, _ = kl_support(z, ps)
            move_right = np.sum(q_at_center * (xs > center[:, None]), axis=1) > ALPHA
            lower_tau = np.where(move_right, center, lower_tau)
            upper_tau = np.where(move_right, upper_tau, center)
        estimate = (lower_tau + upper_tau) * 0.5
        z = (1.0 - GAMMA) * xs + (GAMMA / ALPHA) * np.maximum(xs - estimate[:, None], 0.0)
        q[inside], upper[inside] = kl_support(z, ps)
        threshold[inside] = estimate
    upper += GAMMA * threshold

    q_desc, losses_desc = q[:, ::-1], losses[:, ::-1]
    cdf = np.cumsum(q_desc, axis=1) - q_desc
    tail_q = np.minimum(q_desc, np.maximum(ALPHA - cdf, 0.0))
    lower = (1.0 - GAMMA) * np.sum(q * losses, axis=1) + (GAMMA / ALPHA) * np.sum(
        tail_q * losses_desc, axis=1
    )
    supported = q > 0
    ln_ratio = np.zeros_like(q)
    np.divide(q, p, out=ln_ratio, where=supported)
    np.log(ln_ratio, out=ln_ratio, where=supported)
    divergence = np.sum(q * ln_ratio, axis=1)
    guard = 256.0 * np.finfo(float).eps * np.maximum(1.0, np.max(np.abs(losses), axis=1))
    lower -= guard
    upper += guard
    widths = upper - lower
    expect(
        np.all(divergence <= ETA + 1e-13)
        and np.all(widths >= 0)
        and np.all(widths <= 1e-6 + 1e-9 * upper),
        f"Uncertified fixed-policy score, max width {widths.max():.6g}",
    )
    return np.column_stack(((lower + upper) * 0.5, lower, upper, threshold, divergence, inside))


def fixed_scores(losses, p):
    expect(
        losses.shape == p.shape
        and np.isfinite(losses).all()
        and np.isfinite(p).all()
        and (losses >= 0).all()
        and (p >= 0).all()
        and np.allclose(p.sum(axis=1), 1.0),
        "Fixed score inputs",
    )
    return np.concatenate(
        [
            fixed_score_chunk(losses[start : start + 256], p[start : start + 256])
            for start in range(0, len(losses), 256)
        ]
    )
