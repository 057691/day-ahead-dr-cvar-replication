import json

import numpy as np
import pandas as pd
from scipy import integrate, stats

from scenarios import copula

from .diagnostics import CUT, SEED, anchored_ranks, evaluation, save_frame

RANKS = ["u_price", "u_stress"]
ARMS = ("independence", "gaussian", "gumbel", "empirical")


def joint_probability(family, thresholds, params):
    """Joint exceedance probability P(U > q, V > q)."""
    q = np.asarray(thresholds, dtype=float)
    if family == "independence":
        return (1 - q) ** 2
    if family == "gumbel":
        theta = params["theta"]
        diagonal = np.exp(-((2 * (-np.log(q)) ** theta) ** (1 / theta)))
        return np.maximum(0, 1 - 2 * q + diagonal)
    if family == "clayton":
        theta = params["theta"]
        diagonal = (2 * q ** (-theta) - 1) ** (-1 / theta)
        return np.maximum(0, 1 - 2 * q + diagonal)
    if family not in ("gaussian", "student_t"):
        raise ValueError(f"unsupported copula: {family}")
    rho = params["rho"]
    result = []
    for level in q:
        if family == "gaussian":
            z = stats.norm.ppf(level)

            def integrand(x):
                return stats.norm.pdf(x) * stats.norm.sf((z - rho * x) / np.sqrt(1 - rho**2))
        else:
            nu = params["nu"]
            z = stats.t.ppf(level, nu)

            def integrand(x):
                scale = np.sqrt((nu + x * x) * (1 - rho**2) / (nu + 1))
                return stats.t.pdf(x, nu) * stats.t.sf((z - rho * x) / scale, nu + 1)

        value, error = integrate.quad(integrand, z, np.inf, epsabs=1e-11, epsrel=1e-9, limit=160)
        if not np.isfinite(value) or not error < 1e-9:
            raise ArithmeticError(f"{family} quadrature did not converge at {level}")
        result.append(value)
    return np.asarray(result)


def draw_pairs(method, training_ranks, fits):
    rng = np.random.default_rng(SEED)
    batches = []
    for _ in range(360):
        if method == "empirical":
            indices = rng.integers(0, len(training_ranks), size=100)
            values = np.clip(training_ranks[indices], copula.EPS, 1 - copula.EPS)
        else:
            values = copula._sample_family(method, 100, fits[method]["params"], rng)
        batches.append(values)
        # Skip one uniform per draw to match the neighbor selection stream.
        rng.random(100)
    return np.concatenate(batches, axis=0)


def run(context, validation_days, output):
    model = context["scenario"]
    train, ranks = model["daily"], model["uniforms"]
    fits = model["metadata"]["fits"]
    if not np.array_equal(anchored_ranks(train, train), ranks):
        raise ValueError("training ranks do not agree with the fitted ECDF")
    means = [
        evaluation(context, day)[["spread_pos_hourly", "stress_hourly"]].mean().to_numpy()
        for day in validation_days
    ]
    valid = anchored_ranks(train, means)
    minima = valid.min(axis=1)
    jumps = minima[(minima >= 0.920) & (minima <= 0.968)]
    q = np.unique(np.r_[np.linspace(0.920, 0.968, 161), CUT, jumps])
    curves = pd.DataFrame({"threshold": q, "validation": (minima[:, None] > q).mean(axis=0)})
    for method in ("gumbel", "student_t", "gaussian", "clayton", "independence"):
        if fits[method]["status"] != "ok":
            raise ValueError(f"{method} fit unavailable on this training set")
        curves[method] = joint_probability(method, q, fits[method]["params"])

    save_frame(pd.DataFrame(ranks, columns=RANKS), output / "training_daily.csv")
    save_frame(pd.DataFrame(valid, columns=RANKS), output / "validation_daily.csv")
    save_frame(curves, output / "upper_tail_curves.csv")
    events, joint = {}, {}
    for method in ARMS:
        draws = draw_pairs(method, ranks, fits)
        joint[method] = draws
        events[method] = int(np.all(draws > CUT, axis=1).sum())
        save_frame(pd.DataFrame(draws, columns=RANKS), output / f"c_{method}.csv")
    np.savez_compressed(output / "joint_draws.npz", **joint)
    (output / "fit_parameters.json").write_text(
        json.dumps({"fits": fits}, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return {
        "training_days": len(train),
        "validation_days": len(valid),
        "validation_joint_events": int((minima > CUT).sum()),
        "fits": fits,
        "threshold": CUT,
        "joint_probabilities": curves.loc[curves.threshold == CUT]
        .iloc[0]
        .drop("threshold")
        .to_dict(),
        "draws_per_method": 36000,
        "draw_seed": SEED,
        "draw_joint_events": events,
    }
