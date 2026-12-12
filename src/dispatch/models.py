from contextlib import contextmanager
import time

import numpy as np
from scipy import sparse

from .bounds import directed_box_bound
from .risk import proxy_recourse, validate_probabilities, validate_resource, weighted_cvar


def gurobi():
    try:
        import gurobipy as gp
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "gurobipy is required for scenario selection and policy optimization"
        ) from exc
    return gp


@contextmanager
def environment(threads):
    gp = gurobi()
    try:
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.setParam("Threads", threads)
            env.start()
            yield env
    except gp.GurobiError as exc:
        raise RuntimeError(
            f"Gurobi error {exc.errno}. Check the installed Gurobi version and a license "
            "that permits the full model size."
        ) from None


def remaining_seconds(deadline):
    if deadline is None:
        return None
    remaining = deadline - time.perf_counter()
    if remaining <= 0:
        raise TimeoutError("stage wall-time limit reached")
    return remaining


def prepare(A, w, p, resource, coefficients):
    A, w = np.asarray(A, dtype=float), np.asarray(w, dtype=float)
    p = validate_probabilities(p)
    limits = validate_resource(
        resource["U_mw"], resource["E_mwh"], resource["delta_t_h"], resource["peak_flag"]
    )
    if A.ndim != 2 or A.shape != w.shape or A.shape != (len(limits["U_mw"]), len(p)):
        raise ValueError("A and w must have shape [hour, scenario] matching resource and p")
    if not np.isfinite(A).all() or not np.isfinite(w).all() or (A < 0).any() or (w < 0).any():
        raise ValueError("capacity and positive price exposure must be finite and nonnegative")
    coefficients = np.asarray(coefficients, dtype=float)
    if (
        coefficients.shape != (3,)
        or not np.isfinite(coefficients).all()
        or (coefficients < 0).any()
    ):
        raise ValueError("three finite, nonnegative loss coefficients are required")
    duration = limits["delta_t_h"][:, None]
    short = (coefficients[0] * w + coefficients[2] * limits["peak_flag"][:, None]) * duration
    idle = coefficients[1] * w * duration
    loss_bound = np.sum(short * limits["U_mw"][:, None] + idle * A, axis=0)
    if not np.isfinite(loss_bound).all():
        raise ValueError("proxy loss bounds overflowed")
    return {
        "A": A,
        "w": w,
        "p": p,
        "resource": limits,
        "coefficients": coefficients,
        "short": short,
        "idle": idle,
        "loss_bound": loss_bound,
    }


def feasible_policy(point, resource, equal_commitment=None):
    x = np.clip(np.asarray(point, dtype=float), 0.0, resource["U_mw"])
    energy = float(x @ resource["delta_t_h"])
    target = resource["E_mwh"] if equal_commitment is None else equal_commitment
    if energy > target:
        x -= x * ((energy - target) / energy)
    elif equal_commitment is not None and energy < target:
        room = resource["U_mw"] - x
        available = float(room @ resource["delta_t_h"])
        if available < target - energy:
            raise ArithmeticError("cannot repair equality within the resource envelope")
        x += room * ((target - energy) / available)
    return x


def bounds_and_point(lp, env, solver, deadline):
    gp = gurobi()
    equality = lp.get("A_eq", sparse.csr_matrix((0, len(lp["c"]))))
    rhs = lp.get("b_eq", np.array([]))
    with gp.Model(env=env) as model:
        model.Params.OutputFlag = 0
        model.Params.Threads = solver["threads"]
        model.Params.Method = solver["method"]
        model.Params.Seed = solver["seed"]
        model.Params.FeasibilityTol = solver["lp_tolerance"]
        model.Params.OptimalityTol = solver["lp_tolerance"]
        variables = model.addMVar(len(lp["c"]), lb=lp["lower"], ub=lp["upper"], obj=lp["c"])
        rows = model.addMConstr(lp["A_ub"], variables, "<", lp["b_ub"])
        eq = model.addMConstr(equality, variables, "=", rhs) if len(rhs) else None
        if deadline is not None:
            model.Params.TimeLimit = remaining_seconds(deadline)
        model.optimize()
        if model.Status == gp.GRB.TIME_LIMIT:
            raise TimeoutError("Gurobi LP reached its stage time limit")
        if model.Status != gp.GRB.OPTIMAL:
            raise ArithmeticError(f"Gurobi LP did not reach optimal status (code {model.Status})")
        point = np.asarray(variables.X)
        multipliers = np.asarray(rows.Pi)
        dual_eq = np.asarray(eq.Pi) if eq is not None else np.array([])
        objective = float(model.ObjVal)
        solve_time = float(model.Runtime)
    if deadline is not None:
        remaining_seconds(deadline)
    violation = max(
        float(np.max(abs(equality @ point - rhs), initial=0.0)),
        float(np.max(lp["A_ub"] @ point - lp["b_ub"], initial=0.0)),
        float(np.max(lp["lower"] - point, initial=0.0)),
        float(np.max(point - lp["upper"], initial=0.0)),
    )
    scale = max(
        1.0, *(float(np.max(np.abs(lp[key]), initial=0.0)) for key in ("b_ub", "lower", "upper"))
    )
    violation_limit = max(1e-9, solver["lp_tolerance"] * scale)
    if violation > violation_limit:
        raise ArithmeticError(f"LP primal residual {violation} exceeds {violation_limit}")
    interval = directed_box_bound(
        lp["c"],
        lp["A_ub"],
        lp["b_ub"],
        equality,
        rhs,
        lp["lower"],
        lp["upper"],
        multipliers,
        dual_eq,
    )
    certificate = {
        "solver_status": "optimal",
        "solver_runtime_s": solve_time,
        "solver_objective": objective,
        "solver_tolerance": solver["lp_tolerance"],
        "max_primal_residual": violation,
        "primal_residual_limit": violation_limit,
        "lower_bound": interval["lower_bound"],
        "directed_arithmetic": interval,
        "dual_ub": multipliers,
    }
    if len(rhs):
        certificate["dual_eq"] = dual_eq
    return point, certificate


def losses(x, bank, coefficients):
    resource = bank["resource"]
    return proxy_recourse(
        x,
        bank["A"],
        bank["w"],
        resource["peak_flag"],
        resource["delta_t_h"],
        c_short=coefficients[0],
        c_idle=coefficients[1],
        c_peak=coefficients[2],
    )


def nominal_risk(values, p, beta, gamma):
    tail = weighted_cvar(values, p, beta)
    return (1.0 - gamma) * float(p @ values) + gamma * tail, tail


def nominal_probe(bank, medoids, q, env, solver, model, deadline):
    coefficients = model["coefficients"]
    data = prepare(bank["A"][:, medoids], bank["w"][:, medoids], q, bank["resource"], coefficients)
    hours, scenarios = data["A"].shape
    hs = hours * scenarios
    repeated = sparse.kron(sparse.eye(hours), np.ones((scenarios, 1)), format="csr")
    eye = sparse.eye(hs, format="csr")

    def cost_block(coeff):
        positions = (np.tile(np.arange(scenarios), hours), np.arange(hs))
        return sparse.csr_matrix((coeff.ravel(), positions), shape=(scenarios, hs))

    resource = data["resource"]
    duration = sparse.csr_matrix(resource["delta_t_h"][None, :])
    matrix = sparse.bmat(
        [
            [repeated, -eye, None, None, None],
            [-repeated, None, -eye, None, None],
            [duration, None, None, None, None],
            [
                None,
                cost_block(data["short"]),
                cost_block(data["idle"]),
                -np.ones((scenarios, 1)),
                -sparse.eye(scenarios),
            ],
        ],
        format="csr",
    )
    matrix.eliminate_zeros()
    beta, gamma = model["beta"], model["gamma"]
    weights = data["p"]
    c = np.r_[
        np.zeros(hours),
        ((1.0 - gamma) * data["short"] * weights).ravel(),
        ((1.0 - gamma) * data["idle"] * weights).ravel(),
        gamma,
        gamma * weights / (1.0 - beta),
    ]
    U = resource["U_mw"]
    lp = {
        "c": c,
        "A_ub": matrix,
        "b_ub": np.r_[
            data["A"].ravel(), -data["A"].ravel(), resource["E_mwh"], np.zeros(scenarios)
        ],
        "lower": np.zeros(len(c)),
        "upper": np.r_[
            U,
            np.repeat(U, scenarios),
            data["A"].ravel(),
            np.full(scenarios + 1, data["loss_bound"].max()),
        ],
    }
    point, cert = bounds_and_point(lp, env, solver, deadline)
    x = feasible_policy(point[:hours], resource)
    daily_losses = losses(x, data, coefficients)["loss_total"]
    upper, _ = nominal_risk(daily_losses, data["p"], beta, gamma)
    lower = cert["lower_bound"]
    gap = upper - lower
    if not -1e-9 * max(1.0, abs(lower)) <= gap <= 1e-7 * max(1.0, abs(lower), abs(upper)):
        raise ArithmeticError(f"nominal probe certificate interval too wide: {lower} .. {upper}")
    return {
        "x": x,
        "medoids": medoids,
        "q": q,
        "lower_bound": lower,
        "upper_bound": upper,
        "certificate": cert,
    }
