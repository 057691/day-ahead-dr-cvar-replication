from fractions import Fraction
import math

from .bounds import fraction_float


def certify_master(lp, solver_point):
    converted = {}

    def exact(value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("master witness has a nonfinite coefficient or point")
        if value not in converted:
            converted[value] = Fraction.from_float(value)
        return converted[value]

    lower = list(map(exact, lp["lower"]))
    upper = list(map(exact, lp["upper"]))
    z = [min(max(exact(v), lo), hi) for v, lo, hi in zip(solver_point, lower, upper, strict=True)]
    rhs = list(map(exact, lp["b_ub"]))
    rows = [{} for _ in rhs]
    coo = lp["A_ub"].tocoo()
    for i, j, value in zip(coo.row, coo.col, coo.data):
        row = rows[int(i)]
        row[int(j)] = row.get(int(j), Fraction(0)) + exact(value)

    hours, scenarios = lp["shape"]
    n_recourse = hours * scenarios
    energy_row = 2 * n_recourse
    budget = rhs[energy_row]
    energy_terms = rows[energy_row]
    energy = sum((c * z[h] for h, c in energy_terms.items()), Fraction(0))
    target = budget
    constrained = "b_eq" in lp
    if constrained:
        if len(lp["b_eq"]) != 1 or (lp["A_eq"] != lp["A_ub"][energy_row : energy_row + 1]).nnz:
            raise ValueError("expected a single energy equality")
        target = exact(lp["b_eq"][0])
    if energy > target:
        for h, duration in reversed(energy_terms.items()):
            change = min((energy - target) / duration, z[h] - lower[h])
            z[h] -= change
            energy -= duration * change
            if energy == target:
                break
    elif constrained and energy < target:
        for h, duration in reversed(energy_terms.items()):
            change = min((target - energy) / duration, upper[h] - z[h])
            z[h] += change
            energy += duration * change
            if energy == target:
                break
    if constrained and sum(c * z[h] for h, c in energy_terms.items()) != target:
        raise ArithmeticError("no exactly feasible energy-equality witness")

    for h in range(hours):
        for s in range(scenarios):
            index = h * scenarios + s
            available = rhs[2 * index]
            z[hours + index] = max(z[h] - available, Fraction(0))
            z[hours + n_recourse + index] = max(available - z[h], Fraction(0))

    def required_coordinate(row_index, variable):
        row = rows[row_index]
        if row.get(variable) != -1:
            raise ValueError("unexpected epigraph coefficient in a submitted master row")
        return (
            sum((c * z[j] for j, c in row.items() if j != variable), Fraction(0)) - rhs[row_index]
        )

    nu = lp["nu_index"]
    first_cut = energy_row + 1
    if nu is not None:
        for s in range(scenarios):
            excess = nu + 1 + s
            z[excess] = max(lower[excess], required_coordinate(first_cut + s, excess))
        first_cut += scenarios
    theta = lp["theta_index"]
    cuts = [required_coordinate(i, theta) for i in range(first_cut, len(rows))]
    if not cuts:
        raise ValueError("a cut master requires at least one distribution")
    z[theta] = max(lower[theta], *cuts)
    violations = [
        sum((c * z[j] for j, c in row.items()), Fraction(0)) - value
        for row, value in zip(rows, rhs)
    ]
    box = max(
        Fraction(0), max(lo - v for lo, v in zip(lower, z)), max(v - hi for hi, v in zip(upper, z))
    )
    if max(violations) > 0 or box > 0:
        raise ArithmeticError("no exactly feasible cut-master witness")
    objective = sum((exact(c) * v for c, v in zip(lp["c"], z)), Fraction(0))
    return {
        "method": "exact_master_epigraph_witness",
        "z_rational": [str(v) for v in z],
        "objective_exact": str(objective),
        "objective_upper": fraction_float(objective, "up"),
        "max_inequality_exact": str(max(violations)),
        "box_violation_exact": str(box),
    }
