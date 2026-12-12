from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR
from fractions import Fraction
import math
import time


def outward_float(value, direction):
    if direction not in ("down", "up") or not value.is_finite():
        raise ValueError("finite Decimal and down/up direction required")
    answer = float(value)
    if not math.isfinite(answer):
        raise OverflowError("certificate endpoint exceeds finite binary64 range")
    represented = Decimal.from_float(answer)
    if direction == "down" and represented > value:
        answer = math.nextafter(answer, -math.inf)
    elif direction == "up" and represented < value:
        answer = math.nextafter(answer, math.inf)
    return answer


def directed_box_bound(c, A_ub, b_ub, A_eq, b_eq, lower, upper, dual_ub, dual_eq, *, precision=60):
    """Enclose b'y + d't + sum_j min(r_j*l_j, r_j*u_j).

    Use r = c - A'y - E't with y = min(raw_y, 0).
    """
    started = time.perf_counter()
    if not isinstance(precision, int) or precision < 16:
        raise ValueError("precision must be an integer >=16")
    down = Context(prec=precision, rounding=ROUND_FLOOR)
    up = Context(prec=precision, rounding=ROUND_CEILING)
    cache = {}

    def exact(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("all LP coefficients, bounds and multipliers must be finite")
        if number not in cache:
            cache[number] = Decimal.from_float(number)
        return cache[number]

    c = [exact(value) for value in c]
    low = [exact(value) for value in lower]
    high = [exact(value) for value in upper]
    raw_y = [exact(value) for value in dual_ub]
    t = [exact(value) for value in dual_eq]
    b = [exact(value) for value in b_ub]
    d = [exact(value) for value in b_eq]
    n = len(c)
    if (
        len(low) != n
        or len(high) != n
        or len(raw_y) != len(b)
        or len(t) != len(d)
        or A_ub.shape != (len(b), n)
        or A_eq.shape != (len(d), n)
    ):
        raise ValueError("LP vector and sparse matrix dimensions disagree")
    if any(a > z for a, z in zip(low, high)):
        raise ValueError("empty variable box")
    zero = Decimal(0)
    y = [min(value, zero) for value in raw_y]
    rlo, rhi = list(c), list(c)
    constant_lo = constant_hi = zero
    product_count = 0
    for rhs, multipliers in ((b, y), (d, t)):
        for value, multiplier in zip(rhs, multipliers):
            if multiplier:
                constant_lo = down.add(constant_lo, down.multiply(value, multiplier))
                constant_hi = up.add(constant_hi, up.multiply(value, multiplier))
                product_count += 1
    for matrix, multipliers in ((A_ub, y), (A_eq, t)):
        coo = matrix.tocoo()
        for row, column, value in zip(coo.row, coo.col, coo.data):
            coefficient = exact(value)  # Validate even if the multiplier is zero.
            multiplier = multipliers[int(row)]
            if multiplier:
                j = int(column)
                rlo[j] = down.subtract(rlo[j], up.multiply(coefficient, multiplier))
                rhi[j] = up.subtract(rhi[j], down.multiply(coefficient, multiplier))
                product_count += 1
    bound_lo, bound_hi = constant_lo, constant_hi
    residual_width = zero
    for a, z, l, u in zip(rlo, rhi, low, high):
        # Bound both endpoint products before taking the minimum.
        lower_products = [down.multiply(r, endpoint) for r in (a, z) for endpoint in (l, u)]
        term_lo = min(lower_products)
        l_hi = max(up.multiply(a, l), up.multiply(z, l))
        u_hi = max(up.multiply(a, u), up.multiply(z, u))
        term_hi = min(l_hi, u_hi)
        bound_lo = down.add(bound_lo, term_lo)
        bound_hi = up.add(bound_hi, term_hi)
        residual_width = max(residual_width, up.subtract(z, a))
    if bound_lo > bound_hi:
        raise ArithmeticError("inverted directed certificate interval")
    lower_float = outward_float(bound_lo, "down")
    upper_float = outward_float(bound_hi, "up")
    return {
        "method": "decimal_directed_weak_dual_box_v1",
        "scope": "exact inputs are the saved binary64 LP coefficients and multipliers",
        "precision_digits": precision,
        "lower_bound": lower_float,
        "upper_endpoint": upper_float,
        "decimal_lower": str(bound_lo),
        "decimal_upper": str(bound_hi),
        "decimal_interval_width_upper": str(up.subtract(bound_hi, bound_lo)),
        "float_interval_width_upper": outward_float(
            up.subtract(Decimal.from_float(upper_float), Decimal.from_float(lower_float)), "up"
        ),
        "residual_interval_width_max": str(residual_width),
        "positive_inequality_multipliers_clipped": sum(value > 0 for value in raw_y),
        "nonzero_dual_product_count": product_count,
        "elapsed_s": time.perf_counter() - started,
    }


def fraction_float(value, direction):
    answer = float(value)
    if not math.isfinite(answer):
        raise OverflowError("rational endpoint exceeds binary64 range")
    if direction == "down" and Fraction.from_float(answer) > value:
        answer = math.nextafter(answer, -math.inf)
    elif direction == "up" and Fraction.from_float(answer) < value:
        answer = math.nextafter(answer, math.inf)
    elif direction not in ("down", "up"):
        raise ValueError("down/up direction required")
    return answer
