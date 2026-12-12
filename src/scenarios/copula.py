from __future__ import annotations
import math
import numpy as np
from scipy import stats
from scipy.special import gammaln

EPS = 1e-6


def _safe_u(u: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(u, dtype=float), EPS, 1.0 - EPS)


def _gaussian_logpdf(u: np.ndarray, rho: float) -> np.ndarray:
    u = _safe_u(u)
    z = stats.norm.ppf(u)
    x = z[:, 0]
    y = z[:, 1]
    det = 1.0 - rho * rho
    quad_adj = (rho * rho * (x * x + y * y) - 2.0 * rho * x * y) / (2.0 * det)
    return -0.5 * np.log(det) - quad_adj


def _student_t_logpdf(u: np.ndarray, rho: float, nu: float) -> np.ndarray:
    u = _safe_u(u)
    x = stats.t.ppf(u[:, 0], df=nu)
    y = stats.t.ppf(u[:, 1], df=nu)
    det = 1.0 - rho * rho
    quad = (x * x - 2.0 * rho * x * y + y * y) / det
    log_mv = (
        gammaln((nu + 2.0) / 2.0)
        - gammaln(nu / 2.0)
        - np.log(nu * math.pi)
        - 0.5 * np.log(det)
        - ((nu + 2.0) / 2.0) * np.log1p(quad / nu)
    )
    log_uni = stats.t.logpdf(x, df=nu) + stats.t.logpdf(y, df=nu)
    return log_mv - log_uni


def _clayton_logpdf(u: np.ndarray, theta: float) -> np.ndarray:
    u = _safe_u(u)
    uu = u[:, 0]
    vv = u[:, 1]
    base = np.power(uu, -theta) + np.power(vv, -theta) - 1.0
    return (
        np.log1p(theta)
        + (-1.0 - theta) * (np.log(uu) + np.log(vv))
        + (-2.0 - 1.0 / theta) * np.log(base)
    )


def _gumbel_logpdf(u: np.ndarray, theta: float) -> np.ndarray:
    u = _safe_u(u)
    alpha = 1.0 / theta
    a = -np.log(u[:, 0])
    b = -np.log(u[:, 1])
    t = np.power(a, theta) + np.power(b, theta)
    log_phi_prime_u = np.log(theta) + (theta - 1.0) * np.log(a) - np.log(u[:, 0])
    log_phi_prime_v = np.log(theta) + (theta - 1.0) * np.log(b) - np.log(u[:, 1])
    log_psi_second = (
        np.log(alpha)
        - np.power(t, alpha)
        + (alpha - 2.0) * np.log(t)
        + np.log((1.0 - alpha) + alpha * np.power(t, alpha))
    )
    return log_psi_second + log_phi_prime_u + log_phi_prime_v


def _sample_gaussian_copula(n: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    corr = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n, 2)) @ chol.T
    return stats.norm.cdf(z)


def _sample_student_t_copula(n: int, rho: float, nu: float, rng: np.random.Generator) -> np.ndarray:
    corr = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    chol = np.linalg.cholesky(corr)
    z = rng.standard_normal((n, 2)) @ chol.T
    w = rng.chisquare(df=nu, size=n)
    x = z / np.sqrt(w[:, None] / nu)
    return np.column_stack([stats.t.cdf(x[:, 0], df=nu), stats.t.cdf(x[:, 1], df=nu)])


def _sample_clayton_copula(n: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    w = rng.gamma(shape=1.0 / theta, scale=1.0, size=n)
    e = rng.exponential(scale=1.0, size=(n, 2))
    return np.power(1.0 + e / w[:, None], -1.0 / theta)


def _sample_positive_stable(alpha: float, n: int, rng: np.random.Generator) -> np.ndarray:
    if abs(alpha - 1.0) < 1e-8:
        return np.ones(n, dtype=float)
    v = rng.uniform(low=1e-6, high=math.pi - 1e-6, size=n)
    e = rng.exponential(scale=1.0, size=n)
    part_1 = np.sin(alpha * v) / np.power(np.sin(v), 1.0 / alpha)
    part_2 = np.power(np.sin((1.0 - alpha) * v) / e, (1.0 - alpha) / alpha)
    return np.maximum(part_1 * part_2, EPS)


def _sample_gumbel_copula(n: int, theta: float, rng: np.random.Generator) -> np.ndarray:
    alpha = 1.0 / theta
    stable = _sample_positive_stable(alpha, n, rng)
    e = rng.exponential(scale=1.0, size=(n, 2))
    return np.exp(-np.power(e / stable[:, None], alpha))


def _sample_family(
    family: str, n: int, params: dict[str, float], rng: np.random.Generator
) -> np.ndarray:
    if family == "independence":
        return np.column_stack(
            [
                rng.uniform(EPS, 1.0 - EPS, n),
                rng.uniform(EPS, 1.0 - EPS, n),
            ]
        )
    if family == "gaussian":
        return _sample_gaussian_copula(n, float(params["rho"]), rng)
    if family == "student_t":
        return _sample_student_t_copula(n, float(params["rho"]), float(params["nu"]), rng)
    if family == "clayton":
        return _sample_clayton_copula(n, float(params["theta"]), rng)
    if family == "gumbel":
        return _sample_gumbel_copula(n, float(params["theta"]), rng)
    raise KeyError(f"Unsupported family: {family}")
