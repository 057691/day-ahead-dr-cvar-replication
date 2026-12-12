import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, xlogy

from . import geometry
from .models import remaining_seconds


def kmedoids(distance, p, k):
    if not 1 <= k <= len(p):
        raise ValueError("representative count falls outside positive support")
    selected = [int(np.argmin(p @ distance))]
    while len(selected) < k:
        nearest = np.min(distance[:, selected], axis=1)
        nearest[selected] = -1
        selected.append(int(np.argmax(nearest)))
    medoids = np.sort(selected)
    for _ in range(20):
        assigned, _ = geometry.assign(distance, medoids, p)
        updated = []
        for m in medoids:
            members = np.flatnonzero(assigned == m)
            costs = p[members] @ distance[np.ix_(members, members)]
            updated.append(int(members[np.argmin(costs)]))
        updated = np.sort(updated)
        if len(np.unique(updated)) != k:
            raise ArithmeticError("medoid update reduced the number of representatives")
        if np.array_equal(updated, medoids):
            break
        medoids = updated
    return medoids


def path_distance(bank):
    p = bank["p"]
    paths = np.concatenate([bank[key].T for key in ("w", "A", "stress")], axis=1)
    features = geometry._weighted_features(paths, p)
    return geometry._normalized_distance(cdist(features, features), p)


def optimal_coupling(cost, p, epsilon):
    logits = -cost / epsilon
    coupling = p[:, None] * np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return coupling, coupling.sum(axis=0)


def sinkhorn_marginals(cost, p, q, epsilon, deadline):
    log_kernel, log_p, log_q = -cost / epsilon, np.log(p), np.log(q)
    log_v = np.zeros(len(q))
    for i in range(1, 2001):
        remaining_seconds(deadline)
        log_u = log_p - logsumexp(log_kernel + log_v, axis=1)
        log_v = log_q - logsumexp(log_kernel + log_u[:, None], axis=0)
        coupling = np.exp(log_kernel + log_u[:, None] + log_v)
        error = max(np.max(abs(coupling.sum(axis=0) - q)), np.max(abs(coupling.sum(axis=1) - p)))
        if error <= 1e-8:
            break
    value = float((coupling * cost).sum() + epsilon * (xlogy(coupling, coupling) - coupling).sum())
    return {
        "objective": value,
        "iterations": i,
        "marginal_error": float(error),
        "converged": bool(error <= 1e-8),
    }


def sinkhorn(bank, k, deadline):
    p, distance = bank["p"], path_distance(bank)
    off_diagonal = distance[np.triu_indices(len(p), 1)]
    positive = off_diagonal[off_diagonal > 0]
    epsilon = 0.1 * float(np.median(positive)) if len(positive) else 1.0
    medoids = kmedoids(distance, p, k)
    _, q = geometry.assign(distance, medoids, p)
    initial = sinkhorn_marginals(distance[:, medoids], p, q, epsilon, deadline)
    for iteration in range(1, 11):
        old_medoids, old_q = medoids.copy(), q.copy()
        coupling, q = optimal_coupling(distance[:, medoids], p, epsilon)
        for j in range(k):
            if q[j] < 1e-12:
                continue
            costs = coupling[:, j] @ distance
            costs[np.delete(medoids, j)] = np.inf
            medoids[j] = np.argmin(costs)
        if np.array_equal(old_medoids, medoids) and np.max(abs(old_q - q)) <= 1e-7:
            break
    coupling, q = optimal_coupling(distance[:, medoids], p, epsilon)
    final = sinkhorn_marginals(distance[:, medoids], p, q, epsilon, deadline)
    order = np.argsort(medoids)
    return {
        "medoids": medoids[order],
        "q": q[order],
        "epsilon": epsilon,
        "iterations": iteration,
        "initial_transport": initial,
        "final_transport": final,
        "soft_assignment": coupling[:, order],
        "row_error": float(np.max(abs(coupling.sum(axis=1) - p))),
    }
