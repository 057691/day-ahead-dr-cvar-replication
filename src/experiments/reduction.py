"""Compare selectors on 100 unmerged draws."""

import hashlib
import time

import numpy as np
import pandas as pd

from annual import solve, solve_inputs
from dispatch import baselines
from scenarios.calendar import peak_flags

from .diagnostics import CUT, SEED, read_json, save_frame

FAST = "Fast-TLO-v2"
PLAIN = "Plain-k-medoids"
RANDOM = "Random-init-k-medoids"
SINK = "Sinkhorn-SR"
K = 24
EPS = 1e-9
COMPARE_TOL = 1e-8


def proxy_losses(spread, capacity, peak, q):
    """Loss in model points, indexed by draw and hour."""
    shortage = np.maximum(q - capacity, 0)
    idle = np.maximum(capacity - q, 0)
    return spread * shortage + 0.25 * spread * idle + 0.5 * peak * shortage


def proxy_policy(spread, capacity, peak, weights):
    """Give each draw equal weight when computing hourly grid quantiles."""
    levels = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1]
    grid = np.quantile(capacity, levels, axis=0)
    q = np.zeros(capacity.shape[1])
    best = weights @ proxy_losses(spread, capacity, peak, q)
    for option in grid:
        loss = weights @ proxy_losses(spread, capacity, peak, option)
        better = loss < best - EPS
        best[better] = loss[better]
        q[better] = option[better]
    return q


def tail_mask(losses, p):
    """Include all ties at the weighted 95th percentile."""
    order = np.argsort(losses)
    cumulative = np.cumsum(p[order])
    threshold = losses[order[np.searchsorted(cumulative, CUT * cumulative[-1])]]
    return losses >= threshold - EPS


def path_distances(spread, capacity, stress):
    # Scale each hour without centering.
    features = np.concatenate(
        [a / np.maximum(np.std(a, axis=0, keepdims=True), EPS) for a in (spread, capacity, stress)],
        axis=1,
    )
    squares = (features * features).sum(axis=1, keepdims=True)
    return np.sqrt(np.maximum(squares + squares.T - 2 * (features @ features.T), 0))


def raw_medoids(distance, p, day, random_init, k=K):
    """Keep zero-mass representatives for empty clusters."""
    n = len(p)
    if not 0 < k <= n:
        raise ValueError("invalid target number of raw medoids")
    if random_init:
        label = f"{SEED}|test|{day}|random_day_subset|{k}".encode()
        digest = hashlib.sha256(label).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big") % (2**63 - 1))
        medoids = np.sort(rng.choice(n, size=k, replace=False))
    else:
        chosen = [int(np.argmin(distance.sum(axis=1)))]
        while len(chosen) < k:
            nearest = distance[:, chosen].min(axis=1)
            nearest[chosen] = -1
            chosen.append(int(np.argmax(nearest)))
        medoids = np.sort(chosen)

    for _ in range(20):
        assigned = medoids[np.argmin(distance[:, medoids], axis=1)]
        updated = medoids.copy()
        for i, medoid in enumerate(medoids):
            members = np.flatnonzero(assigned == medoid)
            if len(members):
                costs = distance[np.ix_(members, members)].sum(axis=1)
                updated[i] = members[np.argmin(costs)]
        unchanged = np.array_equal(updated, medoids)
        medoids = np.unique(updated)
        if unchanged or len(medoids) != k:
            break
    assigned = medoids[np.argmin(distance[:, medoids], axis=1)]
    masses = np.array([p[assigned == medoid].sum() for medoid in medoids])
    return medoids, masses / masses.sum()


def archived_selections(root):
    with np.load(root / "data/annual/schedules.npz", allow_pickle=False) as axes:
        days = axes["days"].tolist()
        seed_index = axes["seeds"].tolist().index(SEED)
    with np.load(root / "data/annual/representatives.npz", allow_pickle=False) as saved:
        budget_index = saved["budget_pct"].tolist().index(50)
        indices = saved["medoid_index"][budget_index, :, seed_index]
        masses = saved["nominal_probability"][budget_index, :, seed_index]
        sizes = saved["canonical_count"][budget_index, :, seed_index]
        counts = saved["selected_count"][budget_index, :, seed_index]
    if len(set(days)) != 354 or not np.all(counts == K) or indices.shape != (354, K):
        raise ValueError("expected 354 complete sets of 24 representatives")
    return dict(zip(days, zip(indices, masses, sizes, strict=True), strict=True))


def fast_selection(bank, day, archived, reference, solutions):
    """Map each selected path to its first draw."""
    mapping = np.asarray(bank["original_to_canonical"], dtype=int)
    first = np.unique(mapping, return_index=True)[1]
    if solutions is None:
        signature = solve_inputs.fingerprint(bank)
        if any(reference[day, SEED][field] != value for field, value in signature.items()):
            raise ValueError(f"{day} differs from the frozen bank, supply a matching --solutions")
        medoids, weights, size = archived[day]
        if len(first) != size:
            raise ValueError("archived canonical count differs")
    else:
        path = solutions / "groups" / day / str(SEED) / "K24_50.json"
        result = read_json(path)
        identity = dict(day=day, seed=SEED, track="K24_50", **solve_inputs.fingerprint(bank))
        solve.verify(result, identity, bank)
        if result["resource_hash"] != bank["resource"]["resource_hash"]:
            raise ValueError(f"solution and decision inputs differ for {day}")
        medoids = np.asarray(result["selection"]["medoids"])
        weights = np.asarray(result["selection"]["q"], dtype=float)
    if (
        medoids.shape != (K,)
        or medoids.dtype.kind not in "iu"
        or np.any(medoids < 0)
        or np.any(medoids >= len(first))
    ):
        raise ValueError(f"invalid canonical selection for {day}")
    return first[medoids], weights


def evaluate(day, raw, mapping, fast):
    capacity, spread, stress = (raw[field].T for field in ("A", "w", "stress"))
    p = raw["p"]
    if (
        any(a.shape != (100, 24) for a in (spread, capacity, stress))
        or not np.array_equal(p, np.full(100, 0.01))
        or not np.array_equal(raw["b"], peak_flags(day))
    ):
        raise ValueError(f"expected 100 equal-weight 24-hour paths for {day}")
    peak = np.asarray(raw["b"])
    q = proxy_policy(spread, capacity, peak, p)
    losses = proxy_losses(spread, capacity, peak, q).sum(axis=1)
    tail = tail_mask(losses, p)
    distance = path_distances(spread, capacity, stress)
    sink = baselines.sinkhorn(raw, K, time.perf_counter() + 120)
    selections = {
        FAST: fast,
        PLAIN: raw_medoids(distance, p, day, False),
        RANDOM: raw_medoids(distance, p, day, True),
        SINK: (sink["medoids"], sink["q"]),
    }
    rows = []
    for method, (indices, weights) in selections.items():
        if (
            not 0 < len(indices) <= K
            or weights.shape != indices.shape
            or len(np.unique(indices)) != len(indices)
            or indices.min() < 0
            or indices.max() >= len(p)
            or not np.isfinite(weights).all()
            or weights.min() < 0
            or abs(weights.sum() - 1) > 1e-8
        ):
            raise ValueError(f"invalid {method} selection on {day}")
        reduced = proxy_policy(spread[indices], capacity[indices], peak, weights)
        gap = 100 * np.abs(q - reduced).mean() / max(1, np.abs(q).mean())
        covered = np.isin(mapping, mapping[indices])
        rows.append(
            {
                "day": day,
                "seed": SEED,
                "method": method,
                "raw_N": len(p),
                "raw_distinct": len(np.unique(mapping)),
                "target_k": K,
                "selected": len(indices),
                "distinct": len(np.unique(mapping[indices])),
                "positive_weights": int((weights > 0).sum()),
                "proxy_gap_pct": gap,
                "tail_retention_pct": 100 * p[indices][tail[indices]].sum() / p[tail].sum(),
                "baseline_minus_proposed_pp": gap - rows[0]["proxy_gap_pct"] if rows else 0.0,
                "raw_tail_records": int(tail.sum()),
                "selected_tail_records": int(tail[indices].sum()),
                "identical_tail_coverage_pct": 100 * p[covered & tail].sum() / p[tail].sum(),
            }
        )
    return rows


def summary(frame):
    gaps = frame.pivot(index="day", columns="method", values="proxy_gap_pct")
    cover = frame.pivot(index="day", columns="method", values="identical_tail_coverage_pct")
    if gaps.isna().any().any() or cover.isna().any().any():
        raise ValueError("incomplete paired selector comparison")
    methods = {}
    for name in (FAST, PLAIN, RANDOM, SINK):
        full = cover[name] >= 100 - COMPARE_TOL
        stats = {
            "mean_proxy_gap_pct": float(gaps[name].mean()),
            "mean_identical_tail_coverage_pct": float(cover[name].mean()),
            "full_coverage_and_gap_at_most_15_pct_days": int((full & (gaps[name] <= 15)).sum()),
        }
        if name != FAST:
            delta = gaps[name] - gaps[FAST]
            better = (delta > COMPARE_TOL) & (cover[FAST] >= cover[name] - COMPARE_TOL)
            stats.update(
                median_gap_minus_proposed_pp=float(delta.median()),
                proposed_lower_gap_and_no_less_coverage_days=int(better.sum()),
                proposed_lower_gap_and_no_less_coverage_pct=100 * float(better.mean()),
            )
        methods[name] = stats
    return methods


def run(root, banks, solutions, days, output):
    archived = archived_selections(root) if solutions is None else None
    reference = solve_inputs.index() if solutions is None else None
    records = []
    for i, day in enumerate(days, 1):
        bank = solve_inputs.load_bank(banks, day, SEED, budget=50)
        fast = fast_selection(bank, day, archived, reference, solutions)
        with np.load(
            solve_inputs.decision_path(banks, day, SEED) / "candidates.npz", allow_pickle=False
        ) as data:
            raw = {name: data[name] for name in ("A", "w", "stress", "p", "b")}
        mapping = np.asarray(bank["original_to_canonical"])
        records.extend(evaluate(day, raw, mapping, fast))
        if i % 50 == 0:
            print(f"Scored {i}/{len(days)} dates", flush=True)
    frame = pd.DataFrame(records)
    filename = "annual_354_four_methods.csv" if len(days) == 354 else "subset_four_methods.csv"
    scores = summary(frame)
    save_frame(frame, output / filename)
    return {
        "days": len(days),
        "complete_calendar": len(days) == 354,
        "method_days": len(frame),
        "seed": SEED,
        "selection_budget_pct": 50,
        "selection_source": "archived" if solutions is None else "recomputed",
        "methods": scores,
    }
