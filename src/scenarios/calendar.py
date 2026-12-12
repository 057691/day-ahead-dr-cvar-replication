"""New York operating dates and day-ahead cutoffs."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta
import hashlib
import json

import numpy as np
import pandas as pd

TIMEZONE = "America/New_York"
CORE_FIELDS = ("spread_hourly", "spread_pos_hourly", "stress_hourly", "D_max_hourly")


def hash_payload(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    ).hexdigest()


def _day(value):
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("target_day must use YYYY-MM-DD")
    return parsed


def _utc(value):
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None or pd.isna(stamp):
        raise ValueError("timezone-aware timestamp required")
    return stamp.tz_convert("UTC")


def day_hours(target_day):
    day = _day(target_day)
    start = pd.Timestamp(day).tz_localize(TIMEZONE)
    end = pd.Timestamp(day + timedelta(days=1)).tz_localize(TIMEZONE)
    return pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")


def decision_cutoff(target_day):
    previous_day = _day(target_day) - timedelta(days=1)
    local = pd.Timestamp(datetime.combine(previous_day, time(4, 45))).tz_localize(TIMEZONE)
    return local.tz_convert("UTC")


def season_of(month):
    return (
        "DJF"
        if month in (12, 1, 2)
        else "MAM"
        if month in (3, 4, 5)
        else "JJA"
        if month in (6, 7, 8)
        else "SON"
    )


def seasonal_coordinate(target_day):
    d = _day(target_day)
    return (
        59.5
        if (d.month, d.day) == (2, 29)
        else float(date(2001, d.month, d.day).timetuple().tm_yday)
    )


def peak_flags(target_day):
    d = _day(target_day)
    lo, hi = (13, 20) if 5 <= d.month <= 10 else (16, 21)
    return [int(lo <= h <= hi) for h in range(24)]


def artifact_ready(interval_end, compute_allowance_seconds):
    if not np.isfinite(compute_allowance_seconds) or compute_allowance_seconds < 0:
        raise ValueError("compute allowance must be finite and nonnegative")
    return _utc(interval_end) + pd.Timedelta(hours=24, seconds=float(compute_allowance_seconds))


def validate_available_fields(field_records, cutoff):
    allowed_bases = {"verified_release", "model_assumption", "calendar"}
    for record in field_records:
        if not record.get("field_name") or record.get("availability_basis") not in allowed_bases:
            raise ValueError("availability_metadata_required")
        if record.get("evaluation_only") or "decision" not in record.get("allowed_stages", []):
            raise ValueError("field_not_allowed_in_decision")
        available_at = _utc(record.get("available_at_utc"))
        if available_at > _utc(cutoff):
            raise ValueError("field_available_after_cutoff")
        if record["availability_basis"] == "verified_release":
            if not record.get("published_at_utc"):
                raise ValueError("verified_release_requires_published_at")
            published_at = _utc(record["published_at_utc"])
            if published_at > available_at:
                raise ValueError("published_at_after_available_at")
    return True


def decision_context(target_day, training_ready, selection_ready=None, *, artifact_id):
    d = _day(target_day)
    if d.year not in (2024, 2025):
        raise ValueError("Expected a 2024 validation day or a 2025 test day")
    hours = day_hours(target_day)
    if len(hours) != 24:
        raise ValueError("non_24h_local_day")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise ValueError("artifact_id required")
    cutoff = decision_cutoff(target_day)
    if _utc(training_ready) > cutoff:
        raise ValueError("training_not_ready")
    if d.year == 2025 and selection_ready is None:
        raise ValueError("selection_ready_required")
    if selection_ready is not None and _utc(selection_ready) > cutoff:
        raise ValueError("selection_not_ready")
    local = hours.tz_convert(TIMEZONE)
    result = dict(
        target_day=target_day,
        split="valid" if d.year == 2024 else "test_retrospective",
        timestamp_utc=[x.isoformat() for x in hours],
        operating_timestamp=[x.isoformat() for x in local],
        HB=list(range(24)),
        hour_in_day=list(range(1, 25)),
        decision_cutoff_utc=cutoff.isoformat(),
        decision_cutoff_local=cutoff.tz_convert(TIMEZONE).isoformat(),
        season=season_of(d.month),
        daytype="weekend" if d.weekday() >= 5 else "weekday",
        b=peak_flags(target_day),
        study_peak_window_id="study_peak_window_v1",
        training_ready_at=_utc(training_ready).isoformat(),
        selection_ready_at=None if selection_ready is None else _utc(selection_ready).isoformat(),
        artifact_id=artifact_id,
        availability_basis="calendar_and_model_assumption",
    )
    result["context_hash"] = hash_payload(result)
    return result


def _timestamps(frame):
    if "Timestamp_UTC" not in frame:
        raise ValueError("Timestamp_UTC required")
    stamps = pd.to_datetime(frame["Timestamp_UTC"], format="mixed", errors="raise")
    if stamps.dt.tz is None:
        raise ValueError("Timestamp_UTC must contain timezone offsets")
    return pd.DatetimeIndex(stamps).tz_convert("UTC")


def validate_hourly_day(frame, target_day, required_fields=CORE_FIELDS, min_grid_points=12):
    if min_grid_points not in (11, 12):
        raise ValueError("Expected 11 or 12 readings per hour")
    expected = day_hours(target_day)
    result = dict(
        target_day=target_day,
        stage="input_quality",
        accepted=False,
        reason_code=None,
        affected_fields=[],
        expected_hours=len(expected),
        raw_observation_counts="unknown",
        filled_counts="unknown",
    )
    if len(expected) != 24:
        result["reason_code"] = "non_24h_local_day"
        return result
    stamps = _timestamps(frame)
    mask = np.array(
        [x.date().isoformat() == target_day for x in stamps.tz_convert(TIMEZONE)], dtype=bool
    )
    selected = frame.loc[mask]
    actual = stamps[mask]
    if len(actual) != 24 or actual.has_duplicates or not actual.sort_values().equals(expected):
        result["reason_code"] = "incomplete_or_duplicate_hour_grid"
        return result
    fields = list(required_fields) + ["valid_5min_points"]
    missing = [x for x in fields if x not in selected]
    if missing:
        result.update(reason_code="missing_required_fields", affected_fields=missing)
        return result
    bad = [x for x in fields if not np.isfinite(pd.to_numeric(selected[x], errors="coerce")).all()]
    if bad:
        result.update(reason_code="nonfinite_core_fields", affected_fields=bad)
        return result
    points = selected["valid_5min_points"].to_numpy(dtype=float)
    if (
        np.any(points < min_grid_points)
        or np.any(points > 12)
        or np.any(points != np.floor(points))
    ):
        result.update(reason_code="incomplete_5min_grid", affected_fields=["valid_5min_points"])
        return result
    for field in ("D_max_hourly", "stress_hourly", "spread_pos_hourly"):
        if field in required_fields and (selected[field].to_numpy(dtype=float) < 0).any():
            result.update(reason_code="negative_proxy_or_positive_spread", affected_fields=[field])
            return result
    result.update(accepted=True, reason_code="passed")
    return result


def resource_for_day(snapshot, target_day, q=0.75, a=1.0, rho=0.5, *, selection_ready=None):
    if not (np.isfinite([q, a, rho]).all() and 0 <= q <= 1 and a >= 0 and 0 <= rho <= 1):
        raise ValueError("invalid resource parameters")
    meta = snapshot["metadata"]
    context = decision_context(
        target_day, meta["training_ready_at"], selection_ready, artifact_id=meta["artifact_id"]
    )
    lib = snapshot["library"]
    upper, groups = [], []
    for hour in range(24):
        rows = lib.loc[lib["HB"] == hour]
        same_season = rows["season"] == context["season"]
        same_type = rows["daytype"] == context["daytype"]
        pools = [
            rows.loc[same_season & same_type],
            rows.loc[same_season],
            rows.loc[same_type],
            rows,
        ]
        chosen = next(
            ((level, pool) for level, pool in enumerate(pools) if pool["day"].nunique() >= 30), None
        )
        if chosen is None:
            raise ValueError(f"insufficient_training_resource_days_hour_{hour}")
        level, pool = chosen
        upper.append(float(a * np.quantile(pool["D_max_hourly"], q, method="linear")))
        groups.append(dict(HB=hour, fallback_level=level, n_unique_days=int(pool["day"].nunique())))
    result = dict(
        schema="common_resource_v1",
        target_day=target_day,
        U=upper,
        E=float(rho * sum(upper)),
        b=context["b"],
        delta_t_h=1.0,
        q_U=float(q),
        a=float(a),
        rho=float(rho),
        groups=groups,
        ready_at=meta["training_ready_at"],
        training_artifact_id=meta["artifact_id"],
        training_content_hash=meta["training_content_hash"],
        sample_kind=meta["sample_kind"],
        purpose="replication",
        units=dict(U="MW", E="MWh", b="dimensionless"),
    )
    result["resource_hash"] = hash_payload(result)
    return result


def calendar_pool(snapshot, target_day, window=15, *, selection_ready=None):
    if window not in (15, 30, 45):
        raise ValueError("expected a 15, 30 or 45-day window")
    meta = snapshot["metadata"]
    decision_context(
        target_day, meta["training_ready_at"], selection_ready, artifact_id=meta["artifact_id"]
    )
    days = snapshot["library"][["day", "daytype"]].drop_duplicates().sort_values("day")
    target = _day(target_day)
    kind = "weekend" if target.weekday() >= 5 else "weekday"
    distance = np.abs(
        days["day"].map(seasonal_coordinate).to_numpy() - seasonal_coordinate(target_day)
    )
    distance = np.minimum(distance, 365 - distance)
    same_type = (days["daytype"] == kind).to_numpy()
    candidates = [
        (w, True, (distance <= w) & same_type)
        for w in [window, *[x for x in (30, 45, 90) if x > window]]
    ]
    candidates.extend([(90, False, distance <= 90), (None, False, np.ones(len(days), dtype=bool))])
    attempts = []
    for level, (width, use_type, mask) in enumerate(candidates):
        pool = days.loc[mask, "day"].tolist()
        attempts.append(dict(window=width, same_daytype=use_type, n_unique_days=len(pool)))
        if len(pool) >= 30:
            return dict(
                target_day=target_day,
                requested_window=window,
                donor_days=pool,
                relaxation_level=level,
                attempts=attempts,
                pool_hash=hash_payload(pool),
            )
    raise ValueError("insufficient_training_donors")
