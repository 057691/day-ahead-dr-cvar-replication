from __future__ import annotations

from datetime import date, timedelta
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
import os
import re
import zipfile

import numpy as np
import pandas as pd
import requests

from .download import download

BASE = "https://mis.nyiso.com/public/csv"
TIMEZONE = "America/New_York"
PRODUCTS = {
    "RT_LMP": ("realtime", "realtime_zone", ("LBMP ($/MWHr)", "LBMP")),
    "DA_LMP": ("damlbmp", "damlbmp_zone", ("LBMP ($/MWHr)", "LBMP")),
    "RT_Load": ("pal", "pal", ("Load", "Integrated Load", "MW Value")),
}


def archive_names(day: date, product: str):
    folder, suffix, _ = PRODUCTS[product]
    prefix = day.strftime("%Y%m01")
    return folder, [
        f"{prefix}{sep}{suffix}_csv{ext}"
        for ext in (".zip", ".csv.zip", ".csv")
        for sep in ("", "_")
    ]


class MissingDay(ValueError):
    """The monthly archive contains this product but omits the requested day."""


def member_for_day(archive: zipfile.ZipFile, day: date, product: str):
    base = PRODUCTS[product][1]
    expected = {
        f"{day:%Y%m%d}{sep}{name}.csv" for sep in ("", "_") for name in (base, base + "_csv")
    }
    matches = []
    for member in archive.infolist():
        if member.is_dir() or PurePosixPath(member.filename).name.lower() not in expected:
            continue
        parts = member.filename.split("/")
        if any(not p or p in (".", "..") or ":" in p or "\\" in p for p in parts):
            raise ValueError("unexpected archive member path")
        matches.append(member)
    if not matches:
        pattern = re.compile(rf"{day:%Y%m}\d{{2}}_?{base}(_csv)?\.csv", re.I)
        if any(pattern.fullmatch(PurePosixPath(p).name) for p in archive.namelist()):
            raise MissingDay(f"{day}/{product}: missing daily file in monthly archive")
    if len(matches) != 1:
        raise ValueError(f"{day}/{product}: expected one matching member, found {len(matches)}")
    return matches[0]


def parse_day(payload: bytes, day: date, product: str) -> pd.Series:
    stream = BytesIO(payload)
    if zipfile.is_zipfile(stream):
        with zipfile.ZipFile(stream) as archive:
            stream = BytesIO(archive.read(member_for_day(archive, day, product)))
    stream.seek(0)
    table = pd.read_csv(stream, dtype=str, low_memory=False)
    names = {str(c).strip().casefold(): c for c in table.columns}

    def column(options):
        for option in options:
            if option.casefold() in names:
                return names[option.casefold()]
        raise ValueError(f"{product}: missing one of {options}")

    local = pd.to_datetime(
        table[column(("Time Stamp", "Timestamp"))].str.strip(), format="mixed", errors="coerce"
    )
    on_day = local.dt.date == day
    # Keep the next day's midnight label for interval-end prices.
    next_midnight = pd.Timestamp(day + timedelta(days=1))
    ends_at_midnight = (
        product == "RT_LMP"
        and on_day.any()
        and local.min() > pd.Timestamp(day)
        and (on_day | local.eq(next_midnight)).all()
    )
    if local.isna().any() or not (on_day.all() or ends_at_midnight):
        raise ValueError(f"{product}: invalid or off-date timestamps in {day} response")
    zone = table[column(("Name", "Zone Name"))] == "N.Y.C."
    # NYISO labels load with EDT/EST and lists the two price hours in time order.
    timestamps = local[zone]
    if "time zone" in names:
        flags = table.loc[zone, names["time zone"]].str.strip().map({"EDT": True, "EST": False})
        if flags.isna().any():
            raise ValueError(f"{day}: invalid NYISO time zone")
        ambiguous = flags.to_numpy(dtype=bool)
    else:
        repeated = not timestamps.is_monotonic_increasing or not timestamps.is_unique
        ambiguous = "infer" if repeated else "NaT"
    utc = timestamps.dt.tz_localize(
        TIMEZONE, ambiguous=ambiguous, nonexistent="NaT"
    ).dt.tz_convert("UTC")
    values = pd.to_numeric(table.loc[zone, column(PRODUCTS[product][2])], errors="coerce")
    result = pd.Series(
        values.to_numpy(), index=pd.DatetimeIndex(utc, name="Timestamp_UTC"), name=product
    )
    result = result.loc[result.index.notna()].sort_index(kind="stable")
    if result.empty or not np.isfinite(result).any():
        raise ValueError(f"{day}: no usable Zone J {product} readings")
    return result


class MarketArchive:
    """Prefer local files and cache validated downloads separately."""

    def __init__(self, root, *, online=False, refresh=False):
        self.root = Path(root)
        self.online = online
        self.refresh = refresh
        self.session = requests.Session()
        self._last = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.session.close()

    def read(self, day: date, product: str) -> pd.Series:
        folder, names = archive_names(day, product)
        errors = []
        key = (product, day.strftime("%Y%m"))
        daily = self.root / folder / f"{day:%Y%m%d}{PRODUCTS[product][1]}.csv"
        if daily.is_file():
            try:
                return parse_day(daily.read_bytes(), day, product)
            except (ValueError, zipfile.BadZipFile, IndexError) as exc:
                errors.append(str(exc))
        if key in self._last:
            try:
                return parse_day(self._last[key], day, product)
            except (ValueError, zipfile.BadZipFile) as exc:
                errors.append(str(exc))
        manual = [self.root / folder / name for name in names]
        fetched = self.root / ".fetched" / folder
        cached = [] if self.refresh else [fetched / name for name in names]
        for path in [*manual, *cached]:
            if not path.is_file():
                continue
            try:
                payload = path.read_bytes()
                result = parse_day(payload, day, product)
            except (ValueError, zipfile.BadZipFile, IndexError) as exc:
                if isinstance(exc, MissingDay) and path.parent == fetched:
                    raise
                errors.append(str(exc))
                continue
            if zipfile.is_zipfile(BytesIO(payload)):
                self._remember(key, payload)
            return result
        if self.online:
            for name in names:
                url = f"{BASE}/{folder}/{name}"
                response = download(self.session, url, timeout=(10, 90))
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                missing = None
                try:
                    result = parse_day(response.content, day, product)
                except MissingDay as exc:
                    missing = exc
                except (ValueError, zipfile.BadZipFile, IndexError) as exc:
                    errors.append(str(exc))
                    continue
                fetched.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=fetched, delete=False) as temp:
                    temp.write(response.content)
                    temp_path = Path(temp.name)
                try:
                    os.replace(temp_path, fetched / name)
                finally:
                    temp_path.unlink(missing_ok=True)
                if zipfile.is_zipfile(BytesIO(response.content)):
                    self._remember(key, response.content)
                if missing is not None:
                    raise missing
                return result
        reason = "; ".join(errors[-2:]) or f"no source for {folder}/{names[0]}"
        raise ValueError(f"{day} {product}: {reason}")

    def _remember(self, key, payload):
        for previous in list(self._last):
            if previous[0] == key[0]:
                del self._last[previous]
        self._last[key] = payload
