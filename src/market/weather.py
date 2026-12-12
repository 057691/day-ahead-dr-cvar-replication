from io import StringIO
import time

import pandas as pd
import requests

from .download import download

IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
STUDY_TEMPERATURE_OFFSET_C = 1.5


def station_data(session, start, end):
    params = {
        "station": "NYC",
        "network": "NY_ASOS",
        "data": ["tmpf", "dwpf", "relh"],
        "sts": f"{start}T00:00:00Z",
        "ets": f"{end}T23:59:59Z",
        "tz": "UTC",
        "format": "onlycomma",
        "latlon": "no",
    }
    response = download(session, IEM_URL, params=params, timeout=(10, 120))
    response.raise_for_status()
    raw = pd.read_csv(StringIO(response.text), comment="#", na_values=["M", "T"])
    if raw.empty:
        raise ValueError(f"no NYC station observations in {start} through {end}")
    index = pd.to_datetime(raw.pop("valid"), utc=True, errors="raise")
    raw.index = pd.DatetimeIndex(index, name="Timestamp_UTC")
    result = pd.DataFrame(index=raw.index)
    for col, name in (("tmpf", "Temperature"), ("dwpf", "DewPoint")):
        result[name] = (pd.to_numeric(raw[col], errors="coerce") - 32) * 5 / 9
    result["RelHumidity"] = pd.to_numeric(raw["relh"], errors="coerce")
    return result.loc[result.Temperature.isna() | result.Temperature.between(-40, 50)]


def supplementary_data(session, start, end):
    fields = {
        "temperature_2m": "Temperature_OM",
        "relative_humidity_2m": "RelHumidity_OM",
        "dew_point_2m": "DewPoint_OM",
        "wind_speed_10m": "WindSpeed",
    }
    params = {
        "latitude": 40.7851,
        "longitude": -73.9683,
        "start_date": str(start),
        "end_date": str(end),
        "hourly": ",".join(fields),
        "timezone": "UTC",
        "wind_speed_unit": "ms",
        "temperature_unit": "celsius",
    }
    response = download(session, OPEN_METEO_URL, params=params, timeout=(10, 120))
    response.raise_for_status()
    raw = pd.DataFrame(response.json()["hourly"])
    raw.index = pd.DatetimeIndex(pd.to_datetime(raw.pop("time"), utc=True), name="Timestamp_UTC")
    return raw.rename(columns=fields)


def fetch_period(start, end, source, *, cache):
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        raise ValueError("end date must be on or after start date")
    sources = {"iem": (station_data, "Y"), "open-meteo": (supplementary_data, "M")}
    fetch, frequency = sources[source]
    folder = cache / source
    folder.mkdir(parents=True, exist_ok=True)
    chunks = []
    requested = False
    with requests.Session() as session:
        for period in pd.period_range(start, end, freq=frequency):
            first = max(start, period.start_time).date()
            last = min(end, period.end_time).date()
            path = folder / f"{first}_{last}.csv"
            if not path.exists():
                if requested and source == "iem":
                    time.sleep(1)
                chunk = fetch(session, first, last)
                requested = True
                partial = path.with_suffix(".part")
                chunk.to_csv(partial)
                partial.replace(path)
            chunks.append(read_weather(path))
    data = pd.concat(chunks).sort_index(kind="stable")
    return data.loc[~data.index.duplicated(keep="first")]


def read_weather(path):
    frame = pd.read_csv(path)
    frame.index = pd.DatetimeIndex(
        pd.to_datetime(frame.pop("Timestamp_UTC"), utc=True), name="Timestamp_UTC"
    )
    return frame.sort_index(kind="stable")


def merge_weather(market, station, secondary=None):
    weather = station.loc[~station.index.duplicated(keep="first")].copy()
    if secondary is not None:
        aligned = secondary.reindex(weather.index)
        weather["Temperature"] = weather.Temperature.fillna(aligned.Temperature_OM)
        weather["WindSpeed"] = aligned.WindSpeed
        for field in ("RelHumidity", "DewPoint"):
            if field not in weather:
                weather[field] = aligned[field + "_OM"]
    # The study used a fixed urban heat island offset for both temperature sources.
    weather["Temperature"] = weather["Temperature"] + STUDY_TEMPERATURE_OFFSET_C
    result = market.copy()
    for name in weather:
        result[name] = (
            pd.to_numeric(weather[name], errors="coerce")
            .resample("5min")
            .last()
            .ffill(limit=24)
            .reindex(market.index)
        )
    return result.loc[result.RT_Load.isna() | (result.RT_Load > 0)]
