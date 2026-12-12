from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from market.weather import fetch_period, merge_weather


def station_response(day):
    return Mock(
        text=f"station,valid,tmpf,dwpf,relh\nNYC,{day} 00:51,50,41,70\n",
        status_code=200,
    )


class WeatherTests(unittest.TestCase):
    def test_study_offset_applies_once_after_gap_filling(self):
        grid = pd.date_range("2025-05-01", periods=2, freq="5min", tz="UTC")
        market = pd.DataFrame({"RT_Load": [1, 2]}, index=grid)
        station = pd.DataFrame({"Temperature": [10, None], "RelHumidity": [70, 71]}, index=grid)
        supplement = pd.DataFrame(
            {"Temperature_OM": [9, 11], "DewPoint_OM": [8, 9], "WindSpeed": [0, 1]}, index=grid
        )
        result = merge_weather(market, station, supplement)
        self.assertEqual(result.Temperature.tolist(), [11.5, 12.5])
        self.assertEqual(result.RelHumidity.tolist(), [70, 71])
        self.assertEqual(result.DewPoint.tolist(), [8, 9])
        self.assertEqual(station.Temperature.iloc[0], 10)
        self.assertEqual(supplement.Temperature_OM.iloc[1], 11)

    @patch("market.download.time.sleep")
    @patch("requests.Session.get")
    def test_rate_limit_and_interrupted_transfer(self, get, sleep):
        busy = requests.Response()
        busy.status_code = 429
        busy.headers["Retry-After"] = "12"
        get.side_effect = [
            busy,
            requests.exceptions.ChunkedEncodingError(),
            station_response("2020-01-01"),
        ]
        with tempfile.TemporaryDirectory() as folder, patch("builtins.print"):
            frame = fetch_period("2020-01-01", "2020-01-01", "iem", cache=Path(folder))
        self.assertEqual(frame.Temperature.tolist(), [10])
        self.assertEqual(get.call_count, 3)
        sleep.assert_any_call(12)

    @patch("market.weather.time.sleep")
    @patch("requests.Session.get")
    def test_resume_skips_completed_year_and_preserves_partial_dates(self, get, sleep):
        bad = requests.Response()
        bad.status_code = 400
        get.side_effect = [station_response("2019-12-31"), bad, station_response("2020-01-01")]
        with tempfile.TemporaryDirectory() as folder:
            args = ("2019-12-31", "2020-01-01", "iem")
            with self.assertRaises(requests.HTTPError):
                fetch_period(*args, cache=Path(folder))
            frame = fetch_period(*args, cache=Path(folder))
            again = fetch_period(*args, cache=Path(folder))
        self.assertEqual(get.call_count, 3)
        sleep.assert_called_once_with(1)
        self.assertEqual(frame.index.year.tolist(), [2019, 2020])
        self.assertEqual(get.call_args.kwargs["params"]["sts"], "2020-01-01T00:00:00Z")
        pd.testing.assert_frame_equal(frame, again)
