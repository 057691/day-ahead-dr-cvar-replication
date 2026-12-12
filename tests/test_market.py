from datetime import date
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import warnings
import zipfile
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from market.nyiso import MarketArchive, parse_day
from market.observations import align_market, hourly_market
from reproduce import prepare_market


def readings(day="04/04/2021", value=1200, column="Load"):
    return f"Time Stamp,Name,{column}\n{day} 00:00:00,N.Y.C.,{value}\n{day} 00:05:00,N.Y.C.,{value}\n".encode()


def packed(*members):
    out = BytesIO()
    with zipfile.ZipFile(out, "w") as archive, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for name, payload in members:
            archive.writestr(name, payload)
    return out.getvalue()


class MarketTests(unittest.TestCase):
    day = date(2021, 4, 4)

    def test_month_member_product_and_timestamp_must_match(self):
        valid = readings()
        for bad in [
            packed(("20210408pal.csv", readings("04/08/2021"))),
            packed(("20210404pal.csv", readings("04/08/2021"))),
            packed(("20210404realtime_zone.csv", valid)),
            packed(("20210404pal.csv", valid), ("20210404pal.csv", valid)),
            packed(("../20210404pal.csv", valid)),
            valid + b"04/05/2021 00:00:00,N.Y.C.,4\n",
        ]:
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                parse_day(bad, self.day, "RT_Load")

    def test_wrong_supplied_cache_is_preserved_and_repair_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "pal/20210404pal.csv"
            original.parent.mkdir()
            bad = readings("04/08/2021")
            original.write_bytes(bad)
            body = packed(
                ("safe/20210404pal.csv", readings()),
                ("20210405pal.csv", readings("04/05/2021", 1201)),
            )
            with MarketArchive(root, online=True) as archive:
                archive.session.get = Mock(return_value=Mock(status_code=200, content=body))
                self.assertEqual(archive.read(self.day, "RT_Load").tolist(), [1200, 1200])
                self.assertEqual(archive.read(date(2021, 4, 5), "RT_Load").tolist(), [1201, 1201])
                self.assertEqual(archive.session.get.call_count, 1)
            self.assertEqual(original.read_bytes(), bad)
            with MarketArchive(root) as archive:
                self.assertEqual(archive.read(self.day, "RT_Load").tolist(), [1200, 1200])

    def test_negative_prices_and_zone_filter(self):
        data = readings(value=-3, column="LBMP") + b"04/04/2021 00:05:00,LONGIL,100\n"
        for field, suffix in (("DA_LMP", "damlbmp_zone"), ("RT_LMP", "realtime_zone")):
            self.assertEqual(
                parse_day(packed((f"20210404{suffix}.csv", data)), self.day, field).tolist(),
                [-3, -3],
            )

    def test_missing_dates_in_a_valid_month_are_not_downloaded_again(self):
        body = packed(("20210408pal.csv", readings("04/08/2021")))
        with tempfile.TemporaryDirectory() as folder:
            with MarketArchive(folder, online=True) as archive:
                archive.session.get = Mock(return_value=Mock(status_code=200, content=body))
                for n in range(1, 8):
                    with self.assertRaises(ValueError):
                        archive.read(date(2021, 4, n), "RT_Load")
                self.assertEqual(archive.read(date(2021, 4, 8), "RT_Load").tolist(), [1200, 1200])
                archive.session.get.assert_called_once()
            with MarketArchive(folder, online=True) as archive:
                archive.session.get = Mock(side_effect=AssertionError("unexpected download"))
                with self.assertRaises(ValueError):
                    archive.read(self.day, "RT_Load")

    def test_fall_back_uses_load_time_zone(self):
        payload = (
            "Time Stamp,Time Zone,Name,Load\n"
            "11/07/2021 00:00:00,EDT,N.Y.C.,1000\n11/07/2021 01:00:00,EDT,N.Y.C.,1100\n"
            "11/07/2021 01:00:00,EST,N.Y.C.,1200\n11/07/2021 02:00:00,EST,N.Y.C.,1300\n"
        ).encode()
        result = parse_day(payload, date(2021, 11, 7), "RT_Load")
        self.assertEqual(result.index.hour.tolist(), [4, 5, 6, 7])
        self.assertEqual(result.to_list(), [1000, 1100, 1200, 1300])
        single = parse_day(
            payload.replace(b"11/07/2021 01:00:00,EDT,N.Y.C.,1100\n", b""),
            date(2021, 11, 7),
            "RT_Load",
        )
        self.assertEqual(single.index.hour.tolist(), [4, 6, 7])

    def test_fall_back_uses_price_file_order(self):
        payload = (
            b"Time Stamp,Name,LBMP\n11/07/2021 01:00,N.Y.C.,10\n"
            b"11/07/2021 01:00,LONGIL,99\n11/07/2021 01:00,N.Y.C.,20\n"
        )
        for product in ("RT_LMP", "DA_LMP"):
            result = parse_day(payload, date(2021, 11, 7), product)
            self.assertEqual(result.index.hour.tolist(), [5, 6])
            self.assertEqual(result.to_list(), [10, 20])

    def test_unlabelled_single_price_does_not_guess_the_fall_back_hour(self):
        payload = (
            b"Time Stamp,Name,LBMP\n11/07/2021 00:00,N.Y.C.,10\n"
            b"11/07/2021 01:00,N.Y.C.,20\n11/07/2021 02:00,N.Y.C.,30\n"
        )
        result = parse_day(payload, date(2021, 11, 7), "DA_LMP")
        self.assertEqual(result.index.hour.tolist(), [4, 7])

    def test_first_study_day_uses_csv_precision_and_no_december_prices(self):
        def read(day, product):
            self.assertEqual(day, date(2019, 1, 1))
            index = pd.date_range("2019-01-01T05:05Z", periods=2, freq="5min")
            return pd.Series([4150.00015, 4150.00025], index=index)

        with patch.object(MarketArchive, "read", side_effect=read):
            frame, _ = prepare_market.assemble("unused", "2019-01-01", "2019-01-01")
        self.assertTrue(pd.isna(frame.RT_LMP.iloc[0]))
        self.assertEqual(frame.RT_Load.iloc[1:3].tolist(), [4150.0001, 4150.0003])

    def test_realtime_accepts_only_the_following_midnight(self):
        data = b"Time Stamp,Name,LBMP\n04/04/2021 00:05,N.Y.C.,10\n04/05/2021 00:00,N.Y.C.,12\n"
        self.assertEqual(parse_day(data, self.day, "RT_LMP").tolist(), [10, 12])
        with self.assertRaises(ValueError):
            parse_day(data.replace(b"04/05/2021 00:00", b"04/05/2021 00:05"), self.day, "RT_LMP")

    def test_positive_part_precedes_hourly_average(self):
        frame = pd.DataFrame(
            {"RT_Load": 1.0, "RT_LMP": [-2.0, 2.0] * 6, "DA_LMP": 0.0},
            index=pd.date_range("2021-04-04T04:00Z", periods=12, freq="5min"),
        )
        row = hourly_market(frame).iloc[0]
        self.assertEqual(
            (row.day, row.hour, row.valid_price_points, row.positive_spread),
            ("2021-04-04", 0, 12, 1.0),
        )

    def test_last_day_ahead_hour_covers_twelve_local_intervals(self):
        grid = pd.date_range("2025-08-20T04:00Z", periods=288, freq="5min")
        market = {
            "DA_LMP": pd.Series(5.0, index=grid[::12]),
            "RT_LMP": pd.Series(7.0, index=grid),
            "RT_Load": pd.Series(2000.0, index=grid),
        }
        hourly = hourly_market(align_market(market, grid))
        self.assertEqual(hourly.hour.to_list(), list(range(24)))
        self.assertEqual(hourly.valid_price_points.to_list(), [12] * 24)
