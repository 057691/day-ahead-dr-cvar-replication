import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from annual.fidelity import compare_case, full_library_fidelity
from annual.figure_metrics import background_levels
from dispatch.case import read_settings
from reproduce.prepare_background import observations


class CaseChecks(unittest.TestCase):
    def test_fixed_plan_regret_uses_both_optimum_bounds(self):
        config, model = read_settings(ROOT / "config/dispatch.json")
        limits = json.loads((ROOT / "config/annual.json").read_bytes())["fidelity"]
        bank = {
            "A": np.array([[1.0, 1.0]]),
            "w": np.array([[3.0, 3.0]]),
            "p": np.array([0.5, 0.5]),
            "resource": {"U_mw": [4.0], "delta_t_h": [1.0], "peak_flag": [0]},
        }
        full = {
            "certified": True,
            "commitment_mw": [1.5],
            "lower_bound": 1.499,
            "upper_bound": 1.5,
        }
        with patch("annual.fidelity.solve_policy", return_value=full):
            check = full_library_fidelity(bank, [2.0], model, config["solver"], limits)
            metrics = check["full_library_fidelity"]
            self.assertAlmostEqual(metrics["risk_upper"], (3.0 - 1.499) / 1.5)
            self.assertEqual(metrics["hourly_error"], 0.125)
            self.assertFalse(check["within_thresholds"]["risk_upper"])
            full["lower_bound"] = 1.0
            with self.assertRaises(ArithmeticError):
                full_library_fidelity(bank, [2.0], model, config["solver"], limits)

    def test_reference_checks_flag_the_changed_fields(self):
        path = ROOT / "data/case/reference.json"
        reference = json.loads(path.read_bytes())
        result = json.loads(path.read_bytes())
        result["input_sha256"] = result["input_arrays_sha256"]
        result["replay"] = {"DR-CVaR": result["replay_dr_cvar"]}
        metrics = result["full_library_fidelity"]
        tolerance = json.loads((ROOT / "config/annual.json").read_bytes())["tolerance"]
        self.assertEqual(compare_case(result, metrics, reference, tolerance), [])
        result["policies"]["SO-CVaR"]["commitment_mw"][0] += 1
        metrics["risk_upper"] += 0.001
        result["replay"]["DR-CVaR"]["loss_points"] += 1
        self.assertCountEqual(
            compare_case(result, metrics, reference, tolerance),
            [
                "policies.SO-CVaR.commitment_mw",
                "full_library_fidelity.risk_upper",
                "replay.loss_points",
            ],
        )


class BackgroundChecks(unittest.TestCase):
    def test_temperature_before_first_market_hour(self):
        with tempfile.TemporaryDirectory() as folder:
            market = Path(folder) / "market.csv"
            market.write_text(
                "Timestamp_UTC,RT_Load,RT_LMP,DA_LMP,Temperature,RelHumidity\n"
                "2019-01-01 05:00:00+00:00,5000,9,11,8,74\n"
                "2025-12-31 23:55:00+00:00,4200,12,8,6,75\n",
                encoding="utf8",
            )
            station = Path(folder) / "station.csv"
            station.write_text(
                "Timestamp_UTC,Temperature,RelHumidity\n"
                "2019-01-01 00:51:00+00:00,6,80\n"
                "2019-01-01 02:51:00+00:00,7,73\n"
                "2019-01-01 04:51:00+00:00,8,74\n"
                "2019-01-01 05:51:00+00:00,10,76\n",
                encoding="utf8",
            )
            data = observations(market, station)
            self.assertEqual(data.loc["2019-01-01 04:55", "Temperature"], 9.5)
            self.assertEqual(data.loc["2019-01-01 05:00", "Temperature"], 8)
            self.assertTrue(np.isnan(data.loc["2019-01-01 05:00", "RT_LMP"]))

    def test_daily_scaling_and_duplicate_hours(self):
        levels = pd.read_csv(ROOT / "data/figures/daily_levels.csv")
        frame = pd.DataFrame(
            {
                "operating_day_id": np.repeat(levels.day.to_numpy(), 24),
                "hour_in_day": np.tile(np.arange(1, 25), len(levels)),
                "Temperature_hourly": np.repeat(levels.temperature.to_numpy(), 24),
                "stress_hourly": np.repeat(levels.stress.to_numpy(), 24),
                "spread_pos_hourly": np.repeat(levels.spread.to_numpy(), 24),
            }
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "background.csv"
            frame.to_csv(path, index=False)
            np.testing.assert_allclose(background_levels(path), levels.iloc[:, 1:], atol=1e-10)
            frame.loc[0, "hour_in_day"] = 2
            frame.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                background_levels(path)


if __name__ == "__main__":
    unittest.main()
