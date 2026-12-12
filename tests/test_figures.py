import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from annual import figure_metrics as m
from annual.decision_scores import fixed_scores
from annual.inputs import peak_window


class FigureMetricsTests(unittest.TestCase):
    def test_common_reference_days_and_hourly_counts(self):
        profile, differences, days = m.intraday()
        self.assertEqual(len(profile), 8 * 4 * 24)
        self.assertEqual(len(set(days)), 18)
        self.assertEqual(differences.shape, (3, 3, 18, 24))
        for i, budget in enumerate((50, 75, 100)):
            part = profile.loc[budget].mean_simulated_delivery_mw
            for j, method in enumerate(m.METHODS[:-1]):
                expected = part.loc["DR-CVaR"] - part.loc[method]
                np.testing.assert_allclose(
                    expected, differences[i, j].mean(axis=0), atol=1e-8, rtol=1e-12
                )
        self.assertTrue(np.all(np.isfinite(differences)))

    def test_seasonal_baseline_and_full_cap(self):
        loads = m.seasonal_load()
        self.assertEqual(loads.shape, (4, 4, 24))
        prior = pd.read_csv(ROOT / "data/figures/seasonal_profiles.csv")
        for i, season in enumerate(m.SEASONS):
            frame = prior[prior.season == season].sort_values("hour_beginning_ny")
            np.testing.assert_allclose(
                loads[i, 3], frame.dr_cvar_remaining_mw, atol=1e-8, rtol=1e-12
            )

    def test_paired_peak_change(self):
        result = m.peak_decomposition()
        self.assertEqual(result.shape, (96, 3))
        np.testing.assert_allclose(
            result.difference, result.volume + result.timing, atol=2e-9, rtol=0
        )
        dates, _, served, _ = m.arrays()
        peak = np.einsum("bdsmt,dt->bdsm", served, peak_window(dates))
        for season, months in m.SEASONS.items():
            expected = peak[:, np.isin(m.month_numbers(dates), months)].mean(axis=(1, 2))
            for j, method in enumerate(m.METHODS[:-1]):
                np.testing.assert_allclose(
                    result.loc[(season, method), "difference"],
                    expected[:, 3] - expected[:, j],
                    atol=1e-8,
                    rtol=1e-12,
                )

    def test_common_risk_bounds(self):
        losses = np.array([[12.0, 12.0, 12.0], [1.0, 2.0, 90.0]])
        probabilities = np.array([[0.2, 0.3, 0.5], [0.6, 0.2, 0.2]])
        fields = fixed_scores(losses, probabilities)
        self.assertAlmostEqual(fields[0, 0], 12)
        self.assertTrue(np.all(fields[:, 1] <= fields[:, 0]))
        self.assertTrue(np.all(fields[:, 0] <= fields[:, 2]))
        self.assertTrue(np.all(fields[:, 4] <= 0.05 + 1e-13))

    def test_figure_manifest(self):
        data = ROOT / "data/figures"
        manifest = json.loads((data / "pdf_signatures.json").read_bytes())
        self.assertEqual(set(manifest), {"EN", "ZH"})
        self.assertEqual(set(manifest["EN"]), set(manifest["ZH"]))
        for language in ("EN", "ZH"):
            self.assertEqual(
                [int(key[3:5]) for key in sorted(manifest[language])], list(range(1, 10))
            )
        observations = pd.read_csv(data / "daily_levels.csv")
        self.assertEqual(observations.day.nunique(), 362)
        self.assertTrue(
            observations.iloc[:, 1:].apply(lambda series: series.between(0, 1).all()).all()
        )


if __name__ == "__main__":
    unittest.main()
