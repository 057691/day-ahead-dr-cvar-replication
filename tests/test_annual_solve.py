from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from annual import solve
from annual.solve_inputs import index, nearest_bits, precision_index, scaled_bank
from dispatch import models, optimization


def toy():
    resource = {
        "U_mw": [2.0, 2.0], "E_mwh": 2.0, "delta_t_h": [1, 1],
        "peak_flag": [1, 0], "resource_hash": "example",
    }
    data = models.prepare(
        [[1.5, 0.2], [1.0, 2.0]], [[2, 8], [3, 4]], [0.3, 0.7], resource, [1, 0.25, 0.5]
    )
    data["resource"]["resource_hash"] = resource["resource_hash"]
    return data


class AnnualSolveTests(unittest.TestCase):
    def test_complete_grid_without_solving(self):
        days, seeds, tracks = solve.cohort()
        self.assertEqual(len(days) * len(seeds) * len(tracks) * len(optimization.METHODS), 56640)
        self.assertEqual(tracks, [f"K24_{b}" for b in (50, 60, 70, 75, 80, 85, 90, 100)])
        refs = index()
        with np.load(ROOT / "data/annual/representatives.npz", allow_pickle=False) as z:
            sizes = z["canonical_count"]
        for d, day in enumerate(days):
            for s, seed in enumerate(seeds):
                order = list(map(int, refs[day, seed]["canonical_to_draw"].split()))
                self.assertEqual(len(order), len(set(order)))
                self.assertTrue(set(order) <= set(range(100)))
                self.assertTrue((sizes[:, d, s] == len(order)).all())
        with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
            solve.cohort(days=["2025-01-01"])
        with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
            solve.cohort(seeds=[seeds[0], seeds[0]])

    def test_binary64_alignment_preserves_high_precision(self):
        proxies, limits = precision_index()
        self.assertEqual((len(proxies), len(limits)), (1799, 354))
        values = np.array([0.0, 2.0, 1000.12345678])
        refit = np.array([0.0, np.nextafter(2.0, 0.0), values[2] + 1e-11])
        low = values.view(np.uint64).astype(np.uint32)
        corrected, error = nearest_bits(refit, low)
        np.testing.assert_array_equal(corrected, values)
        self.assertLess(error, 1e-8)
        with self.assertRaises(ValueError):
            nearest_bits(values + 1e-7, low)

    def test_budget_and_selection_comparison_by_first_draw(self):
        base = toy()
        raised = scaled_bank(base, 75)
        self.assertEqual(raised["resource"]["E_mwh"], 3)
        self.assertEqual(base["resource"]["E_mwh"], 2)
        record = {
            "track": "K24_50", "donor_sha256": "same", "canonical_to_draw": "1 2 0",
            "selection": {"medoids": [0, 2], "q": [0.75, 0.25]},
        }
        ref = {"donor_sha256": "same", "canonical_to_draw": "0 1 2"}
        reps = {
            "budget_pct": np.array([50]), "selected_count": np.array([[[2]]]),
            "medoid_index": np.array([[[[0, 1]]]]),
            "nominal_probability": np.array([[[[0.25, 0.75]]]]),
        }
        self.assertEqual(solve.compare_selection(record, ref, reps, 0, 0), "match")
        record["selection"]["q"].reverse()
        self.assertEqual(solve.compare_selection(record, ref, reps, 0, 0), "different_mass")
        ref["donor_sha256"] = "different"
        self.assertEqual(solve.compare_selection(record, ref, reps, 0, 0), "different_donors")
