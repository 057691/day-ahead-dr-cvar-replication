import csv
from fractions import Fraction
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dispatch import baselines, case, geometry, models, risk, selection
from dispatch.bounds import directed_box_bound


def fixture():
    A = np.array([[0.2, 1.5, 2.0], [2.0, 0.8, 0.1]])
    w = np.array([[5.0, 12.0, 1.0], [9.0, 2.0, 8.0]])
    stress = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    p = np.array([0.25, 0.25, 0.5])
    resource = {
        "U_mw": [2.0, 2.0],
        "E_mwh": 1.0,
        "delta_t_h": [1.0, 1.0],
        "peak_flag": [1, 0],
        "resource_hash": "two-hour-synthetic",
    }
    return A, w, stress, p, resource


class DispatchChecks(unittest.TestCase):
    def test_exact_merging_and_frozen_probability(self):
        A, w, stress, p, resource = fixture()
        bank = geometry.canonical_bank(A, w, stress, p, resource)
        indexes = [2, 0, 1, 0, 2]
        split = geometry.canonical_bank(
            A[:, indexes],
            w[:, indexes],
            stress[:, indexes],
            [0.5, 0.125, 0.25, 0.125, 0.0],
            resource,
        )
        self.assertEqual(bank["canonical_ids"], split["canonical_ids"])
        np.testing.assert_array_equal(bank["p"], split["p"])
        self.assertEqual(split["original_zero_weight_indices"], [4])
        ref = json.loads((ROOT / "data/case/reference.json").read_bytes())
        with (ROOT / "data/case/draws.csv").open(newline="", encoding="utf8") as stream:
            dates = [r["donor_day"] for r in csv.DictReader(stream)]
        self.assertEqual(
            (len(dates), len(set(dates)), len(ref["selection"]["medoids"])), (100, 56, 24)
        )
        np.testing.assert_array_equal(
            ref["p"], [dates.count(day) / 100 for day in ref["canonical_donor_days"]]
        )

    def test_positive_representative_mass_in_a_distance_tie(self):
        p = np.array([0.2, 0.3, 0.5])
        assigned, weights = geometry.assign(np.zeros((3, 3)), [0, 2], p)
        np.testing.assert_array_equal(assigned, [0, 0, 2])
        np.testing.assert_array_equal(weights, [0.5, 0.5])

    def test_fractional_cvar_atom_and_kl_support(self):
        self.assertAlmostEqual(risk.weighted_cvar([1, 3, 9], [0.5, 0.4, 0.1], 0.7), 5.0)
        answer = risk.worst_case_kl([1, 8, 1000], [0.5, 0.5, 0.0], 0.05)
        self.assertEqual(answer["q"][2], 0.0)
        self.assertLessEqual(answer["kl"], 0.05)
        self.assertGreaterEqual(answer["dual"], answer["primal"])

    def test_directed_dual_certifies_known_lp(self):
        A = sparse.csr_matrix([[-1.0]])
        empty = sparse.csr_matrix((0, 1))
        cert = directed_box_bound([3.0], A, [-2.0], empty, [], [0.0], [5.0], [-3.0], [])
        self.assertEqual(Fraction(cert["decimal_lower"]), Fraction(6))
        self.assertLessEqual(cert["lower_bound"], 6.0)
        self.assertGreaterEqual(cert["upper_endpoint"], 6.0)

    def test_bypass_and_missing_solver(self):
        bank = geometry.canonical_bank(*fixture())
        cfg, model = case.read_settings(ROOT / "config/dispatch.json")
        answer = selection.select(bank, cfg["selection"], model, cfg["solver"])
        self.assertEqual(answer["status"], "bypassed")
        np.testing.assert_array_equal(answer["q"], bank["p"])
        with self.assertRaisesRegex(ValueError, "six finite"):
            selection.select(bank, cfg["selection"], model, cfg["solver"], score_weights=[1, 2])
        with patch.dict(sys.modules, {"gurobipy": None}):
            with self.assertRaisesRegex(RuntimeError, "gurobipy is required"):
                models.gurobi()

    def test_replay_recomputes_the_daily_maximum(self):
        _, _, _, _, resource = fixture()
        policy = {"M": {"certified": True, "commitment_mw": [4.0, 0.0]}}
        data = {
            "load": np.array([10.0, 9.0]),
            "capacity": np.array([3.0, 0.0]),
            "exposure": np.array([2.0, 0.0]),
        }
        got = case.replay(policy, data, resource, (1.0, 0.25, 0.5))["M"]
        self.assertEqual(got["peak_reduction_mw"], 1.0)
        self.assertEqual(got["delivered_mwh"], 3.0)
        self.assertEqual(got["loss_points"], 2.5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evaluation.csv"
            path.write_text(
                "day,hour,load_mw,positive_spread\n2025-08-20,0,10,1\n", encoding="utf8"
            )
            with self.assertRaisesRegex(ValueError, "availability_mw"):
                case.read_evaluation(path, "2025-08-20", 2)

    def test_geometry_and_sinkhorn_weights(self):
        bank = geometry.canonical_bank(*fixture())
        distance = baselines.path_distance(bank)
        medoids = baselines.kmedoids(distance, bank["p"], 2)
        assigned, q = geometry.assign(distance, medoids, bank["p"])
        np.testing.assert_allclose(q, [bank["p"][assigned == m].sum() for m in medoids])
        soft = baselines.sinkhorn(bank, 2, time.perf_counter() + 30)
        np.testing.assert_allclose(soft["soft_assignment"].sum(axis=0), soft["q"], atol=1e-12)
        np.testing.assert_allclose(soft["soft_assignment"].sum(axis=1), bank["p"], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
