#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""区间/模糊 DEA 的端点、中心与顺序测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from interval_dea import IntervalDEAModel
from radial_models import RadialModel


def make_data() -> DEAData:
    """A(1,1)、B(2,4)、C(4,3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


class IntervalDEATest(unittest.TestCase):
    def test_zero_uncertainty_matches_radial(self):
        result = IntervalDEAModel("interval", 0.0, "crs").solve(make_data())
        ccr = RadialModel(
            orientation="input", returns_to_scale="crs", score_mode="standard"
        ).solve(make_data())
        np.testing.assert_allclose(result.center_scores, ccr.standard_scores, atol=1e-6)
        np.testing.assert_allclose(result.lower_scores, ccr.standard_scores, atol=1e-6)
        np.testing.assert_allclose(result.upper_scores, ccr.standard_scores, atol=1e-6)

    def test_interval_order(self):
        result = IntervalDEAModel("interval", 0.1, "crs").solve(make_data())
        self.assertTrue(np.all(result.lower_scores <= result.center_scores + 1e-9))
        self.assertTrue(np.all(result.center_scores <= result.upper_scores + 1e-9))
        self.assertTrue(np.all(result.upper_scores >= 0.0))
        np.testing.assert_array_equal(result.ranks, [2, 1, 3])

    def test_fuzzy_mode(self):
        result = IntervalDEAModel("fuzzy", 0.05, "crs").solve(make_data())
        self.assertEqual(result.mode, "fuzzy")
        self.assertTrue(np.all(result.lower_scores <= result.upper_scores + 1e-9))

    def test_vrs_infeasible_endpoint_left_blank(self):
        result = IntervalDEAModel("interval", 0.05, "vrs").solve(make_data())
        np.testing.assert_equal(
            np.isnan(result.lower_scores), np.isnan(result.upper_scores)
        )
        for index in range(len(result.dmu_names)):
            if np.isnan(result.lower_scores[index]):
                self.assertTrue(result.notes)
            else:
                self.assertLessEqual(result.lower_scores[index],
                                     result.upper_scores[index] + 1e-9)

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            IntervalDEAModel("other")
        with self.assertRaises(ValueError):
            IntervalDEAModel("interval", 1.0)

    def test_records(self):
        result = IntervalDEAModel("interval", 0.1).solve(make_data())
        record = result.to_records()[0]
        self.assertIn("lower_score", record)
        self.assertIn("upper_score", record)
        self.assertIn("midpoint_score", record)


if __name__ == "__main__":
    unittest.main()
