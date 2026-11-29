#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""随机 DEA 的模拟分布、可复现性与校验测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from radial_models import RadialModel
from stochastic_dea import StochasticDEAModel


def make_data() -> DEAData:
    """A(1,1)、B(2,4)、C(4,3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


class StochasticDEATest(unittest.TestCase):
    def test_zero_sigma_matches_radial(self):
        result = StochasticDEAModel(0.0, 50, 1, "crs").solve(make_data())
        ccr = RadialModel(
            orientation="input", returns_to_scale="crs", score_mode="standard"
        ).solve(make_data())
        np.testing.assert_allclose(result.mean_scores, ccr.standard_scores, atol=1e-6)
        np.testing.assert_allclose(result.std_scores, 0.0, atol=1e-9)
        np.testing.assert_allclose(result.percentiles[:, 0],
                                   ccr.standard_scores, atol=1e-6)

    def test_reproducible_with_seed(self):
        first = StochasticDEAModel(0.1, 30, 7, "crs").solve(make_data())
        second = StochasticDEAModel(0.1, 30, 7, "crs").solve(make_data())
        np.testing.assert_allclose(first.mean_scores, second.mean_scores)

    def test_distribution_summary(self):
        result = StochasticDEAModel(0.1, 50, 11, "crs").solve(make_data())
        self.assertTrue(np.all(result.std_scores >= 0.0))
        self.assertTrue(np.all(result.percentiles[:, 0] <= result.percentiles[:, 1]))
        self.assertTrue(np.all(result.percentiles[:, 1] <= result.percentiles[:, 2]))
        self.assertTrue(np.all(
            (result.efficiency_probability >= 0.0)
            & (result.efficiency_probability <= 1.0)
        ))
        np.testing.assert_array_equal(result.ranks, [2, 1, 3])

    def test_invalid_parameters(self):
        with self.assertRaises(ValueError):
            StochasticDEAModel(-0.1)
        with self.assertRaises(ValueError):
            StochasticDEAModel(0.1, 0)
        with self.assertRaises(ValueError):
            StochasticDEAModel(0.1, 10, None, "other")

    def test_records(self):
        result = StochasticDEAModel(0.05, 20, 3).solve(make_data())
        record = result.to_records()[0]
        for key in ("mean_score", "std_score", "p05", "p95",
                    "efficiency_probability"):
            self.assertIn(key, record)


if __name__ == "__main__":
    unittest.main()
