#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交叉效率的手算基准与二级目标测试。"""

import unittest

import numpy as np

from cross_efficiency import CrossEfficiencyModel
from dea_core import DEAData


def make_ccr_data() -> DEAData:
    """1 投入 1 产出：A(1,1)、B(2,4)、C(4,3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


def make_multiple_weight_data() -> DEAData:
    """2 投入 1 产出，存在多组最优权重，使二级目标产生差异。"""
    return DEAData(
        dmu_names=["D0", "D1", "D2", "D3", "D4"],
        input_matrix=np.array([
            [9.3223, 8.4032, 1.3327, 4.3543, 1.4383],
            [1.9835, 7.0778, 7.4193, 7.9635, 8.7891],
        ]),
        desirable_output_matrix=np.array([
            [7.6549, 8.2078, 1.4407, 3.1108, 6.5971],
        ]),
    )


class CrossEfficiencyTest(unittest.TestCase):
    def test_self_and_average_scores(self):
        result = CrossEfficiencyModel("aggressive").solve(make_ccr_data())
        np.testing.assert_allclose(result.self_efficiencies, [0.5, 1.0, 0.375], atol=1e-6)
        expected_matrix = np.array([
            [0.5, 1.0, 0.375],
            [0.5, 1.0, 0.375],
            [0.5, 1.0, 0.375],
        ])
        np.testing.assert_allclose(
            result.cross_efficiency_matrix, expected_matrix, atol=1e-6
        )
        np.testing.assert_allclose(
            result.average_cross_efficiencies, [0.5, 1.0, 0.375], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [False, True, False])
        np.testing.assert_array_equal(result.ranks, [2, 1, 3])

    def test_secondary_objectives_can_differ(self):
        data = make_multiple_weight_data()
        aggressive = CrossEfficiencyModel("aggressive").solve(data)
        benevolent = CrossEfficiencyModel("benevolent").solve(data)
        self.assertGreater(
            float(np.max(np.abs(
                aggressive.average_cross_efficiencies
                - benevolent.average_cross_efficiencies
            ))),
            1e-6,
        )
        for result in (aggressive, benevolent):
            self.assertTrue(np.all(result.average_cross_efficiencies <= 1.0 + 1e-6))
            self.assertTrue(np.all(result.average_cross_efficiencies >= 0.0))
            np.testing.assert_allclose(
                np.diag(result.cross_efficiency_matrix),
                result.self_efficiencies,
                atol=1e-9,
            )

    def test_matrix_matches_column_means(self):
        result = CrossEfficiencyModel("benevolent").solve(make_ccr_data())
        np.testing.assert_allclose(
            result.average_cross_efficiencies,
            np.mean(result.cross_efficiency_matrix, axis=0),
            atol=1e-9,
        )


class ValidationTest(unittest.TestCase):
    def test_invalid_objective(self):
        with self.assertRaises(ValueError):
            CrossEfficiencyModel("neutral")

    def test_requires_at_least_two_dmus(self):
        data = DEAData(["A"], np.array([[1.0]]), np.array([[1.0]]))
        with self.assertRaises(ValueError):
            CrossEfficiencyModel().solve(data)


if __name__ == "__main__":
    unittest.main()
