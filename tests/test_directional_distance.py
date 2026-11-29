#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""方向距离函数（DDF）的手算基准与不变量测试。"""

import unittest

import numpy as np

from dea_core import ColumnNames, DEAData
from directional_distance import DirectionalDistanceModel


def make_ccr_data() -> DEAData:
    """1 投入 1 产出：A(1,1)、B(2,4)、C(4,3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


def make_vrs_data() -> DEAData:
    """VRS 图形验证：A(2,2)、B(3,6)、C(5,8)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[2.0, 3.0, 5.0]]),
        desirable_output_matrix=np.array([[2.0, 6.0, 8.0]]),
    )


class DDFTest(unittest.TestCase):
    def test_crs_proportional_betas(self):
        result = DirectionalDistanceModel("proportional", "crs").solve(make_ccr_data())
        np.testing.assert_allclose(
            result.directional_distances, [1.0 / 3.0, 0.0, 5.0 / 11.0], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [False, True, False])
        np.testing.assert_array_equal(result.ranks, [2, 1, 3])

    def test_vrs_efficient_points_have_zero_beta(self):
        result = DirectionalDistanceModel("proportional", "vrs").solve(make_vrs_data())
        np.testing.assert_allclose(result.directional_distances, [0.0, 0.0, 0.0], atol=1e-6)
        self.assertTrue(np.all(result.efficiency_mask))

    def test_proportional_direction_is_scale_invariant(self):
        data = make_ccr_data()
        scaled = DEAData(
            ["A", "B", "C"],
            data.input_matrix * 10.0,
            data.desirable_output_matrix * 100.0,
        )
        model = DirectionalDistanceModel("proportional", "crs")
        original = model.solve(data)
        rescaled = model.solve(scaled)
        np.testing.assert_allclose(
            original.directional_distances, rescaled.directional_distances, atol=1e-6
        )

    def test_unit_direction_differs_after_rescaling(self):
        data = make_ccr_data()
        scaled = DEAData(
            ["A", "B", "C"],
            data.input_matrix * 10.0,
            data.desirable_output_matrix * 100.0,
        )
        model = DirectionalDistanceModel("unit", "crs")
        original = model.solve(data)
        rescaled = model.solve(scaled)
        self.assertGreater(
            float(np.max(np.abs(
                original.directional_distances - rescaled.directional_distances
            ))),
            1e-6,
        )

    def test_undesirable_outputs_are_treated_as_inputs(self):
        data = make_ccr_data()
        undesirable_outputs = np.array([[1.0, 4.0, 3.0]])
        with_undesirable = DEAData(
            ["A", "B", "C"],
            data.input_matrix,
            data.desirable_output_matrix,
            undesirable_output_matrix=undesirable_outputs,
        )
        explicitly_stacked = DEAData(
            ["A", "B", "C"],
            np.vstack([data.input_matrix, undesirable_outputs]),
            data.desirable_output_matrix,
        )
        model = DirectionalDistanceModel("proportional", "crs")
        with_bad = model.solve(with_undesirable)
        stacked = model.solve(explicitly_stacked)
        np.testing.assert_allclose(
            with_bad.directional_distances, stacked.directional_distances, atol=1e-6
        )

    def test_records_use_column_names(self):
        result = DirectionalDistanceModel("proportional", "crs").solve(make_ccr_data())
        column_names = ColumnNames(input_columns=("x",), desirable_output_columns=("y",))
        record = result.to_records(column_names)[0]
        self.assertEqual(record["directional_distance"], 0.333333)
        self.assertIn("input_slack_x", record)
        self.assertIn("desirable_output_slack_y", record)


class ValidationTest(unittest.TestCase):
    def test_invalid_direction_mode(self):
        with self.assertRaises(ValueError):
            DirectionalDistanceModel("radial")

    def test_invalid_returns_to_scale(self):
        with self.assertRaises(ValueError):
            DirectionalDistanceModel("proportional", "irs")


if __name__ == "__main__":
    unittest.main()
