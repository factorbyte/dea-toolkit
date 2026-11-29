#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Additive / RAM 的手算基准与不变量测试。"""

import unittest

import numpy as np

from additive_models import SlackSumModel
from dea_core import ColumnNames, DEAData


def make_ccr_data() -> DEAData:
    """1 投入 1 产出：A(1,1)、B(2,4)、C(4,3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


def make_ram_data() -> DEAData:
    """VRS 图形验证：A(2,2)、B(3,6)、C(5,8)，并加入内部点 D(4,4)。"""
    return DEAData(
        dmu_names=["A", "B", "C", "D"],
        input_matrix=np.array([[2.0, 3.0, 5.0, 4.0]]),
        desirable_output_matrix=np.array([[2.0, 6.0, 8.0, 4.0]]),
    )


class AdditiveModelTest(unittest.TestCase):
    def test_additive_objectives_and_ranks(self):
        result = SlackSumModel("additive", "crs").solve(make_ccr_data())
        np.testing.assert_allclose(result.measure_values, [1.0, 0.0, 5.0], atol=1e-6)
        np.testing.assert_array_equal(result.efficiency_mask, [False, True, False])
        np.testing.assert_array_equal(result.ranks, [2, 1, 3])

    def test_additive_slacks_and_records(self):
        result = SlackSumModel("additive", "crs").solve(make_ccr_data())
        np.testing.assert_allclose(result.input_slacks.ravel(), [0.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(
            result.desirable_output_slacks.ravel(), [1.0, 0.0, 5.0], atol=1e-6
        )
        column_names = ColumnNames(input_columns=("x",), desirable_output_columns=("y",))
        record = result.to_records(column_names)[0]
        self.assertEqual(record["additive_objective"], 1.0)
        self.assertIn("input_slack_x", record)
        self.assertIn("desirable_output_slack_y", record)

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
        model = SlackSumModel("additive", "crs")
        with_bad = model.solve(with_undesirable)
        stacked = model.solve(explicitly_stacked)
        np.testing.assert_allclose(with_bad.measure_values, stacked.measure_values, atol=1e-6)


class RAMModelTest(unittest.TestCase):
    def test_ram_scores_and_ranks(self):
        result = SlackSumModel("ram", "vrs").solve(make_ram_data())
        np.testing.assert_allclose(
            result.measure_values, [1.0, 1.0, 1.0, 2.0 / 3.0], atol=1e-6
        )
        np.testing.assert_allclose(
            result.secondary_values, [0.0, 0.0, 0.0, 2.0 / 3.0], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [True, True, True, False])
        np.testing.assert_array_equal(result.ranks, [1, 1, 1, 4])

    def test_ram_requires_vrs(self):
        with self.assertRaises(ValueError):
            SlackSumModel("ram", "crs")

    def test_zero_range_indicator_is_excluded_with_note(self):
        data = DEAData(
            ["A", "B"],
            np.array([[1.0, 2.0], [5.0, 5.0]]),
            np.array([[1.0, 2.0]]),
        )
        result = SlackSumModel("ram", "vrs").solve(data)
        self.assertTrue(any("极差为 0" in note for note in result.notes))
        self.assertTrue(np.all(result.measure_values >= 0.0))
        self.assertTrue(np.all(result.measure_values <= 1.0))

    def test_constant_input_group_uses_output_ranges(self):
        data = DEAData(
            ["A", "B"],
            np.array([[5.0, 5.0]]),
            np.array([[1.0, 2.0]]),
        )
        result = SlackSumModel("ram", "vrs").solve(data)
        self.assertTrue(any("极差为 0" in note for note in result.notes))
        self.assertTrue(np.all(result.measure_values >= 0.0))
        self.assertTrue(np.all(result.measure_values <= 1.0))

    def test_ram_records_include_score_and_objective(self):
        result = SlackSumModel("ram", "vrs").solve(make_ram_data())
        column_names = ColumnNames(input_columns=("x",), desirable_output_columns=("y",))
        record = result.to_records(column_names)[3]
        self.assertEqual(record["ram_score"], 0.666667)
        self.assertEqual(record["ram_objective"], 0.666667)


class ValidationTest(unittest.TestCase):
    def test_invalid_model_name(self):
        with self.assertRaises(ValueError):
            SlackSumModel("sbm")

    def test_invalid_returns_to_scale(self):
        with self.assertRaises(ValueError):
            SlackSumModel("additive", "irs")


if __name__ == "__main__":
    unittest.main()
