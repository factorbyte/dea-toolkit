#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""严格非期望产出 SBM 的手算基准与校验测试。"""

import unittest

import numpy as np

from dea_core import ColumnNames, DEAData
from undesirable_sbm import UndesirableSBMModel


def make_data() -> DEAData:
    """A(1,1,b=1)、B(2,4,b=2)、C(4,3,b=3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
        undesirable_output_matrix=np.array([[1.0, 2.0, 3.0]]),
    )


class UndesirableSBMTest(unittest.TestCase):
    def test_scores_and_ranks(self):
        result = UndesirableSBMModel("crs").solve(make_data())
        np.testing.assert_allclose(result.scores, [0.4, 1.0, 0.3], atol=1e-6)
        np.testing.assert_array_equal(result.efficiency_mask, [False, True, False])
        np.testing.assert_array_equal(result.ranks, [2, 1, 3])

    def test_slacks(self):
        result = UndesirableSBMModel("crs").solve(make_data())
        np.testing.assert_allclose(
            result.desirable_output_slacks.ravel(), [0.0, 0.0, 0.0], atol=1e-6
        )
        np.testing.assert_allclose(
            result.undesirable_output_slacks.ravel(), [0.5, 0.0, 1.5], atol=1e-6
        )

    def test_records_use_column_names(self):
        result = UndesirableSBMModel("crs").solve(make_data())
        column_names = ColumnNames(
            input_columns=("x",),
            desirable_output_columns=("y",),
            undesirable_output_columns=("b",),
        )
        record = result.to_records(column_names)[0]
        self.assertEqual(record["score"], 0.4)
        self.assertIn("input_slack_x", record)
        self.assertIn("undesirable_output_slack_b", record)

    def test_requires_undesirable_outputs(self):
        data = DEAData(["A", "B"], np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))
        with self.assertRaises(ValueError):
            UndesirableSBMModel().solve(data)

    def test_invalid_returns_to_scale(self):
        with self.assertRaises(ValueError):
            UndesirableSBMModel("irs")


if __name__ == "__main__":
    unittest.main()
