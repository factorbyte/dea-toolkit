#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""弱可处置性 DDF 的手算基准与约束测试。"""

import unittest

import numpy as np

from dea_core import ColumnNames, DEAData
from weak_disposability_ddf import WeakDisposabilityDDFModel


def make_data() -> DEAData:
    """A(1,1,b=1)、B(2,4,b=2)、C(4,3,b=3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
        undesirable_output_matrix=np.array([[1.0, 2.0, 3.0]]),
    )


class WeakDisposabilityDDFTest(unittest.TestCase):
    def test_betas_and_ranks(self):
        result = WeakDisposabilityDDFModel("crs").solve(make_data())
        np.testing.assert_allclose(
            result.directional_distances, [1.0 / 3.0, 0.0, 1.0 / 3.0], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [False, True, False])
        np.testing.assert_array_equal(result.ranks, [2, 1, 2])

    def test_bad_output_slacks_are_zero_by_equality(self):
        result = WeakDisposabilityDDFModel("crs").solve(make_data())
        np.testing.assert_allclose(
            result.undesirable_output_slacks.ravel(), [0.0, 0.0, 0.0], atol=1e-9
        )

    def test_requires_undesirable_outputs(self):
        data = DEAData(["A", "B"], np.array([[1.0, 2.0]]), np.array([[1.0, 2.0]]))
        with self.assertRaises(ValueError):
            WeakDisposabilityDDFModel().solve(data)

    def test_records(self):
        result = WeakDisposabilityDDFModel("crs").solve(make_data())
        column_names = ColumnNames(
            input_columns=("x",),
            desirable_output_columns=("y",),
            undesirable_output_columns=("b",),
        )
        record = result.to_records(column_names)[0]
        self.assertIn("directional_distance", record)
        self.assertIn("undesirable_output_slack_b", record)


if __name__ == "__main__":
    unittest.main()
