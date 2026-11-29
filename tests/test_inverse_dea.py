#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inverse DEA 的目标产出与最小投入手算测试。"""

import unittest

import numpy as np

from dea_core import ColumnNames, DEAData
from inverse_dea import InverseDEAModel


def make_data() -> DEAData:
    """A(1,1)、B(2,4)、C(4,3)。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 4.0]]),
        desirable_output_matrix=np.array([[1.0, 4.0, 3.0]]),
    )


class InverseDEATest(unittest.TestCase):
    def test_target_output_factor_two(self):
        result = InverseDEAModel(2.0, "crs").solve(make_data())
        np.testing.assert_allclose(
            result.input_multipliers, [1.0, 2.0, 0.75], atol=1e-6
        )
        np.testing.assert_allclose(
            result.required_inputs.ravel(), [1.0, 4.0, 3.0], atol=1e-6
        )
        np.testing.assert_array_equal(result.feasible_mask, [True, True, True])

    def test_invalid_factor(self):
        with self.assertRaises(ValueError):
            InverseDEAModel(0.0)

    def test_records(self):
        result = InverseDEAModel(2.0, "crs").solve(make_data())
        records = result.to_records(
            ColumnNames(input_columns=("x",), desirable_output_columns=("y",))
        )
        self.assertEqual(records[0]["input_multiplier"], 1.0)
        self.assertEqual(records[0]["required_input_x"], 1.0)


if __name__ == "__main__":
    unittest.main()
