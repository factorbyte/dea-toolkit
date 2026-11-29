#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""By-production 运营/环境效率与校验测试。"""

import unittest

import numpy as np

from by_production import ByProductionModel
from dea_core import DEAData


def make_data() -> DEAData:
    """1 污染性投入、1 非污染投入、1 期望产出、1 非期望产出；仅非期望产出不同。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]),
        desirable_output_matrix=np.array([[2.0, 2.0, 2.0]]),
        undesirable_output_matrix=np.array([[1.0, 2.0, 4.0]]),
    )


class ByProductionTest(unittest.TestCase):
    def test_scores(self):
        result = ByProductionModel([0], "vrs").solve(make_data())
        np.testing.assert_allclose(result.operational_scores, [1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(
            result.environmental_scores, [1.0, 0.5, 0.25], atol=1e-6
        )
        np.testing.assert_allclose(
            result.overall_scores, [1.0, 0.75, 0.625], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [True, False, False])

    def test_requires_polluting_inputs(self):
        with self.assertRaises(ValueError):
            ByProductionModel([])

    def test_invalid_polluting_index(self):
        with self.assertRaises(ValueError):
            ByProductionModel([3]).solve(make_data())

    def test_requires_bad_outputs(self):
        data = DEAData(
            ["A", "B"],
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        )
        with self.assertRaises(ValueError):
            ByProductionModel([0]).solve(data)

    def test_records(self):
        result = ByProductionModel([0], "vrs").solve(make_data())
        record = result.to_records()[0]
        self.assertIn("operational_score", record)
        self.assertIn("environmental_score", record)


if __name__ == "__main__":
    unittest.main()
