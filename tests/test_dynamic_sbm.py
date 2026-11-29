#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""动态 SBM 的面板校验、结转与得分测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from dynamic_sbm import DynamicSBMModel


def make_panel() -> DEAData:
    """A 实体投入较低，B 实体投入较高；结转变量相同。"""
    return DEAData(
        dmu_names=["A-2021", "A-2022", "B-2021", "B-2022"],
        input_matrix=np.array([[1.0, 1.0, 2.0, 2.0]]),
        desirable_output_matrix=np.array([[1.0, 1.0, 1.0, 1.0]]),
        periods=["2021", "2022", "2021", "2022"],
        entities=["A", "A", "B", "B"],
        good_carry_over_matrix=np.array([[1.0, 1.0, 1.0, 1.0]]),
    )


class DynamicSBMTest(unittest.TestCase):
    def test_scores_and_ranks(self):
        result = DynamicSBMModel("crs").solve(make_panel())
        np.testing.assert_allclose(result.overall_scores[0], 1.0, atol=1e-6)
        self.assertLess(result.overall_scores[1], 1.0 - 1e-6)
        np.testing.assert_array_equal(result.ranks, [1, 2])
        np.testing.assert_allclose(
            result.period_scores[0], [1.0, 1.0], atol=1e-6
        )
        np.testing.assert_array_equal(result.efficiency_mask, [True, False])

    def test_requires_balanced_panel(self):
        data = DEAData(
            dmu_names=["A-2021", "B-2021", "A-2022"],
            input_matrix=np.array([[1.0, 2.0, 1.0]]),
            desirable_output_matrix=np.array([[1.0, 1.0, 1.0]]),
            periods=["2021", "2021", "2022"],
            entities=["A", "B", "A"],
            good_carry_over_matrix=np.array([[1.0, 1.0, 1.0]]),
        )
        with self.assertRaises(ValueError):
            DynamicSBMModel().solve(data)

    def test_zero_carry_over_rejected(self):
        data = DEAData(
            dmu_names=["A-2021", "A-2022", "B-2021", "B-2022"],
            input_matrix=np.array([[1.0, 1.0, 2.0, 2.0]]),
            desirable_output_matrix=np.array([[1.0, 1.0, 1.0, 1.0]]),
            periods=["2021", "2022", "2021", "2022"],
            entities=["A", "A", "B", "B"],
            good_carry_over_matrix=np.array([[0.0, 1.0, 1.0, 1.0]]),
        )
        with self.assertRaises(ValueError):
            DynamicSBMModel().solve(data)

    def test_records(self):
        result = DynamicSBMModel("crs").solve(make_panel())
        record = result.to_records()[0]
        self.assertEqual(record["entity"], "A")
        self.assertEqual(record["overall_score"], 1.0)
        self.assertIn("period_score_2021", record)


if __name__ == "__main__":
    unittest.main()
