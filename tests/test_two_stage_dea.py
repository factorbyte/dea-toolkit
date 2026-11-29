#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""串行两阶段网络 DEA 的整体/阶段效率手算测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from two_stage_dea import TwoStageModel


def make_data() -> DEAData:
    """A(1,1,1)、B(2,2,2)、C(2,1,1)：X, Z, Y。"""
    return DEAData(
        dmu_names=["A", "B", "C"],
        input_matrix=np.array([[1.0, 2.0, 2.0]]),
        desirable_output_matrix=np.array([[1.0, 2.0, 1.0]]),
        intermediate_matrix=np.array([[1.0, 2.0, 1.0]]),
    )


class TwoStageTest(unittest.TestCase):
    def test_overall_and_stage_scores(self):
        result = TwoStageModel().solve(make_data())
        np.testing.assert_allclose(result.overall_scores, [1.0, 1.0, 0.5], atol=1e-6)
        np.testing.assert_allclose(result.stage1_scores, [1.0, 1.0, 0.5], atol=1e-6)
        np.testing.assert_allclose(result.stage2_scores, [1.0, 1.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(
            result.stage1_scores * result.stage2_scores,
            result.overall_scores,
            atol=1e-6,
        )
        np.testing.assert_array_equal(result.efficiency_mask, [True, True, False])
        np.testing.assert_array_equal(result.ranks, [1, 1, 3])

    def test_undesirable_outputs_are_ignored_with_note(self):
        base = make_data()
        with_bad = DEAData(
            base.dmu_names,
            base.input_matrix,
            base.desirable_output_matrix,
            undesirable_output_matrix=np.ones((1, 3)),
            intermediate_matrix=base.intermediate_matrix,
        )
        result = TwoStageModel().solve(with_bad)
        self.assertTrue(any("非期望产出" in note for note in result.notes))
        np.testing.assert_allclose(
            result.overall_scores, [1.0, 1.0, 0.5], atol=1e-6
        )

    def test_requires_intermediate_products(self):
        data = DEAData(
            ["A", "B"],
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        )
        with self.assertRaises(ValueError):
            TwoStageModel().solve(data)

    def test_records(self):
        result = TwoStageModel().solve(make_data())
        record = result.to_records()[0]
        self.assertEqual(record["overall_score"], 1.0)
        self.assertEqual(record["stage1_score"], 1.0)
        self.assertEqual(record["stage2_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
