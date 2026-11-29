#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三阶段 DEA 的端到端与输入调整测试。"""

import unittest

import numpy as np

from dea_core import DEAData
from three_stage_dea import ThreeStageModel


def make_data() -> DEAData:
    """6 个 DMU，1 投入 1 产出，带一个环境变量。"""
    return DEAData(
        dmu_names=[f"D{index}" for index in range(6)],
        input_matrix=np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]),
        desirable_output_matrix=np.array([[1.0, 3.0, 2.0, 5.0, 4.0, 6.0]]),
        environment_matrix=np.array([[0.2, 0.4, 0.6, 0.8, 0.3, 0.7]]),
    )


class ThreeStageTest(unittest.TestCase):
    def test_end_to_end(self):
        result = ThreeStageModel("vrs").solve(make_data())
        self.assertEqual(result.stage1_scores.shape, (6,))
        self.assertEqual(result.stage3_scores.shape, (6,))
        self.assertTrue(np.all(result.stage1_scores > 0.0))
        self.assertTrue(np.all(result.stage1_scores <= 1.0 + 1e-6))
        self.assertTrue(np.all(result.stage3_scores <= 1.0 + 1e-6))
        self.assertTrue(
            np.all(result.adjusted_inputs >= make_data().input_matrix - 1e-9)
        )
        self.assertEqual(result.efficiency_mask.shape, (6,))

    def test_requires_environment_variables(self):
        data = DEAData(
            ["A", "B"],
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        )
        with self.assertRaises(ValueError):
            ThreeStageModel().solve(data)

    def test_records(self):
        from dea_core import ColumnNames

        result = ThreeStageModel("vrs").solve(make_data())
        records = result.to_records(
            ColumnNames(input_columns=("x",), desirable_output_columns=("y",))
        )
        self.assertIn("stage1_input_slack_x", records[0])
        self.assertIn("adjusted_input_x", records[0])


if __name__ == "__main__":
    unittest.main()
