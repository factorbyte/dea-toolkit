#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DEA-Tobit 的端到端与输入校验测试。"""

import unittest

import numpy as np

from dea_core import ColumnNames, DEAData
from dea_tobit import TobitModel


def make_data() -> DEAData:
    """6 个 DMU，1 投入 1 产出，一个环境变量。"""
    return DEAData(
        dmu_names=[f"D{index}" for index in range(6)],
        input_matrix=np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]),
        desirable_output_matrix=np.array([[1.0, 3.0, 2.0, 5.0, 4.0, 6.0]]),
        environment_matrix=np.array([[0.2, 0.4, 0.6, 0.8, 0.3, 0.7]]),
    )


class DEATobitTest(unittest.TestCase):
    def test_end_to_end(self):
        column_names = ColumnNames(
            input_columns=("x",),
            desirable_output_columns=("y",),
            environment_columns=("产业结构",),
        )
        result = TobitModel("vrs").solve(make_data(), column_names)
        self.assertEqual(result.variable_names, ["常数项", "产业结构"])
        self.assertEqual(result.coefficients.shape, (2,))
        self.assertTrue(np.all(np.isfinite(result.coefficients)))
        self.assertTrue(np.all(result.standard_errors >= 0.0))
        self.assertGreater(result.sigma, 0.0)
        self.assertEqual(result.efficiencies.shape, (6,))

    def test_requires_environment_variables(self):
        data = DEAData(
            ["A", "B"],
            np.array([[1.0, 2.0]]),
            np.array([[1.0, 2.0]]),
        )
        with self.assertRaises(ValueError):
            TobitModel().solve(data)

    def test_records(self):
        result = TobitModel("vrs").solve(make_data())
        records = result.to_records()
        self.assertEqual(records[0]["variable"], "常数项")
        self.assertEqual(len(records), 2)


if __name__ == "__main__":
    unittest.main()
